# 第 2 章：流式响应架构

> **系列位置**：第 2 章  
> **适合谁读**：已经知道系统里有哪些进程、线程和端口，现在想继续看清“一条请求到底是怎么跑起来的”的读者。  
> **建议前置**：先读完 [第 1 章：从进程和端口开始看架构](./architecture.md)。如果你对 `asyncio`、async generator 或 `Event` 很陌生，再补一下基础文档。  
> **源码锚点**：`srt/server.py`、`tokenizer_manager.py`、`router/manager.py`、`router/model_rpc.py`、`detokenizer_manager.py`、`io_struct.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. 一条 `/generate` 请求为什么既能流式返回，也能非流式返回；
> 2. `TokenizerManager.generate_request()` 为什么要写成 async generator；
> 3. `rid_to_state + asyncio.Event + handle_loop` 是怎样配合的；
> 4. Router 为什么是“双循环 + 临时缓冲区”的结构；
> 5. 单卡下 `await model_client.step(...)` 为什么看起来异步、实际上不真正让出事件循环。

---

## 你现在在系列的哪里

- **上一章**：[第 1 章：从进程和端口开始看架构](./architecture.md)
- **当前章节**：第 2 章，流式响应架构
- **下一章**：[第 3 章：Router 调度请求进行推理](./router_scheduling.md)

上一章你建立的是“静态地图”。  
这一章开始只跟踪一条请求，看它如何被送入系统、如何被唤醒、又如何回到客户端。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> `nano-sglang` 的流式响应，本质上不是“模型直接往 HTTP socket 写 token”，而是 **请求协程等待结果、后台协程收结果、再按 `rid` 精准唤醒** 的机制。

所以这里最关键的不是 FastAPI 本身，而是：

- `TokenizerManager.generate_request()`
- `rid_to_state`
- `asyncio.Event`
- `handle_loop()`
- Router 的双循环

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `srt/server.py` 的 `/generate` 路由；
2. 再看 `TokenizerManager.generate_request()`；
3. 再看 `ReqState` 和 `rid_to_state`；
4. 再看 `handle_loop()` 如何回填状态；
5. 最后去看 Router 的 `loop_for_recv_requests()` 与 `loop_for_forward()`。

这样看，你会一直沿着“一条请求”的时间顺序前进，不容易在实现细节里迷路。

---

## 3. 继续往下读只需要知道什么

进入主线讲解前，你只需要带着下面 5 个结论：

1. **`generate_request()` 是 async generator，所以它能边等边吐结果。**
2. **每个请求都有自己的 `ReqState`。**
3. **`handle_loop()` 是全局后台接收协程，不是每个请求各来一份。**
4. **请求靠 `rid` 找回自己的状态盒子。**
5. **Router 先收请求再推进推理，所以内部用了“双循环 + 临时缓冲区”。**

如果这些语法点不稳，先补：

- [asyncio 与 async generator 最小入门](./foundations/asyncio_basics.md)
- [ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么](./foundations/zmq_pyobj_basics.md)

---

## 4. 主体讲解

### 4.1 `/generate` 的真正核心不在 FastAPI

在 `srt/server.py` 里，`/generate` 路由本身很薄：

```text
POST /generate
  → obj.post_init()
  → result_generator = tokenizer_manager.generate_request(obj)
  → stream=True 交给 StreamingResponse
  → stream=False 只取一次 __anext__()
```

真正的流式语义，并不是 FastAPI 魔法，而是 `generate_request()` 这个 async generator 提供的。

### 4.2 为什么 `generate_request()` 要写成 async generator

因为它天然适合表达这种模式：

```text
发请求
  → 等结果回来
  → 产出一段结果
  → 再等下一段
  → 直到 finished
```

这正是流式生成最自然的控制流。

### 4.3 每个请求为什么都要有 `ReqState`

`TokenizerManager` 里有一张很关键的表：

- `rid_to_state`

它把：

- 请求 id `rid`

映射到：

- 这个请求自己的 `ReqState`

你可以把 `ReqState` 理解成“请求专属状态盒子”，里面最重要的是：

- `out_list`：已经收到的结果
- `finished`：是否结束
- `event`：结果来了以后用来唤醒等待协程

### 4.4 `handle_loop()` 为什么必须全局唯一

因为它监听的是同一个来自 Detokenizer 的结果源。  
如果你让每个请求都去抢这个 socket，结果分发会立刻混乱。

正确做法是：

- 只有一个后台 `handle_loop()` 统一收结果；
- 收到后，再按 `rid` 找回对应请求；
- 把结果塞进 `ReqState`，再 `event.set()` 唤醒等待者。

### 4.5 Router 为什么用双循环

进入 Router 子进程后，最关键的是两条协程：

- `loop_for_recv_requests()`：只负责收请求并放进 `recv_reqs`
- `loop_for_forward()`：每轮取快照、调用 `model_client.step()`、再把结果发给 Detokenizer

这里的 `recv_reqs` 不是最终调度队列，只是一个临时缓冲区。  
它的意义是：**先把新请求接住，再在推理循环里统一处理。**

### 4.6 为什么单卡下的 `await model_client.step(...)` 不是真异步

这是本章最容易误解的地方之一。

表面上看它是：

- `await model_client.step(...)`

但在单卡模式下，这层调用最终会同步跑完：

- `ModelRpcServer.exposed_step()`
- `forward_step()`
- prefill / decode / CUDA forward

所以真正让 Router 接收协程有机会继续跑的，反而是后面的短暂 `sleep`。  
这也是为什么读推理框架时，你不能只看语法里的 `await`，还要看它后面包的到底是不是“真的会挂起的工作”。

---

## 5. 一个完整请求的最小时序图

```text
Client POST /generate
  → server.py 创建 result_generator
  → TokenizerManager.generate_request()
      → encode + 构造 TokenizedGenerateReqInput
      → send_to_router.send_pyobj(...)
      → rid_to_state[rid] = ReqState(...)
      → await event.wait()
  → Router 收到请求，推进 step
  → Router 把 token ids 发给 Detokenizer
  → Detokenizer 还原文本，再发回主进程
  → TokenizerManager.handle_loop() 收到结果
      → state.out_list.append(...)
      → state.finished = ...
      → state.event.set()
  → generate_request() 被唤醒
      → yield 一段结果给 HTTP 层
```

如果你能把这张图复述出来，这一章的主干基本就拿下了。

---

## 6. 本章实验

建议做一个最小验证：

1. 在 `server.py` 里找到 `/generate` 到 `generate_request()` 的入口；
2. 在 `tokenizer_manager.py` 里找到 `rid_to_state`、`ReqState` 和 `handle_loop()`；
3. 在 `router/manager.py` 里找到 `recv_reqs`、`loop_for_recv_requests()`、`loop_for_forward()`；
4. 对照 [`debug_playbook.md`](./debug_playbook.md) 跑一次最小请求，确认你能把时序图和代码位置一一对上。

如果你能说清“谁在等、谁在收、谁在唤醒”，实验就算达标。

如果你想更进一步，亲手跑一遍这一章涉及的通信机制，可以去 [`ipc_tutorial`](./ipc_tutorial/README.md) 跑：

- `demo_03_zmq_pipeline.py`：对应本章的三进程环形流水线（Tokenizer → Router → Detokenizer → Tokenizer）
- `demo_04_async_dual_loop.py`：对应本章 4.5 节 Router 的“双循环 + 临时缓冲区”
- `demo_05_rpyc_rpc.py`：对应本章 4.6 节里单卡 `await model_client.step(...)` 背后的 RPC 调用
- `demo_06_full_pipeline.py`：把以上所有机制串成一个可以 `curl` 测试的完整 mini 服务，对应本章第 5 节的完整时序图

---

## 7. 迁移到其他推理框架时，你应该看什么

以后你去看别的 Serving 框架，也建议先找下面几件事：

- 请求状态表在哪里；
- 结果回传是怎么和请求对应上的；
- 流式输出是靠 async generator、回调、channel 还是别的机制；
- 调度层是单循环还是拆收发两层；
- 单卡与多卡的抽象差异藏在哪一层。

如果你先找到这些位置，再去看调度细节，会更容易形成迁移能力。

---

## 8. 延伸阅读 / 基础补给链接

- [asyncio 与 async generator 最小入门](./foundations/asyncio_basics.md)
- [ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么](./foundations/zmq_pyobj_basics.md)
- [`ipc_tutorial`：进程通信动手 demo](./ipc_tutorial/README.md)

---

## 9. 本章对应的自建引擎里程碑

这一章对应的实践目标仍然是：

- [里程碑 1：先搭一个最小文本生成服务骨架](./build_your_engine/milestone_1_minimal_text_engine.md)

但做完这一章后，你应该开始补的下一层不是量化或多模态，而是：

- 请求状态
- 结果回传
- 流式与非流式的差异表达

也就是说，你的最小引擎开始要从“能返回结果”，进化到“能理解结果是如何被分发和唤醒的”。

---

## 10. 老师提问

试着不用翻文档，自己回答：

1. 为什么流式返回的关键不在 FastAPI，而在 `generate_request()`？
2. 为什么 `generate_request()` 更适合写成 async generator？
3. `rid_to_state`、`ReqState`、`event` 各自负责什么？
4. 为什么 `handle_loop()` 必须全局唯一？
5. 为什么 Router 要拆成“收请求”和“推进推理”两条循环？
6. 为什么单卡下 `await model_client.step(...)` 可能不真正让出事件循环？

---

## 11. 本章小结

这一章最核心的结论有三句：

1. **流式响应的核心表达方式是 async generator，而不是 HTTP chunk 本身。**
2. **请求之所以能被精准唤醒，靠的是 `rid_to_state + asyncio.Event + handle_loop`。**
3. **Router 之所以能一边收请求一边推理，靠的是“双循环 + 临时缓冲区”。**

如果这三句你能展开讲清楚，你已经从“知道系统里有谁”，走到了“知道请求为什么能流起来”。

---

## 参考资料

- `python/sglang/srt/server.py`
- `python/sglang/srt/managers/tokenizer_manager.py`
- `python/sglang/srt/managers/router/manager.py`
- `python/sglang/srt/managers/router/model_rpc.py`
- `python/sglang/srt/managers/detokenizer_manager.py`
- `python/sglang/srt/managers/io_struct.py`