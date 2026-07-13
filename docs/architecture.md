# 第 1 章：从进程和端口开始看架构

> **系列位置**：第 1 章  
> **适合谁读**：刚开始接触 `nano-sglang`，还没建立“系统里到底有几个进程、几条通信链路、谁和谁住在一起”这张地图的读者。  
> **建议前置**：你只需要知道 `multiprocessing`、`threading`、`asyncio` 是三类不同并发单位，不要求你已经会读 Serving 源码。  
> **源码锚点**：`launch_server.py`、`srt/server.py`、`srt/server_args.py`、`srt/utils.py`、`tokenizer_manager.py`、`router/manager.py`、`detokenizer_manager.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. 服务启动时到底起了哪些角色；
> 2. 哪些角色共享进程内存，哪些角色必须走端口通信；
> 3. 为什么 HTTP 在线程里，而推理和反分词在子进程里；
> 4. `tokenizer_port / router_port / detokenizer_port / nccl_port / model_rpc_ports` 各自负责什么。

---

## 你现在在系列的哪里

- **上一页**：[系列入口](./README.md)
- **当前章节**：第 1 章，从进程和端口开始看架构
- **下一章**：[第 2 章：流式响应架构](./tutorial_data_flow.md)

这一章只做一件事：**先把地图画出来**。  
下一章才去跟一条 `/generate` 请求，看它是怎么穿过这些边界的。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> `nano-sglang` 不是“一个 HTTP 接口直接调模型”，而是 **主进程 + Router 子进程 + Detokenizer 子进程** 共同组成的推理系统。

主进程负责：

- HTTP 入口
- 分词
- 收文本结果

Router 子进程负责：

- 收请求
- 组织 batch
- 驱动模型推理

Detokenizer 子进程负责：

- 把 token ids 还原成字符串

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `launch_server.py`，知道入口在哪；
2. 再看 `srt/server.py`，理解系统如何启动和编排；
3. 再看 `srt/server_args.py` 和 `srt/utils.py`，理解端口和参数；
4. 最后把 `TokenizerManager`、`RouterManager`、`DetokenizerManager` 当成三个角色去认位置，不急着深挖内部实现。

读这一章时，请刻意先忍住，不要一上来就跳到：

- `forward()`
- KV cache
- sampling
- quantization

你现在的目标不是“解释模型怎么生成”，而是先回答：**系统里到底住着谁。**

---

## 3. 继续往下读只需要知道什么

继续进入第 2 章前，你只需要带着下面 4 个结论：

1. **主进程里有 HTTP 和 `TokenizerManager`。**
2. **Router 和 Detokenizer 是独立子进程。**
3. **内部通信主要靠 ZMQ，启动握手靠 `Pipe`。**
4. **HTTP 线程存在的目的主要是安置 `uvicorn.run()`，不是做推理。**

如果你对“进程 / 线程 / 协程”区别不稳，先补：

- [并发单位速读：进程、线程、协程](./foundations/concurrency_basics.md)

---

## 4. 主体讲解

### 4.1 十秒看懂系统全貌

```text
主进程
  ├─ 主线程：launch_server()，负责编排和启动
  └─ HTTP 线程：uvicorn + FastAPI + TokenizerManager
        │
        │ ZMQ
        ▼
Router 子进程
  └─ RouterManager + ModelRpcClient/Server + ModelRunner
        │
        │ ZMQ
        ▼
Detokenizer 子进程
  └─ DetokenizerManager
```

先别追问细节，只记角色分工。

### 4.2 为什么要先等 `"init ok"`

启动时真正慢的往往不是开 HTTP，而是：

- 模型加载
- CUDA / NCCL 初始化
- tokenizer 准备
- KV cache 规划

所以 `launch_server()` 会先启动子进程，再通过 `Pipe` 等它们回报 `"init ok"`。  
这一步本质上是在避免“HTTP 已经监听，但内部系统还没 ready”的半成品状态。

### 4.3 端口在这里不是配角

这套系统里真正多的是**内部端口**。你可以把 `PortArgs` 理解成系统内部的地址表：

| 端口 | 作用 |
|------|------|
| `router_port` | 主进程把分词后的请求发给 Router |
| `detokenizer_port` | Router 把 token ids 发给 Detokenizer |
| `tokenizer_port` | Detokenizer 把文本结果发回主进程 |
| `nccl_port` | 多卡推理时的 NCCL 通信 |
| `model_rpc_ports` | 多卡下各 rank 的模型 RPC 服务 |

读链路时记住一个本项目里很好用的习惯：

> **接收方 bind，发送方 connect。**

### 4.4 为什么 HTTP 在线程里，而不是主线程或独立进程

原因很朴素：

- 放主线程：`uvicorn.run()` 会阻塞整个启动流程；
- 另开 HTTP 进程：又会失去和主进程对象共享内存的便利；
- 放到主进程里的新线程：既能安置阻塞入口，又能继续直接使用 `TokenizerManager`。

所以这里用线程，更多是在**安置阻塞式服务器入口**，不是为了做推理并行。

### 4.5 为什么 Router 和 Detokenizer 要拆成子进程

因为它们负责的工作性质不同：

- Router：调度、batch、模型推理、KV cache、可能还涉及多卡 RPC
- Detokenizer：把 token ids 还原成字符串，并做输出层相关处理

把它们拆开，主要是为了：

- 隔离重任务
- 降低相互干扰
- 让职责边界更清楚

---

## 5. 本章实验

建议你只做一个很小的验证，不要一上来就改代码：

1. 对照 `srt/server.py` 找到启动顺序；
2. 画出主进程、Router、Detokenizer 三者关系图；
3. 写下 5 个内部端口分别服务谁；
4. 再去 [`debug_playbook.md`](./debug_playbook.md) 里做一次最小启动核对。

如果你画不出角色图，先不要急着进第 2 章。

如果你想更进一步，亲手跑一遍这一章涉及的通信机制，可以去 [`ipc_tutorial`](./ipc_tutorial/README.md) 跑：

- `demo_01_pipe_sync.py`：对应本章 4.2 节的 `Pipe` 启动同步
- `demo_02_zmq_push_pull.py`：对应本章的内部端口与 ZMQ PUSH/PULL

---

## 6. 迁移到其他推理框架时，你应该看什么

以后你去看 `vLLM`、`SGLang`、`TGI` 或别的 Serving 项目，第一步不要找 `forward()`，而是先找：

- 服务入口在哪里；
- HTTP 与推理是不是同进程；
- 请求链路跨了几个边界；
- 谁负责调度，谁负责输出层处理；
- 内部端口 / RPC / 通信机制怎么组织。

如果你能先把这些边界画出来，后面看调度和内存结构会轻松很多。

---

## 7. 延伸阅读 / 基础补给链接

- [并发单位速读：进程、线程、协程](./foundations/concurrency_basics.md)
- [ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么](./foundations/zmq_pyobj_basics.md)
- [`ipc_tutorial`：进程通信动手 demo](./ipc_tutorial/README.md)

---

## 8. 本章对应的自建引擎里程碑

如果你想把这一章的理解落到自己的系统上，可以去看：

- [里程碑 1：先搭一个最小文本生成服务骨架](./build_your_engine/milestone_1_minimal_text_engine.md)

这一章对应的实践目标不是做复杂调度，而是先回答：

- 你的系统里有哪些角色；
- 哪些角色现在先合在一起；
- 将来哪些边界值得拆开。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. 为什么 `TokenizerManager` 不是一个独立进程？
2. 为什么 `uvicorn.run()` 不直接放主线程？
3. 为什么启动时要先等 `"init ok"`？
4. `router_port`、`detokenizer_port`、`tokenizer_port` 分别传什么？
5. 为什么 Router 和 Detokenizer 值得拆成两个子进程？

---

## 10. 本章小结

这一章最重要的不是记住每个类名，而是建立三张地图：

- **角色地图**：主进程、Router、Detokenizer
- **通信地图**：HTTP、ZMQ、Pipe、RPyC / NCCL
- **职责地图**：谁收请求，谁做推理，谁还原文本

只要这三张地图立住了，你后面再看数据流和调度，就不会一上来迷路。

---

## 参考资料

- `python/sglang/launch_server.py`
- `python/sglang/srt/server.py`
- `python/sglang/srt/server_args.py`
- `python/sglang/srt/utils.py`
- `python/sglang/srt/managers/tokenizer_manager.py`
- `python/sglang/srt/managers/router/manager.py`
- `python/sglang/srt/managers/detokenizer_manager.py`