# 第 3 章：Router 调度请求进行推理

> **系列位置**：第 3 章  
> **适合谁读**：已经读完 [第 2 章：流式响应架构](./tutorial_data_flow.md)，知道请求怎样从 HTTP 流到 Router，现在想继续看清 Router 如何组织 batch、如何推进 prefill / decode 的读者。  
> **建议前置**：知道 `TokenizedGenerateReqInput`、`BatchTokenIDOut` 这些数据会跨进程流动即可；不要求你已经看懂所有调度细节。  
> **源码锚点**：`srt/managers/router/manager.py`、`srt/managers/router/model_rpc.py`、`srt/managers/router/infer_batch.py`、`srt/managers/router/scheduler.py`、`srt/managers/router/model_runner.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. `recv_reqs`、`forward_queue`、`running_batch` 三者分别是什么；
> 2. 一条请求如何从 `TokenizedGenerateReqInput` 变成内部 `Req` 再进入 `Batch`；
> 3. `forward_step()` 为什么是 continuous batching 的核心状态机；
> 4. prefill / decode 为什么要拆开；
> 5. 结果何时输出给 Detokenizer，finished 请求如何被清理。

---

## 你现在在系列的哪里

- **上一章**：[第 2 章：流式响应架构](./tutorial_data_flow.md)
- **当前章节**：第 3 章，Router 调度请求进行推理
- **下一章**：[第 4 章：`sglang` 中的内存池](./memory_pool.md)

第 2 章把 Router 当成“中转站”；这一章开始把它当成真正的**调度器**。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> Router 调度的不是“一个请求一次 forward”，而是 **新请求的 prefill / EXTEND** 和 **旧请求的 decode** 这两类工作。

所以它的主线不是：

```text
请求 → forward → 返回
```

而是：

```text
新请求进入等待区
  → 被挑进 prefill batch
  → 进入 running_batch
  → 后续多轮 decode
  → 输出 / 清理 / 回收
```

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `router/manager.py`，理解 Router 的双循环；
2. 再看 `model_rpc.py` 的 `exposed_step()` 和 `forward_step()`；
3. 再看 `forward_queue`、`running_batch` 这两个核心状态；
4. 最后再看 `infer_batch.py` 和 `scheduler.py`，理解 `Req` / `Batch` 与调度策略。

你现在不用一开始就抠完所有 cache 和 shape 细节，先把**状态流转**看顺。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 5 个概念：

1. **`recv_reqs`**：Router 这一层的临时缓冲区
2. **`forward_queue`**：等待进入 prefill 的新请求队列
3. **`running_batch`**：已经 prefill 完、正在 decode 的请求集合
4. **prefill / decode**：两类工作，不同成本，不同调度意义
5. **`forward_step()`**：把这些状态串起来推进的一轮调度主循环

---

## 4. 主体讲解

### 4.1 先分清三层状态

```text
TokenizerManager
  → RouterManager.recv_reqs
  → ModelRpcServer.forward_queue
  → ModelRpcServer.running_batch
```

三者不要混：

| 名称 | 作用 |
|------|------|
| `recv_reqs` | 只是 Router 收请求时的临时缓冲 |
| `forward_queue` | 真正等待进入 prefill 的新请求队列 |
| `running_batch` | 已经在系统里跑起来、后续继续 decode 的请求集合 |

### 4.2 Router 双循环为什么成立

在 `router/manager.py` 里：

- `loop_for_recv_requests()`：只负责收请求并 append 到 `recv_reqs`
- `loop_for_forward()`：每轮取快照、调用 `model_client.step()`、把结果发给 Detokenizer

这层设计的核心思想是：

> 先把请求接住，再在统一的推理循环里推进状态。

### 4.3 一条请求进入 Router 后先发生什么

Router 不会直接对跨进程传来的 `TokenizedGenerateReqInput` 做全部调度。  
它会先把它转成内部 `Req`，然后放进：

- `forward_queue`

所以这里要区分两件事：

- **消息格式**：适合跨进程传输
- **内部状态**：适合调度和持续推进

### 4.4 `forward_step()` 为什么是核心

你可以把 `forward_step()` 看成 Router 的一轮“决策与推进”循环。它大致在做：

1. 看有没有新请求能进 prefill；
2. 看已有 `running_batch` 要不要继续 decode；
3. 跑本轮模型计算；
4. 决定哪些结果应该输出；
5. 清理 finished 请求。

所以 continuous batching 的关键并不是“batch 很大”，而是：

- 新请求可以不断插入；
- 老请求也能继续前进；
- Router 每轮都在两类工作之间做取舍。

### 4.5 prefill / decode 为什么一定要分开看

因为它们的工作性质不同：

- **prefill / EXTEND**：第一次把整段 prompt 送进去，成本更重；
- **decode**：后续每轮通常只推进一个 token，节奏更细。

如果你不先分清这两类工作，后面看：

- batch 怎么组织
- KV cache 为什么增长方式不同
- 时延和吞吐为什么会出现取舍

都会很容易混在一起。

### 4.6 输出和清理发生在什么位置

Router 不是每轮都把所有内部状态都吐出去。  
它会在适当时机把结果组装成对下游有意义的输出，再发给 Detokenizer；finished 的请求则要进入清理和回收流程。

所以这一章你先记住：

- Router 内部一直在维护比“最终文本输出”更多的状态；
- 对外输出只是这套内部状态机推进后的一个结果切片。

---

## 5. 本章实验

建议你做一个最小代码定位实验：

1. 在 `router/manager.py` 里找到 `recv_reqs`、`loop_for_recv_requests()`、`loop_for_forward()`；
2. 在 `model_rpc.py` 里找到 `forward_queue`、`running_batch`、`forward_step()`；
3. 试着自己画一张图，把“临时缓冲 → 等待队列 → 运行中 batch”三层状态画出来；
4. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照做一次调度观察。

只要你能说清每一层状态是什么，这一章的实验就达标了。

---

## 6. 迁移到其他推理框架时，你应该看什么

以后看别的推理框架，建议先找：

- 有没有等待队列和运行中 batch 的区分；
- prefill / decode 是不是分开调度；
- 谁在维护核心状态机；
- 多卡抽象差异藏在客户端、服务端还是更下层。

只要先找到这些位置，你看别的框架时也能更快抓住骨架。

---

## 7. 延伸阅读 / 基础补给链接

- [asyncio 与 async generator 最小入门](./foundations/asyncio_basics.md)
- [ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么](./foundations/zmq_pyobj_basics.md)

---

## 8. 本章对应的自建引擎里程碑

- [里程碑 2：加入最小 batch 与缓存心智模型](./build_your_engine/milestone_2_batch_and_cache.md)

这一章对应的实践重点不是实现复杂调度策略，而是先让你的引擎开始具备：

- 等待区
- 运行区
- prefill / decode 区分

这三层意识。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. `recv_reqs`、`forward_queue`、`running_batch` 的边界分别是什么？
2. 为什么 Router 不直接调度跨进程传进来的消息格式？
3. 为什么 continuous batching 的关键不只是“攒更大的 batch”？
4. prefill 和 decode 为什么一定要分开看？
5. `forward_step()` 为什么可以看作 Router 的核心状态机？

---

## 10. 本章小结

这一章最重要的是建立 Router 的三层状态视角：

- **先接住**：`recv_reqs`
- **再等待进入**：`forward_queue`
- **再持续推进**：`running_batch`

只要这三层状态你分清了，后面再看 KV cache 和前缀复用，就会顺很多。

---

## 参考资料

- `python/sglang/srt/managers/router/manager.py`
- `python/sglang/srt/managers/router/model_rpc.py`
- `python/sglang/srt/managers/router/infer_batch.py`
- `python/sglang/srt/managers/router/scheduler.py`
- `python/sglang/srt/managers/router/model_runner.py`