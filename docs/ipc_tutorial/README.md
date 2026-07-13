# 进程通信动手 Demo：ipc_tutorial

> **系列位置**：实践支撑之一，配合 [第 1 章：从进程和端口开始看架构](../architecture.md) 与 [第 2 章：流式响应架构](../tutorial_data_flow.md)。
> **适合谁读**：已经读过第 1、2 章的角色地图和请求时序图，但还想亲手跑一遍 `Pipe`、ZMQ、asyncio 双循环、rpyc 这些通信机制本身的读者。
> **和 `foundations` 的区别**：`foundations` 用文字讲清楚一个概念该怎么理解；这里用可以直接运行的最小代码，让你实际看到进程之间是怎么互相说话的。

---

## 这个目录解决什么问题

第 1、2 章讲清楚了 `nano-sglang` **为什么**要拆成主进程 + Router 子进程 + Detokenizer 子进程，以及一条请求**如何**跨越这些边界被处理。

但如果你从没亲手写过 `mp.Pipe`、ZMQ PUSH/PULL、`asyncio` 双循环或 rpyc RPC，光靠读文字很难建立扎实的直觉。

这个目录把主线里提到的每一种通信机制拆成一个独立、可以单独运行、代码量很小的 demo，按顺序跑下来，你会从“知道大概是这么回事”变成“亲眼看过它真实跑起来的样子”。

---

## 建议什么时候来跑这里

- 读完第 1 章后：跑 `demo_01`、`demo_02`，对应“进程启动同步”和“ZMQ 基础”
- 读完第 2 章后：跑 `demo_03` ~ `demo_06`，对应“环形流水线”“双循环”“RPC”和“完整链路”

不建议跳过主线直接从这里开始，因为这里的注释假设你已经知道这些机制在 `nano-sglang` 里对应哪个角色。

---

## 架构全景

```
用户请求 (HTTP)
     │
     ▼
┌─────────────────┐      ZMQ PUSH       ┌─────────────────┐      ZMQ PUSH       ┌─────────────────┐
│  TokenizerMgr   │ ──────────────────▶  │   RouterMgr     │ ──────────────────▶  │ DetokenizerMgr  │
│  (主进程)        │                      │  (子进程)        │                      │  (子进程)        │
│                 │ ◀──────────────────  │                 │                      │                 │
└─────────────────┘      ZMQ PUSH       └────────┬────────┘                      └─────────────────┘
     │                                           │                                        │
     │  ◀─────────────────────────────────────────────────────────────────────────────────┘
     ▼                                           │ rpyc RPC
  返回响应                                        ▼
                                          ┌─────────────────┐
                                          │  ModelRpcServer  │ × tp_size (每GPU一个)
                                          │  (子进程)        │
                                          └─────────────────┘
```

## 运行方式

```bash
cd nano-sglang/docs/ipc_tutorial
python demo_01_pipe_sync.py
python demo_02_zmq_push_pull.py
python demo_03_zmq_pipeline.py
python demo_04_async_dual_loop.py
python demo_05_rpyc_rpc.py
python demo_06_full_pipeline.py
```

## 课程目录

| Demo | 知识点 | 对应源码 | 对应主线章节 |
|------|--------|----------|--------------|
| 01 | mp.Pipe 进程启动同步 | `server.py:97-128` | 第 1 章 4.2 节 |
| 02 | ZMQ PUSH/PULL 基础 | 各 manager 的 `__init__` | 第 1 章 4.3 节 |
| 03 | 三进程环形流水线 | 整体架构 | 第 1 章全貌 / 第 2 章前置 |
| 04 | asyncio 双循环 + 批处理 | `router/manager.py:35-63` | 第 2 章 4.5 节 |
| 05 | rpyc 远程过程调用 | `router/model_rpc.py:450-520` | 第 2 章 4.6 节 |
| 06 | **完整 mini 推理服务** | 所有模块协作 (可 curl 测试) | 第 2 章第 5 节完整时序图 |

## Demo 06 详解 — 完整请求生命周期

```
curl POST /generate
    │
    ▼
┌─────────── 主进程 ───────────────────────────────────────┐
│  FastAPI handler                                         │
│    │                                                     │
│    ▼                                                     │
│  TokenizerManager.generate_request()                     │
│    ├─ 分词: "Hello world" → [101, 102]                   │
│    ├─ ZMQ send_pyobj → Router                            │
│    ├─ 注册 ReqState + Event                              │
│    └─ await event.wait()  ← ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐     │
│                                                    │     │
│  TokenizerManager.handle_loop() (后台协程)          │     │
│    ├─ await recv_pyobj() ← Detokenizer             │     │
│    └─ event.set()  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┘     │
│                                                          │
│    ▼                                                     │
│  yield result → HTTP response                            │
└──────────────────────────────────────────────────────────┘
```

运行后用 curl 测试:
```bash
# 非流式 — 等全部生成完一次返回
curl -X POST http://127.0.0.1:18000/generate \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello world", "max_new_tokens": 5}'

# 流式 — 逐 token 返回
curl -X POST http://127.0.0.1:18000/generate \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello world", "max_new_tokens": 5, "stream": true}'
```

---

## 跑完之后，建议回到哪里

- 跑完 demo 01-02 后，回到 [第 1 章：从进程和端口开始看架构](../architecture.md) 第 5 节，重新做一次“画角色图”的实验，检查你是否能把每个 demo 对应到图里的某个箭头。
- 跑完 demo 03-06 后，回到 [第 2 章：流式响应架构](../tutorial_data_flow.md) 第 5 节的完整时序图，逐行对照你刚跑过的 `demo_06_full_pipeline.py`。
- 如果你在同步推进 [`build_your_engine`](../build_your_engine/README.md)，可以在完成里程碑 1 之后，参考 demo 03-06 把自己的单进程骨架逐步拆成多进程/多角色。
- 如果某个 demo 里的 `asyncio` 或 ZMQ 语法看不懂，回到 [`foundations`](../foundations/README.md) 里的 [并发单位速读](../foundations/concurrency_basics.md)、[asyncio 最小入门](../foundations/asyncio_basics.md)、[ZMQ 语义](../foundations/zmq_pyobj_basics.md) 补一下背景。
