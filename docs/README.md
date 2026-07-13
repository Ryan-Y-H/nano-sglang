# nano-sglang 教学文档系列

> 这不是一组零散笔记，也不是一份只解释当前仓库的源码说明。
>
> 它是一套面向 **AI Infra 初学者** 的推理框架入门训练教材：
>
> - 用 `nano-sglang` 帮你建立对 LLM Serving 的第一张系统地图；
> - 帮你把“思想 → 实现 → 代码 → 验证”串成一条完整学习路径；
> - 最终让你不只会读源码，还能 **逐步搭出自己的最小推理引擎**。

---

## 这套文档想帮你获得什么能力

如果你按主线把这套教程学完，理想结果不是“记住了很多文件名”，而是你能逐步建立下面几种能力：

- **系统建模能力**：看到一个推理框架时，先能画出进程、模块、链路和边界。
- **机制理解能力**：知道 continuous batching、prefill / decode、KV cache、prefix cache、量化、多模态各自在解决什么问题。
- **代码映射能力**：能把抽象概念落到类、函数、字段和张量 shape 上。
- **工程阅读能力**：能继续去看别的 Serving 项目，而不是只停留在当前仓库。
- **动手搭建能力**：能沿着教程实践支线，逐步搭出一个自己的最小推理引擎。

---

## 先理解一个阅读原则

这套文档故意拆成了三类内容，因为我们不希望主线章节被大量基础补课打断。

### 1. 主线章节

主线章节负责不断推进你的核心认知，只保留“继续往下读必须知道”的信息量。

它们回答的问题是：

- 这个机制在推理框架里解决什么问题？
- `nano-sglang` 里是谁实现了它？
- 你应该先看哪几个文件、哪几个对象？
- 你能用什么小实验验证自己的理解？

### 2. 基础补给文档

如果主线中出现 `asyncio`、ZMQ、Tensor shape、Triton、量化背景等补充知识，正文只做最小解释，再给链接去独立文档展开。

你**不需要**一开始把这些附录全读完；只有在当前章节真的卡住时，再点进去补。

### 3. 自建引擎实践支线

这是一条和主线并行的实践路线。

它的目标不是复刻完整 `nano-sglang`，而是让你随着章节推进，逐步搭出一个：

- 能接请求
- 能做分词和模型调用
- 能完成最小生成闭环
- 能进一步理解 batch、prefill / decode、KV cache 等机制

的 **最小可用推理引擎**。

---

## 文档怎么组织

当前文档体系按下面四层组织：

- **系列入口**：当前这个 `README.md`
- **主线章节**：第 1 章到第 8 章
- **基础补给**：[`foundations`](./foundations/README.md)
- **实践支撑**：[`debug_playbook.md`](./debug_playbook.md)、[`ipc_tutorial`](./ipc_tutorial/README.md) 与 [`build_your_engine`](./build_your_engine/README.md)

你可以把它想象成下面这个结构：

```text
README
  ├─ 主线章节：建立系统认知
  ├─ foundations：哪里不会补哪里
  ├─ debug_playbook：统一实验 / 打点 / 验证入口
  ├─ ipc_tutorial：进程通信专项动手 demo（配合第 1-2 章）
  └─ build_your_engine：把理解转成自己的最小推理引擎
```

其中 [`ipc_tutorial`](./ipc_tutorial/README.md) 是一条专门针对**进程通信机制**的动手实践支线：它把第 1 章“进程和端口”、第 2 章“流式响应”里涉及的 `Pipe`、ZMQ PUSH/PULL、asyncio 双循环、rpyc RPC 拆成 6 个可以逐步运行的最小 demo，让你不只是读懂，还能亲手跑一遍每一种通信机制。

---

## 推荐阅读方式

如果你是第一次接触 AI Infra，建议这样读：

### 第一步：只读主线，不要一开始掉进细节里

按章节顺序读：

1. [第 1 章：从进程和端口开始看架构](./architecture.md)
2. [第 2 章：流式响应架构](./tutorial_data_flow.md)
3. [第 3 章：Router 调度请求进行推理](./router_scheduling.md)
4. [第 4 章：`sglang` 中的内存池](./memory_pool.md)
5. [第 5 章：Chunked Prefill](./chunked_prefill.md)
6. [第 6 章：AWQ 量化模型推理](./awq_quantization.md)
7. [第 7 章：AWQ 算子实现](./awq_operator.md)
8. [第 8 章：多模态模型加载和适配](./multimodal_adaptation.md)

### 第二步：遇到知识缺口，再去补给文档

例如：

- 看不懂协程唤醒，就去看 `foundations` 里的 `asyncio` 文档；
- 看不懂 KV 索引和 shape，就去看 Tensor / shape 补给文档；
- 看不懂 Triton 或位运算，就去看对应基础文档。

### 第三步：每学完一段，就去做最小实验

优先从 [`debug_playbook.md`](./debug_playbook.md) 里找对应的启动、打点、观察路径。不要只读不验证。

如果你学的是第 1 章或第 2 章，还可以额外去 [`ipc_tutorial`](./ipc_tutorial/README.md) 里跑对应的 demo：这些 demo 会真实起进程、真实用 ZMQ/RPC 通信，比只读文字描述更容易建立直觉。

### 第四步：同步推进自己的最小推理引擎

每学完几章，就去 [`build_your_engine`](./build_your_engine/README.md) 里完成一个实践里程碑。这样最后留下来的不只是理解，还有你亲手搭出来的系统骨架。

---

## 章节路线图

| 编号 | 标题 | 一句话定位 | 你会建立什么能力 | 前置 | 下一章 |
|------|------|------------|------------------|------|--------|
| **第 1 章** | [从进程和端口开始看架构](./architecture.md) | 先看系统起了哪些进程、线程和端口，以及它们如何连起来。 | 先画系统拓扑图，不一上来就陷进代码细节。 | 无 | 第 2 章 |
| **第 2 章** | [流式响应架构](./tutorial_data_flow.md) | 沿着一条 `/generate` 请求，看它如何被异步唤醒并最终流式返回。 | 建立请求数据流和协程唤醒模型。 | 第 1 章 | 第 3 章 |
| **第 3 章** | [Router 调度请求进行推理](./router_scheduling.md) | 解释 Router 如何收请求、攒 batch、驱动 continuous batching。 | 建立调度视角，理解 prefill / decode 的推进方式。 | 第 2 章 | 第 4 章 |
| **第 4 章** | [sglang 中的内存池](./memory_pool.md) | 解释请求池、KV cache 池、RadixCache 与内存复用。 | 建立 KV cache、索引表、前缀复用的内存心智模型。 | 第 3 章 | 第 5 章 |
| **第 5 章** | [Chunked Prefill](./chunked_prefill.md) | 解释为什么要拆分 prefill，以及它如何影响吞吐与时延。 | 学会区分“当前实现”和“设计推演”，理解长 prompt 调度。 | 第 4 章 | 第 6 章 |
| **第 6 章** | [AWQ 量化模型推理](./awq_quantization.md) | 解释量化模型如何被加载和运行。 | 建立量化接入层的抽象视角，而不是只记算子名。 | 第 5 章 | 第 7 章 |
| **第 7 章** | [AWQ 算子实现](./awq_operator.md) | 下钻到量化算子与 Triton/Tensor Core 层实现。 | 学会从 shape、tile、位运算去阅读底层 kernel。 | 第 6 章 | 第 8 章 |
| **第 8 章** | [多模态模型加载和适配](./multimodal_adaptation.md) | 解释图像输入、processor、多模态请求链路。 | 建立多模态输入如何进入同一推理主线的认知。 | 第 6-7 章 | 结束 |

---

## 实践路线图：如何逐步搭出自己的最小推理引擎

你可以把主线章节理解成“看懂现有系统”，把实践支线理解成“把理解变成自己的东西”。

为和 [`build_your_engine`](./build_your_engine/README.md) 保持一致，建议按下面 3 个阶段推进：

- **阶段 1：跑通最小请求闭环**
  - 目标：能接一个文本请求，完成最小分词、模型调用和结果返回
  - 对应章节：第 1-2 章
  - 对应里程碑：里程碑 1
  - 配套动手 demo：[`ipc_tutorial`](./ipc_tutorial/README.md) 的 demo 01-06
- **阶段 2：加入 batch 与 KV cache 心智模型**
  - 目标：开始理解等待区、运行区、prefill / decode 区分，以及最小缓存映射
  - 对应章节：第 3-4 章
  - 对应里程碑：里程碑 2
- **阶段 3：识别扩展点**
  - 目标：知道长 prompt、量化、多模态分别应该接在哪一层
  - 对应章节：第 5-8 章
  - 对应里程碑：里程碑 3

请注意：

> 这条实践路线的目标是 **最小可用引擎**，不是一次性做成完整工业级 Serving 框架。

---

## 半天快速开始：先跑通最小学习闭环

如果你现在只打算先投入半天时间，我建议先完成下面这个最小闭环：

- 读完 [第 1 章：从进程和端口开始看架构](./architecture.md)
- 读完 [第 2 章：流式响应架构](./tutorial_data_flow.md)
- 跑一遍 [`ipc_tutorial`](./ipc_tutorial/README.md) 的 demo 01-04，亲手感受一次进程同步、ZMQ 通信和 asyncio 双循环
- 对照 [`debug_playbook.md`](./debug_playbook.md) 跑一次最小请求
- 去 [`build_your_engine`](./build_your_engine/README.md) 看第一个实践里程碑

如果你完成了这一步，你至少应该能回答：

- 服务里有哪些进程、线程和协程？
- 一条 `/generate` 请求是如何被唤醒并返回的？
- 为什么这套系统不是“HTTP 收请求 → 直接模型 forward → 返回”这么简单？
- 你自己的最小推理引擎第一步应该先做什么？

---

## 这一套文档和项目 README 的关系

- 项目根目录的 `README.md`：更偏项目介绍、安装、使用方法
- `docs/README.md`：更偏**训练教材入口**、**源码学习路线图**、**实践支线导航**

如果你的目标是“先把项目跑起来”，优先看项目根目录 `README.md`；
如果你的目标是“系统学会推理框架”，优先从当前这个 `docs/README.md` 开始。