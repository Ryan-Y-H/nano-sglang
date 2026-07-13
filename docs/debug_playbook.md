# 调试与验证手册：debug playbook

> 这份文档不是替代主线章节，而是给整套教程提供一个统一的实践入口。
>
> 原则只有一个：**先做低侵入、可回退、可观察的验证，再去改复杂逻辑。**

---

## 这份手册是给谁的

如果你正在读 `docs` 里的主线章节，并且遇到下面任何一种情况，这份手册就是给你的：

- 你想把“看懂”变成“亲手验证一次”
- 你不知道从哪里打点、看日志、看链路
- 你想确认某一章的理解到底是不是对的
- 你想为自己的最小推理引擎设计实验节奏

---

## 调试前的一个基本原则

先做这三类动作：

1. **定位**：找到入口文件、关键对象、关键状态
2. **观察**：读日志、画链路、看状态变化
3. **验证**：跑最小请求、对照章节里的问题自己解释

不要一上来就：

- 大改代码
- 改复杂调度参数
- 一次引入很多变量

---

## 1. 最小启动方式

项目根 `README.md` 里已经给出了基础启动方式。最小可参考：

```bash
python3 -m sglang.launch_server --model-path meta-llama/Llama-2-7b-chat-hf --port 30000
```

如果你是本地模型，也可以替换成自己的模型路径。

额外常见变体：

```bash
python3 -m sglang.launch_server --model-path /path/to/llama2-model --port 30000 --tp 2
python3 -m sglang.launch_server --model-path /path/to/Llama-2-7B-AWQ --port 30000 --mem-fraction-static 0.8
```

如果你只是做主线章节里的最小验证，优先从**单卡、纯文本、最简单模型**开始。

---

## 2. 最小请求方式

### 2.1 用 OpenAI 兼容接口验证

项目根 `README.md` 里已经给出：

```bash
curl -X POST "http://localhost:30000/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-2-7b-chat-hf",
    "prompt": "What is the capital of France?",
    "max_tokens": 40,
    "temperature": 0
  }'
```

### 2.2 用教学主线里的 `/generate` 验证

主线章节更多沿着 `/generate` 来讲，因为它更贴近内部数据流。

如果你要对照章节看代码位置，可以优先在：

- `server.py` 的 `/generate`
- `tokenizer_manager.py` 的 `generate_request()`

这两个入口上做定位。

---

## 3. 每章推荐的最小验证动作

### 第 1 章：架构与进程边界

目标：确认你能把系统角色画出来。

建议动作：

- 找到 `launch_server.py`
- 找到 `srt/server.py`
- 画出主进程、Router、Detokenizer 三者关系图
- 写出 `router_port / detokenizer_port / tokenizer_port` 分别干什么
- 跑一遍 [`ipc_tutorial`](./ipc_tutorial/README.md) 的 `demo_01_pipe_sync.py` 和 `demo_02_zmq_push_pull.py`

你不需要先看生成细节，只要把系统地图画对。

### 第 2 章：流式响应链路

目标：确认你能解释“谁在等、谁在收、谁在唤醒”。

建议动作：

- 找到 `/generate`
- 找到 `TokenizerManager.generate_request()`
- 找到 `rid_to_state`、`ReqState`、`handle_loop()`
- 找到 Router 的 `recv_reqs`、`loop_for_recv_requests()`、`loop_for_forward()`
- 跑一遍 [`ipc_tutorial`](./ipc_tutorial/README.md) 的 `demo_03_zmq_pipeline.py`、`demo_04_async_dual_loop.py`、`demo_05_rpyc_rpc.py`，再用 `demo_06_full_pipeline.py` 实际 `curl` 一次流式/非流式请求

如果你能把一条请求的最小时序图复述出来，就算验证通过。

### 第 3 章：Router 调度

目标：确认你能区分三层状态。

建议动作：

- 找到 `recv_reqs`
- 找到 `forward_queue`
- 找到 `running_batch`
- 找到 `forward_step()`

自己画出：

```text
临时缓冲 → 等待队列 → 运行中 batch
```

### 第 4 章：内存池与 KV cache

目标：确认你能讲清访问链路。

建议动作：

- 找到 `ReqToTokenPool`
- 找到 `TokenToKVPool`
- 找到 `RadixCache`
- 画出 `(req_pool_idx, token_pos) → kv_slot_idx → 真实 KV 数据` 这条链路

### 第 5 章：Chunked Prefill

目标：确认你能分清“当前实现”和“设计推演”。

建议动作：

- 找到当前普通 prefill 路径
- 找到 prefill token 预算限制位置
- 画出如果支持 chunked prefill，需要新增哪些状态和边界

### 第 6 章：AWQ 量化接入

目标：确认你能讲清量化接入点。

建议动作：

- 找到模型加载阶段的量化配置读取
- 找到 `AWQConfig`
- 找到 `AWQLinearMethod`
- 找到 `linear_method` 被模型层统一调用的位置

### 第 7 章：AWQ Triton 算子

目标：确认你能讲清算子骨架。

建议动作：

- 找到 `awq_gemm_triton()`
- 找到位移和掩码逻辑
- 解释为什么这是“解包 + 反量化 + GEMM”

### 第 8 章：多模态适配

目标：确认你能讲清图像在哪里进入和汇合。

建议动作：

- 找到 `processor` / 图像预处理入口
- 找到 `pixel_values` / `image_hash` 的流动
- 找到 `<image>` 占位展开
- 找到输入嵌入替换位置

---

## 4. 推荐观察点

如果你现在还不想改代码，也可以先只做“观察式调试”：

- **看入口**：从 HTTP 路由出发，沿调用链往下追
- **看状态表**：如 `rid_to_state`、`forward_queue`、`running_batch`
- **看结构体**：如 `GenerateReqInput`、`TokenizedGenerateReqInput`、`BatchTokenIDOut`
- **看边界**：进程、线程、协程、消息格式、缓存结构

对初学者来说，这种观察式调试通常比一上来打印很多日志更高效。

---

## 5. 如果你要打点，优先打哪类点

建议优先选这三类：

### 5.1 入口点

例如：

- `/generate`
- `generate_request()`
- `loop_for_recv_requests()`
- `forward_step()`

### 5.2 状态变化点

例如：

- `rid_to_state` 何时注册 / 删除
- `recv_reqs` 何时被取快照并清空
- `forward_queue` 何时进请求
- `running_batch` 何时 merge / 清理

### 5.3 汇合点

例如：

- 文本结果何时回到 `handle_loop()`
- 多模态图像特征何时替换进 `input_embeds`
- AWQ 权重何时经由 `linear_method` 被调用

---

## 6. 调试时的阅读顺序建议

当你遇到一个新问题，优先按这个顺序排：

1. **先看主线章节**：搞清它属于哪一层问题
2. **再看基础补给**：只补当前卡住的最小背景
3. **再到源码定位**：找入口、找状态、找边界
4. **最后才做实验或打点**

这样不容易陷入“代码看了很多，但脑子里没有主线”的状态。

---

## 7. 和自建引擎支线怎么配合

如果你在同步推进 [`build_your_engine`](./build_your_engine/README.md)，建议每个阶段都做两件事：

- 用主线章节理解“工业级框架为什么这么做”
- 用这份手册设计“你自己的最小验证动作”

例如：

- 里程碑 1：先验证最小请求闭环
- 里程碑 2：再验证 batch、prefill / decode、缓存意识
- 里程碑 3：再验证扩展点分别接在哪一层

---

## 8. 和 `ipc_tutorial` 怎么配合

如果第 1、2 章里的进程通信机制你还没有亲手跑过，建议先去 [`ipc_tutorial`](./ipc_tutorial/README.md) 按顺序跑一遍 6 个 demo，再回来做这份手册里第 1、2 章的验证动作。

这条支线更适合回答“机制本身是怎么工作的”，而这份手册更适合回答“在 `nano-sglang` 真实代码里它长什么样”。两者结合，比只做一种验证更容易建立扎实的直觉。

---

## 9. 你什么时候算“真的学会了一章”

不是你把文档看完了，而是你能做到下面三件事：

1. **复述主线**：能不用翻文档讲清核心链路
2. **指出位置**：能说出关键代码对象和文件在哪
3. **设计验证**：能自己提出一个最小实验去确认理解

如果这三点你都能做到，这一章就不是“看过”，而是“学会了”。