# 第 5 章：Chunked Prefill

> **系列位置**：第 5 章  
> **适合谁读**：已经读完 [第 4 章：`sglang` 中的内存池](./memory_pool.md)，知道 `ReqToTokenPool`、`TokenToKVPool`、`RadixCache` 如何配合工作，现在想继续理解“长 prompt 为什么不能总是一次性 prefill 完”的读者。  
> **建议前置**：理解 prefill / EXTEND、decode、KV cache 基本概念即可。  
> **源码锚点**：`srt/managers/router/model_rpc.py`、`srt/managers/router/infer_batch.py`、`srt/managers/router/model_runner.py`、`srt/managers/router/radix_cache.py`、`srt/memory_pool.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. 为什么长 prompt 的 prefill 不能只靠 `max_prefill_num_token` 粗暴限制；
> 2. `Chunked Prefill` 切的到底是什么；
> 3. 为什么它本质上是调度层问题，而不是 decode 逻辑问题；
> 4. 当前 `nano-sglang` 已有实现和教学中的设计推演边界在哪里；
> 5. 如果以后真的要落地 chunked prefill，主要要改哪些边界。

---

## 你现在在系列的哪里

- **上一章**：[第 4 章：`sglang` 中的内存池](./memory_pool.md)
- **当前章节**：第 5 章，Chunked Prefill
- **下一章**：[第 6 章：AWQ 量化模型推理](./awq_quantization.md)

前一章解释的是“KV 存在哪”；这一章解释的是“prompt 太长时，第一次写 KV 应该怎么拆”。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> Chunked Prefill 切的不是 decode，而是 **新请求第一次进入系统时的 EXTEND / prefill 阶段**。

它的核心目标是：

- 不让超长 prompt 一次性占住很重的 prefill；
- 允许长请求按 token 预算分几轮把 KV 写进去；
- 最后只在最后一块结束后，才真正进入后续 decode。

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先回忆第 3 章里普通 prefill 的进入路径；
2. 再看当前 `get_new_fill_batch()` 对 prefill token 预算的限制；
3. 再理解“允许一个请求先跑一部分”到底意味着什么；
4. 最后再看设计推演部分，不要一开始就把推演内容误当成仓库现状。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 4 个结论：

1. **长 prompt 最重的通常是第一次 prefill，不是后续 decode。**
2. **当前实现已经有限制 prefill token 数的预算机制。**
3. **Chunked Prefill 想解决的是“一个请求能不能先跑一部分”。**
4. **这主要影响调度和状态维护，而不是语言模型 decode 主逻辑。**

---

## 4. 当前实现与设计推演边界

这一章必须先明确一个边界：

### 当前仓库里已经存在的东西

- 普通 prefill / decode 路径
- `get_new_fill_batch()` 对 prefill token 的预算限制
- 现有 KV cache、前缀复用、请求队列等基础设施

### 这一章里用于教学推演的东西

- `ChunkedReq`
- `PendingReq`
- `PrefillAdder`
- “被切块请求下轮优先续跑”的明确调度设计

也就是说：

> 本章不是在说这些类已经完整存在于当前仓库中，而是在借现有实现说明：**如果要把 chunked prefill 做完整，系统边界会怎么变化。**

---

## 5. 主体讲解

### 5.1 为什么只靠 `max_prefill_num_token` 还不够

当前实现已经会限制一轮 prefill 中允许处理的 token 总量。  
但这层限制解决的是：

- “本轮能不能把这个请求整个放进去”

而不是：

- “如果整个放不进去，能不能先跑前一部分”

于是超长 prompt 会遇到典型问题：

- 要么一直等；
- 要么一旦进来了就占住一次很重的 prefill。

### 5.2 Chunked Prefill 真正改变了什么

普通 prefill 更像：

```text
prompt[0:N]
  → 一次 EXTEND
  → 写完所有 prompt KV
  → 进入 decode
```

Chunked Prefill 更像：

```text
prompt[0:N]
  → EXTEND chunk 1
  → EXTEND chunk 2
  → ...
  → EXTEND final chunk
  → 只在最后一块后进入 decode
```

中间各块的职责都只是：

- 继续把 prompt 的一部分写入 KV

而不是：

- 中途开始正式生成回答

### 5.3 为什么这是调度层问题

因为它真正新增的是：

- 请求被拆成“完整请求状态”和“本轮要跑的块”两层含义；
- 调度器需要管理 token 预算、续跑优先级、KV 和 request slot 保留；
- 中间块跑完后，请求还不能像普通 prefill 那样直接进入 decode。

所以它主要影响的是：

- 等待队列
- 状态机
- 本轮 batch 如何构成
- 资源如何保留到下一轮

### 5.4 如果以后真的落地，最可能改哪些边界

从教学角度看，完整落地 chunked prefill 往往会改到这些地方：

- 请求状态：区分“完整请求”和“本轮 chunk”
- 批调度：支持“长请求先跑前一部分”
- 预算管理：记录本轮 token 预算和保留资源
- 续跑优先级：被切块请求通常需要在下一轮优先续上

你不一定现在就实现它，但至少要能看懂：**它为什么不是在模型 forward 里随手加几行 if 就能完成。**

---

## 6. 本章实验

建议你做一个最小设计实验：

1. 在 `model_rpc.py` 里找到当前 prefill 进入路径；
2. 说明当前实现里“整段 prompt 一次性进入 EXTEND”的假设藏在哪；
3. 画出一张“如果切块，哪些状态会新增”的草图；
4. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照看当前 prefill 观察点。

如果你能明确说出“现状”和“理想设计”分别是什么，这一章实验就达标了。

---

## 7. 迁移到其他推理框架时，你应该看什么

以后看别的框架，也建议优先找：

- 长 prompt 优化影响的是调度层、缓存层，还是模型层；
- 被切块请求如何保存中间状态；
- 预算控制在什么地方做；
- 长请求和短请求之间的公平性如何平衡。

这样你不会把 chunked prefill 误看成一个单独算子优化，而会更自然地把它当成系统设计问题。

---

## 8. 延伸阅读 / 基础补给链接

- [第 3 章：Router 调度请求进行推理](./router_scheduling.md)
- [第 4 章：sglang 中的内存池](./memory_pool.md)

---

## 9. 本章对应的自建引擎里程碑

- [里程碑 3：识别长 prompt、量化、多模态的接入点](./build_your_engine/milestone_3_extension_points.md)

这一章对应的实践重点不是马上实现 chunked prefill，而是先能指出：如果未来要做，它应该动调度层、状态层和资源管理层的哪些边界。

---

## 10. 老师提问

试着不用翻文档，自己回答：

1. Chunked Prefill 切的是哪一阶段，不切的是哪一阶段？
2. 为什么它不能只靠一个 `max_prefill_num_token` 限制来解决？
3. 为什么它首先是调度层问题？
4. 本章里哪些内容是当前仓库已有，哪些是设计推演？
5. 如果未来要落地，它最可能改动哪些系统边界？

---

## 11. 本章小结

这一章最重要的结论有两个：

1. **Chunked Prefill 切的是长 prompt 的 prefill / EXTEND，而不是 decode。**
2. **它主要是调度和状态管理问题，不是简单的模型层改动。**

如果你把这两件事想清楚，后面看别的推理框架时也更容易判断：一个“长 prompt 优化”到底属于哪一层。

---

## 参考资料

- `python/sglang/srt/managers/router/model_rpc.py`
- `python/sglang/srt/managers/router/infer_batch.py`
- `python/sglang/srt/managers/router/model_runner.py`
- `python/sglang/srt/managers/router/radix_cache.py`
- `python/sglang/srt/memory_pool.py`