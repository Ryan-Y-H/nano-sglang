# 第 4 章：sglang 中的内存池

> **系列位置**：第 4 章  
> **适合谁读**：已经读完 [第 3 章：Router 调度请求进行推理](./router_scheduling.md)，知道 Router 如何挑请求、推进 prefill / decode，现在想继续看懂 KV cache 到底存在哪里、如何复用、何时释放的读者。  
> **建议前置**：理解 `Req`、`Batch`、`forward_queue`、`running_batch`、prefill / decode 的基本含义即可；如果你对 Tensor、索引表和 shape 还不稳，先看基础补给。  
> **源码锚点**：`srt/memory_pool.py`、`srt/managers/router/infer_batch.py`、`srt/managers/router/radix_cache.py`、`srt/managers/router/model_rpc.py`、`srt/managers/router/model_runner.py`、`srt/layers/radix_attention.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. `ReqToTokenPool`、`TokenToKVPool`、`RadixCache` 三者分别管理什么；
> 2. `req_to_token[req_pool_idx, token_pos] -> kv_slot` 这张二维索引表为什么关键；
> 3. prefill 阶段如何复用命中的前缀 KV，又如何为未命中的 token 申请新 slot；
> 4. decode 阶段为什么通常每轮只新增一个 KV slot；
> 5. 请求完成后为什么不是简单“全删”，而是要把可复用部分写回 `RadixCache`。

---

## 你现在在系列的哪里

- **上一章**：[第 3 章：Router 调度请求进行推理](./router_scheduling.md)
- **当前章节**：第 4 章，`sglang` 中的内存池
- **下一章**：[第 5 章：Chunked Prefill](./chunked_prefill.md)

第 3 章回答的是“谁先跑”；这一章回答的是“跑的时候 KV 到底放在哪、怎么复用、怎么回收”。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> `nano-sglang` 的内存池不是一个单独对象，而是 **请求索引表 + 真实 KV 仓库 + 历史前缀目录** 三层结构一起工作。

对应到三个关键结构就是：

- `ReqToTokenPool`
- `TokenToKVPool`
- `RadixCache`

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `memory_pool.py`，知道两个 pool 分别管什么；
2. 再看 `radix_cache.py`，理解“历史前缀目录”这层；
3. 再看 `infer_batch.py` / `model_rpc.py`，看 prefill、decode 和 finish 阶段如何使用这些结构；
4. 最后再回到 `radix_attention.py`，把“索引表 → KV 数据”的访问链路串起来。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 5 个结论：

1. **`ReqToTokenPool`**：保存“请求第几个 token 对应哪个 KV slot”的索引表
2. **`TokenToKVPool`**：保存真正的 K/V Tensor 与 slot 状态
3. **`RadixCache`**：保存“历史 token 前缀 → KV slot 列表”的可复用目录
4. **prefill**：第一次为一段 prompt 建立 KV，可能复用前缀，也可能新申请 slot
5. **decode**：后续每轮通常只为每个请求再新增一个 slot

如果你对 Tensor、索引、shape 不稳，先补：

- [Tensor、索引表与 shape 的最小基础](./foundations/tensor_shape_basics.md)

---

## 4. 主体讲解

### 4.1 三层结构各自负责什么

| 结构 | 你现在先把它理解成什么 |
|------|------------------------|
| `ReqToTokenPool` | 当前运行请求的“索引表” |
| `TokenToKVPool` | 真正存 K/V 的“仓库” |
| `RadixCache` | 可复用历史前缀的“目录” |

最容易混淆的是：

- `ReqToTokenPool` 和 `RadixCache` 都会看到 KV slot 索引；
- 但一个面向“当前运行请求”，一个面向“历史可复用前缀”。

### 4.2 为什么 `req_to_token` 这张表这么关键

访问链路可以先记成：

```text
(req_pool_idx, token_pos)
  → req_to_token 查表
  → kv_slot_idx
  → TokenToKVPool.kv_data[layer_id][kv_slot_idx]
  → 真实 K / V
```

所以 `req_to_token` 不是“真实 KV 数据”，而是：

> **把请求逻辑位置翻译成缓存 slot 的索引表。**

这一步一旦理解，后面很多设计都会顺起来：

- 为什么值得做前缀复用；
- 为什么 slot 能被共享；
- 为什么需要引用计数；
- 为什么释放和回收不能只看“请求结束没结束”。

### 4.3 prefill 时到底发生了什么

prefill 阶段你可以先这样理解：

1. 新请求进入系统；
2. 先去 `RadixCache` 看有没有命中的历史前缀；
3. 命中的部分直接复用已有 KV slot；
4. 没命中的部分再去 `TokenToKVPool` 申请新 slot；
5. 最后把这一整段“逻辑位置 → KV slot”关系写进 `ReqToTokenPool`。

所以 prefill 并不只是“做一次前向”，它还在同时建立一整套缓存映射关系。

### 4.4 decode 为什么增长方式不同

decode 阶段通常每轮每个请求只推进一个新 token。  
所以相比 prefill，它对 KV cache 的增长更像：

- 在已有历史上再追加一个 slot；
- 而不是第一次那样为整段 prompt 批量建立映射。

这也是为什么你必须先把 prefill / decode 分开看。

### 4.5 finish 时为什么不是简单全删

请求完成后，系统当然要释放“只属于当前请求”的部分。  
但如果这个请求里有一段前缀将来还值得复用，那么更好的做法是：

- 把这段前缀对应的 KV 映射保留到 `RadixCache`
- 只释放不再需要的那部分资源

所以 finish 阶段的核心不是“把所有东西删光”，而是：

- **释放不可复用部分**
- **保留可复用部分**

### 4.6 为什么还要有引用计数和驱逐

只要存在共享前缀，就会出现一个问题：

- 某些 KV slot 可能同时被多个请求或缓存目录引用

所以系统必须知道：

- 哪些 slot 还在被使用；
- 哪些 slot 可以安全回收；
- 哪些历史前缀在空间紧张时值得优先驱逐。

这就是引用计数和驱逐策略存在的根本原因。

---

## 5. 本章实验

建议做一个最小结构实验：

1. 在 `memory_pool.py` 里找到 `ReqToTokenPool` 和 `TokenToKVPool`；
2. 在 `radix_cache.py` 里找到 `match_prefix()`、`insert()` 或引用计数相关逻辑；
3. 自己画一张图，把“请求逻辑位置 → slot 编号 → 真实 KV 数据”这条链路画出来；
4. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照做一次缓存观察。

如果你能把这条访问链路画清楚，这一章的核心就已经抓住了。

---

## 6. 迁移到其他推理框架时，你应该看什么

以后看别的框架，也建议优先找：

- 请求逻辑位置和真实缓存位置是否分离；
- KV cache 真正存在哪一层；
- 前缀复用目录在哪里；
- finish 后是怎么处理可复用前缀的；
- 空间紧张时用什么回收或驱逐策略。

只要把这几个问题问清楚，KV cache 体系通常就不会太乱。

---

## 7. 延伸阅读 / 基础补给链接

- [Tensor、索引表与 shape 的最小基础](./foundations/tensor_shape_basics.md)

---

## 8. 本章对应的自建引擎里程碑

- [里程碑 2：加入最小 batch 与缓存心智模型](./build_your_engine/milestone_2_batch_and_cache.md)

这一章对应的实践重点不是一次实现完整高性能 KV cache，而是先让你的系统具备：

- 逻辑位置和缓存位置分离的意识；
- 前缀可以复用的意识；
- 资源需要回收和驱逐的意识。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. `ReqToTokenPool`、`TokenToKVPool`、`RadixCache` 各自负责什么？
2. 为什么 `req_to_token` 不是“真实 KV 数据本身”？
3. prefill 阶段为什么既可能复用旧 KV，也可能申请新 slot？
4. decode 阶段为什么增长方式和 prefill 不一样？
5. finish 时为什么不是把所有 KV 直接全删？

---

## 10. 本章小结

这一章最重要的是把三层结构分清：

- **索引表**：`ReqToTokenPool`
- **真实仓库**：`TokenToKVPool`
- **历史目录**：`RadixCache`

只要这三层关系立住了，后面看 chunked prefill、前缀复用、驱逐策略时就不会失焦。

---

## 参考资料

- `python/sglang/srt/memory_pool.py`
- `python/sglang/srt/managers/router/infer_batch.py`
- `python/sglang/srt/managers/router/radix_cache.py`
- `python/sglang/srt/managers/router/model_rpc.py`
- `python/sglang/srt/managers/router/model_runner.py`
- `python/sglang/srt/layers/radix_attention.py`