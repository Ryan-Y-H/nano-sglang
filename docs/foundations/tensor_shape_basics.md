# Tensor、索引表与 shape 的最小基础

> 这篇补给文档只解决一个问题：当你读 `memory_pool.py`、`infer_batch.py` 一类代码时，怎么不被 Tensor、索引和 shape 卡住。

---

## 先记住三句话

1. **`torch.Tensor` 可以先当成“放在 CPU 或 GPU 上的数组”。**
2. **本项目里很多关键状态不是 Python list，而是 Tensor。**
3. **`req_to_token[req_pool_idx, token_pos] = kv_slot` 这种写法，本质上是在做“逻辑位置 → 物理 slot”的映射。**

---

## 在内存池章节里，你最常见到什么

### 1. `mem_state`

它通常表示某一类 slot 当前是否可用，或者被引用了多少次。

例如：

- `ReqToTokenPool.mem_state`
- `TokenToKVPool.mem_state`

你可以先把它理解成“状态数组”。

### 2. `req_to_token`

这是最重要的一张二维索引表。它表达的是：

```text
(req_pool_idx, token_pos) → kv_slot_idx
```

也就是：

- 某个请求的第几个 token
- 对应到 KV pool 里的哪个 slot

### 3. `shape`

`shape` 只是“这个 Tensor 每个维度有多长”。

例如：

- `(size,)`：一维数组
- `(num_reqs, max_context_len)`：二维表

读源码时，不用一开始把所有维度都想得特别细；先判断：

- 它是一维状态数组？
- 还是二维索引表？
- 还是更高维的真正 KV 数据？

---

## 为什么 `req_to_token` 这么重要

因为它把“请求逻辑位置”和“真实 KV 存储位置”分开了。

你不要把它理解成“原始物理地址”，更准确的理解是：

> **它保存的是 slot 编号，再由这个 slot 编号去索引真正的 KV 数据。**

这也是为什么后面会有：

- 前缀复用
- 引用计数
- 回收与重分配

这些机制存在的空间。

---

## 你在第 4 章读代码时，先这样看就够了

1. 先找谁是“索引表”
2. 再找谁是“真实数据仓库”
3. 再找谁是“历史前缀目录”
4. 最后再看这三者怎么串起来

不要一开始就沉进所有 Tensor 操作细节里。

---

## 继续回主线前，你只需要带走四句话

1. **Tensor 可以先当数组理解。**
2. **`shape` 先看维度角色，不急着死抠每个数字。**
3. **`req_to_token` 是索引表，不是真实 KV 仓库。**
4. **slot 编号是连接“请求逻辑位置”和“真实 KV 数据”的桥。**

读完这里后，建议回到：

- [第 4 章：sglang 中的内存池](../memory_pool.md)