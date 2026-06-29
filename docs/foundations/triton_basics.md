# Triton 最小入门：tile、program id、位运算

> 这篇补给文档只讲读 AWQ Triton 代码前最够用的概念，不讲完整 Triton 教程。

---

## 你先把 Triton 想成什么

你可以先把 Triton kernel 想成：

- 有很多程序实例同时运行；
- 每个实例负责输出矩阵里的一个 tile；
- 每个实例通过 `program_id` 知道自己负责哪一块。

---

## 三个先记住的概念

### 1. `program_id`

它表示“当前这个 kernel 实例是谁”。

常见理解是：

- `axis=0`：输出矩阵上的 tile 编号
- `axis=1`：额外维度，比如 split-K 的分片编号

### 2. tile / block

矩阵不会总是整体一次算完，而是拆成小块处理。

所以当你看到：

- `BLOCK_M`
- `BLOCK_N`
- `BLOCK_K`

你可以先理解成：

- 这次 kernel 每次处理的行块、列块、K 维块大小。

### 3. 位移和掩码

AWQ 里常见：

```text
(packed >> shifts) & 0xF
```

它表达的是：

- 先把目标 4-bit 段移动到最低位；
- 再用 `0xF` 只保留低 4 位。

---

## 为什么 AWQ 算子会特别依赖这些概念

因为它不是单纯做 FP16 GEMM，而是：

- 先从打包的 `int32` 里解出 INT4
- 再在线反量化
- 最后再参与矩阵乘

所以你会同时看到：

- tile 化矩阵乘
- `program_id` 定位输出块
- 位移和掩码解包

---

## 继续回主线前，你只需要带走四句话

1. **一个 Triton kernel 会有很多实例，每个实例通过 `program_id` 知道自己负责哪块。**
2. **tile / block 表示每次处理的小矩阵块。**
3. **`>>` 是右移，`& 0xF` 是取低 4 位。**
4. **AWQ kernel 本质是“解包 + 反量化 + GEMM”。**

读完这里后，建议回到：

- [第 7 章：AWQ 算子实现](../awq_operator.md)