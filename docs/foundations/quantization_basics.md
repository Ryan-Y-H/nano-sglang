# 量化最小入门：bits、group、pack_factor

> 这篇补给文档只解决一个问题：在读 AWQ 章节时，你至少要知道哪些量化术语，才不会被名字绊住。

---

## 先记住四个词

### 1. `weight_bits`

表示每个量化权重用多少 bit 表示。AWQ 这里常见是 4 bit。

### 2. `group_size`

表示多少个输入通道共享一组量化参数，例如共享同一组：

- zero point
- scale

### 3. `pack_factor`

如果一个 `int32` 里要打包多个低位宽权重，那么：

```text
pack_factor = 32 / weight_bits
```

对于 4 bit 权重：

```text
pack_factor = 32 / 4 = 8
```

也就是 1 个 `int32` 能装 8 个 4-bit 权重。

### 4. `qweight / qzeros / scales`

量化后，原来一整块连续 FP16 权重，通常不会再以“一个普通 `weight`”保存，而是拆成：

- `qweight`：打包后的低位权重
- `qzeros`：zero point
- `scales`：缩放因子

---

## 为什么需要这些额外张量

因为量化权重本身通常只是一个较小整数。想把它还原成接近原始权重的浮点值，通常需要：

```text
W_fp ≈ (W_q - zero) * scale
```

所以真正做线性层计算时，系统通常要：

- 先读 `qweight`
- 再结合 `qzeros` 和 `scales`
- 在线恢复出可参与 GEMM 的值

---

## 继续回主线前，你只需要带走三句话

1. **4 bit 权重意味着一个 `int32` 可以打包 8 个权重。**
2. **`group_size` 决定 zero / scale 按多大粒度共享。**
3. **`qweight / qzeros / scales` 一起描述量化后的线性层权重。**

读完这里后，建议回到：

- [第 6 章：AWQ 量化模型推理](../awq_quantization.md)
- [第 7 章：AWQ 算子实现](../awq_operator.md)