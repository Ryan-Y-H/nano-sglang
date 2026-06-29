# 第 7 章：AWQ 算子实现

> **系列位置**：第 7 章  
> **适合谁读**：已经读完 [第 6 章：AWQ 量化模型推理](./awq_quantization.md)，知道 AWQ 权重如何被加载和注入线性层，现在想继续看懂 Triton 内核如何完成“解包 + 反量化 + GEMM”的读者。  
> **建议前置**：理解矩阵乘法、INT4 打包、`group_size`、`pack_factor` 的基本含义即可；不要求你已经精通 Triton。  
> **源码锚点**：`srt/layers/quantization/awq_triton.py`、`srt/layers/quantization/awq.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. `awq_gemm_triton()` 的输入输出张量大致是什么形状；
> 2. 为什么 AWQ 算子本质上是“在线反量化的矩阵乘”；
> 3. 为什么会出现位移和掩码这类操作；
> 4. Triton kernel 为什么按 tile 覆盖输出矩阵；
> 5. `split_k_iters` 为什么意味着最后要做一次归并。

---

## 你现在在系列的哪里

- **上一章**：[第 6 章：AWQ 量化模型推理](./awq_quantization.md)
- **当前章节**：第 7 章，AWQ 算子实现
- **下一章**：[第 8 章：多模态模型加载和适配](./multimodal_adaptation.md)

上一章你看到的是“AWQ 如何接进系统”；这一章继续看“AWQ 在线性层底下到底怎么算”。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> AWQ kernel 做的不是“先把整个权重反量化成 FP16 再普通 GEMM”，而是 **边解包 INT4、边反量化、边做矩阵乘**。

所以它本质上仍然是 GEMM，只不过权重不是以普通 FP16 矩阵的形态存在。

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `awq_gemm_triton()` 这个 Python 包装函数；
2. 再看 kernel 的输入输出形状；
3. 再看位移、掩码和 group 级别参数如何参与解包与反量化；
4. 最后再去理解 grid、tile 和 `split_k_iters`。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 4 个结论：

1. **AWQ 最终还是在做矩阵乘。**
2. **`qweight` / `qzeros` 是打包后的低位数据，所以需要解包。**
3. **`scales` 和 `qzeros` 参与在线反量化。**
4. **Triton kernel 会按 tile 负责输出矩阵的一部分。**

如果你对 tile、program id、位移和掩码还不稳，先补：

- [Triton 最小入门：tile、program id、位运算](./foundations/triton_basics.md)
- [量化最小入门：bits、group、pack_factor](./foundations/quantization_basics.md)

---

## 4. 主体讲解

### 4.1 `awq_gemm_triton()` 先做什么

这一层还不是 kernel 本体，而是 Python 侧包装函数。  
它大致负责：

- 读输入和权重张量形状
- 做合法性检查
- 配置 Triton grid
- 分配结果张量
- 启动 kernel
- 在需要时对 split-K 结果做归并

所以它更像“host 端调度与参数准备层”。

### 4.2 为什么说它是“在线反量化的 GEMM”

普通线性层你可以想成：

```text
C = A @ W
```

AWQ 仍然在做这件事，只是 `W` 并不是直接以完整浮点矩阵存在，而是要靠：

- `qweight`
- `qzeros`
- `scales`

在 kernel 里恢复出可参与计算的值。

也就是说，真正的执行更像：

```text
读取打包权重
  → 解出 INT4
  → 用 zero / scale 还原
  → 再参与 GEMM
```

### 4.3 为什么会出现 `>>` 和 `& 0xF`

因为多个 4-bit 权重被打包进一个 `int32` 里。  
所以想拿出其中某个权重时，就要：

- 先右移，把目标 4-bit 段移到最低位；
- 再用 `0xF` 取低 4 位。

所以当你看到类似：

```text
(packed >> shifts) & 0xF
```

不要慌，它本质上就是“把打包的低位权重拆出来”。

### 4.4 Triton 为什么总在谈 tile 和 grid

因为输出矩阵不会整体一次算完，而是拆成很多小块。  
每个 kernel 实例负责输出矩阵的一块 tile，再由 grid 把所有 tile 覆盖起来。

所以你可以先把 Triton 这一层理解成：

- `program_id` 决定“我负责哪块输出”
- `BLOCK_M / BLOCK_N / BLOCK_K` 决定“这块有多大”

这和很多普通 tiled GEMM 的思路是一致的。

### 4.5 `split_k_iters` 为什么最后要归并

当 K 维被拆成多个分片并行计算时，每个分片只得到部分累加结果。  
所以最后还需要有一步把这些部分和再合起来。

这就是为什么你会看到：

- 先沿 K 维做 split
- 最后再做一次归并 / 求和

这里你先抓住“为什么要合并”就够了，不必一开始就陷入所有 kernel 细节。

---

## 5. 本章实验

建议你做一个最小阅读实验：

1. 在 `awq_triton.py` 里找到 `awq_gemm_triton()`；
2. 说明它在 host 端准备了哪些东西；
3. 找到位移和掩码相关逻辑，解释它为什么是在“解包 INT4”；
4. 自己用一句话总结：为什么这不是普通 FP16 GEMM；
5. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照第 7 章的验证动作做一次最小核对。

如果你能把“解包 → 反量化 → GEMM”这条链说清楚，这一章实验就达标了。

---

## 6. 迁移到其他推理框架时，你应该看什么

以后看别的量化 kernel，也建议优先找：

- 权重是如何打包保存的；
- zero / scale 是按什么粒度组织的；
- kernel 是先整体反量化还是在线反量化；
- tile、grid、split-K 是怎么参与矩阵乘的。

这样你不会被具体实现细节淹没，而能先抓住算子骨架。

---

## 7. 延伸阅读 / 基础补给链接

- [Triton 最小入门：tile、program id、位运算](./foundations/triton_basics.md)
- [量化最小入门：bits、group、pack_factor](./foundations/quantization_basics.md)

---

## 8. 本章对应的自建引擎里程碑

- [里程碑 3：识别长 prompt、量化、多模态的接入点](./build_your_engine/milestone_3_extension_points.md)

这一章对应的实践重点不是马上自己写 Triton kernel，而是先能指出：如果未来系统要支持量化底层算子，它最关键的输入、解包逻辑和计算阶段分别在哪里。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. 为什么 AWQ kernel 仍然可以看成一种 GEMM？
2. 为什么它需要 `qweight / qzeros / scales` 共同参与？
3. `>>` 和 `& 0xF` 在这里到底是在干什么？
4. Triton 的 tile / grid 视角为什么重要？
5. `split_k_iters` 为什么意味着最后还要做归并？

---

## 10. 本章小结

这一章真正要抓住的，不是每一个 Triton 宏参数，而是：

1. **AWQ kernel 本质上是“解包 + 反量化 + GEMM”。**
2. **Triton 只是把这件事按 tile 方式并行组织起来。**

只要这两点清楚了，你以后再去看别的量化 kernel，也更容易先抓住主干。

---

## 参考资料

- `python/sglang/srt/layers/quantization/awq_triton.py`
- `python/sglang/srt/layers/quantization/awq.py`