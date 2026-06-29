# 第 6 章：AWQ 量化模型推理

> **系列位置**：第 6 章  
> **适合谁读**：已经读完 [第 5 章：Chunked Prefill](./chunked_prefill.md)，知道模型 forward 前的请求和缓存主线，现在想继续看懂“量化模型为什么不需要改每个模型层 forward 代码”的读者。  
> **建议前置**：理解线性层、矩阵乘法，以及 FP16 / INT4 的大致区别即可；不需要先懂 Triton 内核，第 7 章会专门讲算子。  
> **源码锚点**：`srt/managers/router/model_runner.py`、`srt/layers/linear.py`、`srt/layers/quantization/base_config.py`、`srt/layers/quantization/awq.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. `nano-sglang` 如何识别 AWQ 量化模型；
> 2. `AWQConfig`、`AWQLinearMethod`、`LinearMethodBase` 三者分别负责什么；
> 3. 为什么 AWQ 权重会从一个 `weight` 变成 `qweight / qzeros / scales`；
> 4. 为什么模型层只需要调用统一的 `linear_method` 接口；
> 5. 量化接入点为什么应该放在线性层抽象，而不是散落到每个模型层里。

---

## 你现在在系列的哪里

- **上一章**：[第 5 章：Chunked Prefill](./chunked_prefill.md)
- **当前章节**：第 6 章，AWQ 量化模型推理
- **下一章**：[第 7 章：AWQ 算子实现](./awq_operator.md)

前几章主要讲请求、调度和 KV；这一章开始看另一条主线：**模型层里的线性层怎么吃权重**。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> AWQ 在 `nano-sglang` 里的接入核心，不是给每个模型层到处加 `if quantized`，而是把差异封装进统一的 `linear_method` 抽象里。

所以模型层更像是在做：

- “我需要一个线性层实现”

而不是：

- “我自己去判断今天是不是 AWQ、该怎么处理量化权重”

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `model_runner.py` 里模型加载如何识别量化配置；
2. 再看 `base_config.py` 和 `awq.py`，理解量化配置对象和 `linear_method`；
3. 再看 `linear.py`，理解普通线性层如何统一委托给 `linear_method`；
4. 最后再进入第 7 章看底层 AWQ kernel。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 4 个结论：

1. **AWQ 的识别入口在模型加载阶段。**
2. **量化差异被封装成一种 `LinearMethod`。**
3. **AWQ 权重通常不是一个普通 `weight`，而是 `qweight / qzeros / scales`。**
4. **模型层统一调用线性层接口，不需要自己到处关心量化细节。**

如果你对 bits、group、pack_factor 这些词还不稳，先补：

- [量化最小入门：bits、group、pack_factor](./foundations/quantization_basics.md)

---

## 4. 主体讲解

### 4.1 AWQ 是在哪里被识别出来的

入口在 `ModelRunner.load_model()`。  
这一层会先看 HuggingFace config 里有没有量化配置，再构造对应的量化配置对象。

对这一章来说，你先记住主线就够了：

```text
hf_config.quantization_config
  → AWQConfig
  → get_linear_method()
  → model_class(..., linear_method=...)
```

也就是说，量化差异在**模型构造之前**就已经决定了。

### 4.2 为什么 `LinearMethodBase` 很关键

这是这一章真正的骨架。你可以先把它理解成：

- 普通线性层的一套实现方式
- 量化线性层的另一套实现方式

都挂到同一个抽象接口下面。

这样后面模型里的：

- `ColumnParallelLinear`
- `RowParallelLinear`
- `QKVParallelLinear`

不需要自己区分“今天是不是量化模型”，它们只需要统一委托给：

- `linear_method`

### 4.3 AWQ 权重为什么会拆成三个张量

普通非量化线性层通常可以想成：

- 一个 `weight`

但 AWQ 量化后，系统通常需要同时保存：

- `qweight`：打包后的低位权重
- `qzeros`：zero point
- `scales`：缩放因子

这是因为真正参与计算时，系统需要先恢复出可参与 GEMM 的值，而不是直接把一个完整 FP16 权重矩阵常驻保存。

### 4.4 为什么这比“到处写 if quantized”更好

如果每个模型层都自己判断：

- 是普通权重还是 AWQ
- 权重张量长什么样
- 该走哪个 kernel

模型代码会很快失控。

而 `linear_method` 抽象的好处是：

- 模型层保留统一写法
- 量化差异集中收敛
- 未来扩展到别的量化方法时，接入点更清楚

所以这一章真正要学到的，不只是 AWQ 本身，而是：

> **量化这种能力最自然的接入点，通常是线性层抽象层。**

---

## 5. 本章实验

建议你做一个最小代码定位实验：

1. 在 `model_runner.py` 里找到量化配置读取入口；
2. 在 `awq.py` 里找到 `AWQConfig` 和 `AWQLinearMethod`；
3. 在 `linear.py` 里找到统一委托给 `linear_method` 的位置；
4. 自己说明一遍：为什么模型层不用到处判断“今天是不是 AWQ”；
5. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照第 6 章的验证动作做一次最小核对。

如果你能把这条接入链路复述出来，这一章实验就达标了。

---

## 6. 迁移到其他推理框架时，你应该看什么

以后看别的推理框架，也建议优先找：

- 量化配置是在模型加载阶段还是运行阶段识别；
- 量化差异是被封装到统一抽象里，还是散落在模型层各处；
- 线性层接口有没有为不同量化方式预留统一入口；
- 新增量化方法时，改动是集中还是分散。

这样你学到的就不只是 AWQ，而是“量化接入系统的方式”。

---

## 7. 延伸阅读 / 基础补给链接

- [量化最小入门：bits、group、pack_factor](./foundations/quantization_basics.md)

---

## 8. 本章对应的自建引擎里程碑

- [里程碑 3：识别长 prompt、量化、多模态的接入点](./build_your_engine/milestone_3_extension_points.md)

这一章对应的实践重点不是马上实现 AWQ，而是先能回答：如果以后要支持量化，你会把接入点设计在线性层抽象的哪一层。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. AWQ 在当前框架里是在哪一层被识别出来的？
2. 为什么量化差异应该收进 `linear_method` 这种统一抽象？
3. 为什么 AWQ 权重不会再只是一个普通 `weight`？
4. 为什么这种设计比“每个模型层到处写 `if quantized`”更稳？
5. 如果以后支持别的量化方法，最自然的扩展点在哪？

---

## 10. 本章小结

这一章真正要学到的不是某个 AWQ 细节常量，而是两件事：

1. **AWQ 在 `nano-sglang` 里是通过统一线性层抽象接入的。**
2. **量化这种系统能力，最自然的落点通常不是模型层各处，而是线性层接口层。**

把这两件事抓住，你以后看别的量化框架也更容易迁移。

---

## 参考资料

- `python/sglang/srt/managers/router/model_runner.py`
- `python/sglang/srt/layers/linear.py`
- `python/sglang/srt/layers/quantization/base_config.py`
- `python/sglang/srt/layers/quantization/awq.py`