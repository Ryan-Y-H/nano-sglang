# 第 8 章：多模态模型加载和适配

> **系列位置**：第 8 章  
> **适合谁读**：已经读完 [第 6 章：AWQ 量化模型推理](./awq_quantization.md) 和 [第 7 章：AWQ 算子实现](./awq_operator.md)，知道文本模型如何加载和 forward，现在想继续看懂 LLaVA 这类图文模型如何接入 `nano-sglang` 的读者。  
> **建议前置**：理解 `TokenizerManager → Router → ModelRunner` 的请求链路，以及 `ForwardMode.EXTEND / DECODE` 的差异。  
> **源码锚点**：`srt/managers/tokenizer_manager.py`、`srt/managers/io_struct.py`、`srt/managers/router/model_rpc.py`、`srt/managers/router/model_runner.py`、`srt/models/llava.py`

> **本章目标**：你读完后应该能讲清楚：
>
> 1. 多模态请求为什么需要 `processor`，而不只是 `tokenizer`；
> 2. 图像如何在 HTTP 层变成 `pixel_values` 和 `image_hash`；
> 3. Router 为什么要把一个 `<image>` 占位扩成一串位置；
> 4. 为什么视觉信息主要在 EXTEND 阶段融合，而 DECODE 可以退化成普通文本生成；
> 5. 多模态输入最终是在哪一层和语言模型主线汇合的。

---

## 你现在在系列的哪里

- **上一章**：[第 7 章：AWQ 算子实现](./awq_operator.md)
- **当前章节**：第 8 章，多模态模型加载和适配
- **下一步**：回到 [系列入口](./README.md) 或进入 [调试与验证手册](./debug_playbook.md)

这一章开始回答：如果输入不只是文本，而是“文本 + 图像”，这条主线该怎样被扩展。

---

## 1. 先给出一句总答案

如果你今天只记住一句话，那就是：

> `nano-sglang` 里的多模态适配，本质上是在 **EXTEND 阶段把图像特征替换进输入嵌入**，后续 DECODE 仍然尽量复用文本生成主线。

所以它不是让图片“变成普通 token id”，也不是让 decode 每轮都重新看图片。

---

## 2. 建议阅读顺序

这一章建议按下面顺序看：

1. 先看 `tokenizer_manager.py` 里多模态请求是如何预处理的；
2. 再看 `io_struct.py` / `model_rpc.py`，理解跨进程消息多了哪些图像字段；
3. 再看 `llava.py`，理解 `<image>` 占位扩展和输入嵌入替换；
4. 最后再把 EXTEND / DECODE 的差异串起来。

---

## 3. 继续往下读只需要知道什么

继续往下读前，你只需要带着下面 4 个结论：

1. **多模态请求通常要用 `processor`，因为它既要处理文本，也要处理图片。**
2. **图片会先变成 `pixel_values`，而不是直接送进语言模型。**
3. **`<image>` 往往只是逻辑占位，真正进入模型前会扩成一段位置。**
4. **图像主要在 EXTEND 阶段融合；后续 DECODE 更接近普通文本路径。**

如果你对这些词还不稳，先补：

- [多模态最小补课：processor、pixel_values 与占位展开](./foundations/multimodal_processor_basics.md)

---

## 4. 主体讲解

### 4.1 为什么多模态要加载 `processor`

纯文本模型只需要：

- `tokenizer`

但多模态模型通常同时需要：

- `tokenizer`
- `image_processor`

所以系统要加载 `processor`，用来同时处理：

- 文本 → `input_ids`
- 图片 → `pixel_values`

这也是为什么多模态请求不是“多传一个字段”这么简单，而是从预处理层就开始分叉。

### 4.2 图片是怎么进入请求链路的

在主进程里，图片会先被预处理成：

- `pixel_values`
- `image_hash`

你可以先这样理解：

- `pixel_values`：送给视觉塔的图像张量
- `image_hash`：帮助系统构造稳定占位的一种标识

这样跨进程消息里就不再只是文本相关字段，而会多出图像相关输入。

### 4.3 为什么要把 `<image>` 占位扩成一串位置

文本里经常只有一个 `<image>` 特殊 token。  
但视觉塔输出的并不是一个向量，而是一串 patch 特征。

所以系统需要先把：

```text
<image>
```

扩成：

```text
一段与视觉特征长度相匹配的位置
```

这样后面才能把图像特征逐段替换进输入嵌入里。

### 4.4 图像真正在哪一层和语言模型汇合

多模态适配的关键不是在 token id 层，而是在：

- **输入嵌入层**

也就是说：

- 文本照常变成 token embeddings
- 图像先经过视觉塔和投影层变成 image features
- 再把 image features 替换到对应占位位置的 `input_embeds`
- 最后送进语言模型主线

这是这一章最关键的汇合点。

### 4.5 为什么 DECODE 可以退化成普通文本生成

因为图像信息在 EXTEND 阶段已经完成编码并写入了历史上下文。  
后续 decode 每轮推进时，系统更多是在读取已经融合过视觉信息的历史状态，而不是每轮重新处理图片。

所以从系统视角看，多模态真正让流程变复杂的地方主要在：

- 预处理
- 请求构造
- EXTEND 阶段的输入嵌入替换

而不是后续 decode 主循环。

---

## 5. 本章实验

建议你做一个最小链路实验：

1. 在 `tokenizer_manager.py` 里找到 `processor` / 图像预处理入口；
2. 在请求结构里确认 `pixel_values` 和 `image_hash` 的流动；
3. 在 `llava.py` 里找到 `<image>` 占位扩展与 embedding 替换的关键位置；
4. 再去 [`debug_playbook.md`](./debug_playbook.md) 对照做一次多模态请求观察。

如果你能说清“图片在哪里预处理、在哪里汇合、为什么 decode 又变简单了”，这一章实验就达标了。

---

## 6. 迁移到其他推理框架时，你应该看什么

以后看别的多模态 Serving 项目，也建议优先找：

- 文本和图像在预处理层怎么分叉；
- 图像张量在哪里进入跨进程消息；
- 占位符在什么时候被扩展；
- 图像特征在什么层和语言模型主线汇合；
- 多模态复杂性主要集中在 prefill / extend，还是 decode 也很复杂。

这样你就能把“多模态接入”看成系统层的链路问题，而不只是模型结构问题。

---

## 7. 延伸阅读 / 基础补给链接

- [多模态最小补课：processor、pixel_values 与占位展开](./foundations/multimodal_processor_basics.md)

---

## 8. 本章对应的自建引擎里程碑

- [里程碑 3：识别长 prompt、量化、多模态的接入点](./build_your_engine/milestone_3_extension_points.md)

这一章对应的实践重点不是立刻把多模态全做出来，而是先能回答：如果未来你的最小引擎要支持图文输入，图片会在哪一层进入主线、在哪一层和文本汇合。

---

## 9. 老师提问

试着不用翻文档，自己回答：

1. 为什么多模态请求需要 `processor`，而不只是 `tokenizer`？
2. `pixel_values` 和 `image_hash` 各自承担什么角色？
3. 为什么 `<image>` 不能只保留一个位置？
4. 图像特征最终是在什么层和语言模型主线汇合的？
5. 为什么多模态让 EXTEND 更复杂，但 DECODE 可以相对退化成普通文本生成？

---

## 10. 本章小结

这一章最核心的结论有两句：

1. **多模态适配的关键汇合点在输入嵌入层，而不是 token id 本身。**
2. **图像主要在 EXTEND 阶段融入主线，后续 DECODE 更多是在复用已经融合好的上下文。**

只要这两件事抓住了，你以后看别的图文模型 Serving 也会更容易形成迁移理解。

---

## 参考资料

- `python/sglang/srt/managers/tokenizer_manager.py`
- `python/sglang/srt/managers/io_struct.py`
- `python/sglang/srt/managers/router/model_rpc.py`
- `python/sglang/srt/managers/router/model_runner.py`
- `python/sglang/srt/models/llava.py`