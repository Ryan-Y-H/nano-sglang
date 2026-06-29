# ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么

> 这篇补给文档只回答一个问题：当你在 `nano-sglang` 里看到 `send_pyobj()` / `recv_pyobj()`，脑子里应该想到什么。

---

## 不要把它理解成“传 Python 对象引用”

`send_pyobj(obj)` 并不是把同一个 Python 对象直接递给另一个进程。

更接近的过程是：

1. 把对象序列化
2. 通过 ZMQ 发送到对端
3. 对端再把字节流反序列化回来

也就是说，它更像：

> **序列化 + 传输 + 还原**

而不是“共享对象”。

---

## 放到 `nano-sglang` 里通常在传什么

- `TokenizerManager` → `RouterManager`
  - `TokenizedGenerateReqInput`
- `RouterManager` → `DetokenizerManager`
  - `BatchTokenIDOut`
- `DetokenizerManager` → `TokenizerManager`
  - `BatchStrOut`

你可以把这些对象理解成：

- 不是随手扔过去的 Python 变量；
- 而是跨进程边界的“消息格式”。

---

## 为什么这点很重要

因为一旦你知道它不是“共享引用”，你就会自然意识到：

- 这里有序列化成本；
- 这里有内存拷贝成本；
- 这里更适合传结构化消息，而不是很多碎小对象；
- 发送方和接收方不共享对象生命周期。

---

## 再记一条项目里的常见约定

在这一套文档里，经常会提到一句话：

> **接收方 bind，发送方 connect。**

这不是 ZMQ 全世界唯一规则，但它是这个项目里非常好用的阅读习惯。记住它后，你看链路会轻松很多。

---

## 继续回主线前，你只需要带走三句话

1. **`send_pyobj/recv_pyobj` 不是共享对象引用，而是跨进程消息传递。**
2. **消息通常对应 `io_struct.py` 一类结构化对象。**
3. **读链路时优先先找“谁 bind，谁 connect，谁发，谁收”。**

读完这里后，建议回到：

- [第 1 章：从进程和端口开始看架构](../architecture.md)
- [第 2 章：流式响应架构](../tutorial_data_flow.md)