# 基础补给文档

> 这个目录不是主线章节，而是主线阅读过程中的“补给站”。
>
> 原则很简单：**主线章节只讲继续往下读必须知道的内容；如果某个基础点会打断主线，就放到这里展开。**

---

## 这个目录该怎么用

不要按顺序通读这里的所有文档。

更推荐的方式是：

- 先读主线章节；
- 碰到当前章节明确回链的基础主题，再点进来看；
- 看完立刻回到主线，不要在附录里滞留太久。

如果你当前在读：

- **第 1 章**：优先看并发单位和进程/线程/协程区别
- **第 2 章**：优先看 `asyncio`、async generator、ZMQ `send_pyobj/recv_pyobj`
- **第 4 章**：优先看 Tensor、索引表和 shape 基础
- **第 7 章**：优先看 Triton、tile、位运算和 shape 推导

---

## 当前基础主题

- [并发单位速读：进程、线程、协程](./concurrency_basics.md)
- [asyncio 与 async generator 最小入门](./asyncio_basics.md)
- [ZMQ `send_pyobj/recv_pyobj` 在本项目里意味着什么](./zmq_pyobj_basics.md)
- [Tensor、索引表与 shape 的最小基础](./tensor_shape_basics.md)
- [量化最小入门：bits、group、pack_factor](./quantization_basics.md)
- [Triton 最小入门：tile、program id、位运算](./triton_basics.md)
- [多模态最小补课：processor、pixel_values 与占位展开](./multimodal_processor_basics.md)

如果你继续往下学，还可以按需补这些主题：

- 更细的量化权重形状训练
- 更多 Triton / CUDA 阅读提示
- 多模态 processor 深入说明

---

## 想亲手跑一遍进程通信机制？

如果你觉得只读文字不够直观，可以去 [`ipc_tutorial`](../ipc_tutorial/README.md)：它把 `Pipe`、ZMQ PUSH/PULL、asyncio 双循环、rpyc RPC 拆成 6 个可以真实运行的最小 demo，正好对应第 1、2 章和这里的并发、ZMQ 基础文档。

---

## 一个使用提醒

这些文档的目标不是把你训练成某个领域的“专家”，而是给你**足够继续往下读源码**的信息量。

如果你发现自己开始在基础补给文档里越看越远，先回到主线章节，确认当前真正卡住你的点是什么。