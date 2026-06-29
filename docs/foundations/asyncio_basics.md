# asyncio 与 async generator 最小入门

> 这篇补给文档不是系统讲 `asyncio`，而是只讲 **读第 2 章时必须够用** 的那部分。

---

## 四个先记住的词

### 1. `async def`

表示这是一个协程函数。调用它时不会立即把内部逻辑跑完，而是返回一个可等待对象，交给事件循环调度。

### 2. `await`

`await` 的意思不是“这里一定切出去”，而是：

> 等待一个可等待对象；如果它真的挂起了，事件循环才有机会去跑别的协程。

所以：

- `await event.wait()` 往往会真的挂起
- `await recv_pyobj()` 往往会真的挂起
- `await some_async_wrapper()` 不一定真的让出执行权

### 3. async generator

如果一个 `async def` 里面出现了 `yield`，它就不是普通协程，而是 **异步生成器**。

这很适合表达：

- 等一段结果
- 吐一段结果
- 再等下一段
- 再吐下一段

这正是流式生成最自然的写法。

### 4. `asyncio.Event`

这是协程之间的“信号灯”。

典型配对是：

- 等待方：`await event.wait()`
- 唤醒方：`event.set()`

它不是线程锁，也不是线程事件。

---

## 放到第 2 章里怎么理解

如果你看到：

- `TokenizerManager.generate_request()`
- `handle_loop()`
- `rid_to_state[rid].event`

可以先这样理解：

1. `generate_request()` 负责“边等边产出”
2. `handle_loop()` 负责后台收结果
3. 收到结果后，通过 `event.set()` 把对应请求唤醒
4. 被唤醒的请求协程继续 `yield` 给 HTTP 层

---

## 为什么 async generator 特别适合流式返回

普通函数适合“一次算完，一次返回”。

但流式生成更像：

```text
等待一段结果
  → 吐给上层
  → 再等待
  → 再吐给上层
  → 直到 finished
```

这种模式下，async generator 比“手写回调”或“手动拼状态机”自然得多。

---

## 一个你很快会遇到的误区

### `await` 不等于一定切走

这是读推理框架时最重要的细节之一。

如果一个“异步函数”里面其实只是同步地做大量工作，那么外面虽然写的是 `await`，它也可能并没有真正给别的协程让出机会。

所以读源码时，不要只看语法，要看：

- 这个 `await` 的对象会不会真的阻塞等待 I/O；
- 还是它只是一个 async 壳子，里面仍然同步执行重逻辑。

---

## 继续回主线前，你只需要带走四句话

1. **`async def` 表示协程函数。**
2. **`await` 只有在对方真的挂起时，才会让出事件循环。**
3. **带 `yield` 的 `async def` 是 async generator，非常适合流式输出。**
4. **`asyncio.Event` 是协程间唤醒机制。**

读完这里后，建议回到：

- [第 2 章：流式响应架构](../tutorial_data_flow.md)