"""
Demo 04: asyncio 双循环 — 接收与推理并发
=========================================

知识点：
  - 一个进程中运行两个并发协程（接收循环 + 推理循环）
  - 推理循环执行 await 时，接收循环趁机积累请求 → 实现动态 batching
  - asyncio.Event 用于请求追踪和结果通知

对应源码：
  router/manager.py:35-63  — loop_for_forward + loop_for_recv_requests
  tokenizer_manager.py:153-159 — Event 等待结果

核心洞察：
  LLM 推理的最大优化是 batching（把多个请求合成一批处理）。
  问题是：请求到达时机不确定，如何自然地积累一批？
  答案：推理步骤本身耗时（await model.step()），这段时间接收循环
  自动积累新请求。下一步推理就能处理更大的 batch。
"""

import asyncio
import time


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 1: 理解 asyncio 协程切换
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def demo_coroutine_switching():
    """
    两个协程"交替"执行：
    每当一个协程 await 时，另一个获得执行机会
    """
    print("\n--- Part 1: 协程切换基础 ---")
    print("两个协程在单线程中交替运行\n")

    async def task_a():
        for i in range(3):
            print(f"  [Task A] 执行第 {i} 步")
            await asyncio.sleep(0.1)  # 让出控制权！

    async def task_b():
        for i in range(3):
            print(f"  [Task B] 执行第 {i} 步")
            await asyncio.sleep(0.15)

    # 两个 task 并发运行
    await asyncio.gather(task_a(), task_b())
    print("\n  → 注意: A 和 B 的输出是交替的，因为 await 让出了控制权")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 2: 双循环实现动态 Batching
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def demo_dual_loop():
    """
    模拟 RouterManager 的核心模式：
    - loop_for_recv: 持续接收请求，放入缓冲区
    - loop_for_forward: 每步取走缓冲区所有请求，批量处理
    """
    print("\n--- Part 2: 双循环动态 Batching ---")
    print("原理: 推理耗时期间，接收循环积累新请求 → 下一步自动 batch\n")

    recv_buffer = []  # 请求缓冲区
    results = []
    all_done = asyncio.Event()

    async def simulate_requests():
        """模拟请求以不同间隔到达"""
        arrivals = [
            (0.00, "req_1"),
            (0.05, "req_2"),  # req_2 几乎同时到达
            (0.30, "req_3"),  # req_3 在第一次推理期间到达
            (0.35, "req_4"),  # req_4 也是
            (0.36, "req_5"),  # req_5 也是
            (0.80, "req_6"),  # req_6 在第二次推理期间到达
        ]

        start = time.time()
        for delay, rid in arrivals:
            elapsed = time.time() - start
            wait = max(0, delay - elapsed)
            await asyncio.sleep(wait)
            recv_buffer.append(rid)
            print(f"  t={time.time()-start:.2f}s [Recv] ← 到达: {rid} (缓冲区: {len(recv_buffer)}个)")

    async def forward_loop():
        """
        推理循环（对应 RouterManager.loop_for_forward）

        关键代码模式：
            next_step_input = list(self.recv_reqs)  # 取走所有
            self.recv_reqs = []                     # 清空缓冲区
            out = await self.model_client.step(next_step_input)  # 推理
        """
        start = time.time()
        step = 0

        while len(results) < 6:
            # 取走当前缓冲区的所有请求
            batch = list(recv_buffer)
            recv_buffer.clear()

            if not batch:
                await asyncio.sleep(0.05)
                continue

            step += 1
            print(f"\n  t={time.time()-start:.2f}s [Forward] Step {step}: "
                  f"处理 batch={batch} (batch_size={len(batch)})")

            # 模拟推理耗时（这段时间接收循环在积累新请求！）
            await asyncio.sleep(0.25)

            results.extend(batch)
            print(f"  t={time.time()-start:.2f}s [Forward] Step {step}: 完成")

            # 短暂等待，给新请求积累的机会
            await asyncio.sleep(0.01)

        all_done.set()

    # 启动两个并发循环
    await asyncio.gather(
        simulate_requests(),
        forward_loop(),
    )

    print(f"\n  → 6个请求只用了少量推理步骤，因为 batching 自然发生了")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 3: asyncio.Event 做请求追踪
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def demo_event_tracking():
    """
    模拟 TokenizerManager 的请求追踪机制：
    - 每个请求创建一个 Event
    - generate_request() await event.wait() 挂起
    - handle_loop() 收到结果后 event.set() 唤醒

    这是实现 "发出请求后异步等待结果" 的标准模式。
    """
    print("\n--- Part 3: asyncio.Event 请求追踪 ---")
    print("原理: 发请求 → 挂起等Event → 结果回来 → set Event → 唤醒\n")

    # 模拟 rid_to_state 字典
    class ReqState:
        def __init__(self):
            self.result = None
            self.finished = False
            self.event = asyncio.Event()

    rid_to_state = {}

    async def generate_request(rid, text):
        """
        模拟 TokenizerManager.generate_request()
        发出请求后挂起，等待结果
        """
        # 注册状态
        state = ReqState()
        rid_to_state[rid] = state

        print(f"  [generate] rid={rid}: 发送请求 '{text}', 开始等待...")

        # 挂起！直到 handle_loop 唤醒
        await state.event.wait()

        print(f"  [generate] rid={rid}: 被唤醒! 结果='{state.result}'")
        del rid_to_state[rid]
        return state.result

    async def handle_loop():
        """
        模拟 TokenizerManager.handle_loop()
        "收到结果后唤醒对应的请求"
        """
        await asyncio.sleep(0.5)  # 模拟推理耗时

        # 模拟收到一批结果
        batch_results = [
            ("rid_1", "Generated text for request 1"),
            ("rid_2", "Generated text for request 2"),
        ]

        for rid, result in batch_results:
            if rid in rid_to_state:
                state = rid_to_state[rid]
                state.result = result
                state.finished = True
                state.event.set()  # 唤醒等待的协程！
                print(f"  [handle_loop] rid={rid}: event.set() → 唤醒请求")

    # 同时运行：两个请求 + 结果处理循环
    results = await asyncio.gather(
        generate_request("rid_1", "Hello"),
        generate_request("rid_2", "World"),
        handle_loop(),
    )

    print(f"\n  → 两个请求各自独立等待，结果回来后精确唤醒")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 4: 流式输出（Streaming）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def demo_streaming():
    """
    流式输出的实现：
    每生成一个 token，Event 被 set 一次 → yield 一次部分结果
    然后 Event.clear()，继续等待下一个 token
    """
    print("\n--- Part 4: 流式输出 (Streaming) ---")
    print("原理: 每个token → set event → yield → clear event → 等下一个\n")

    class StreamState:
        def __init__(self):
            self.chunks = []
            self.finished = False
            self.event = asyncio.Event()

    state = StreamState()

    async def generate_stream():
        """对应 TokenizerManager.generate_request() 中 stream=True 的分支"""
        print("  [Client] 开始接收流式输出:")
        while True:
            await state.event.wait()  # 等待新 chunk
            print("[Generate] 等到新token")

            chunk = state.chunks[-1]
            print(f"  [Client] ← chunk: '{chunk}'")

            if state.finished:
                break
            state.event.clear()  # 重置，等待下一个 chunk

        print("  [Client] 流式输出结束")

    async def produce_tokens():
        """模拟推理引擎逐 token 产出"""
        tokens = ["Hello", " world", "!", " How", " are", " you", "?"]
        for i, token in enumerate(tokens):
            await asyncio.sleep(0.15)  # 模拟生成耗时
            state.chunks.append(token)
            state.finished = (i == len(tokens) - 1)
            print(f"[produce_token] 生成第{i}个token")
            state.event.set()  # 唤醒消费者
            await asyncio.sleep(0.01)  # 给消费者处理的时间

    await asyncio.gather(generate_stream(), produce_tokens())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def main():
    print("=" * 60)
    print("Demo 4: asyncio 双循环 — 接收与推理并发")
    print("=" * 60)

    await demo_coroutine_switching()
    await demo_dual_loop()
    await demo_event_tracking()
    await demo_streaming()

    print("\n" + "=" * 60)
    print("[总结]")
    print("  • 双循环: recv_loop 积累请求, forward_loop 批量处理")
    print("  • 自然 batching: 推理 await 期间，新请求自动积累")
    print("  • Event 追踪: 每请求一个 Event，结果回来精确唤醒")
    print("  • 流式: 反复 wait→yield→clear 实现逐 token 输出")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
