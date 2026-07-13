"""
Demo 03: 三进程环形流水线
=========================

知识点：
  - 三个独立进程通过 ZMQ 组成环形流水线
  - 每个进程只关心"从谁收"和"往谁发"
  - 消息在管道中逐步变换（分词→推理→解码）

对应源码：
  整体架构 — Tokenizer → Router → Detokenizer → Tokenizer (环形)

为什么是环形而不是线性：
  请求从 Tokenizer 发出，结果必须回到 Tokenizer 才能响应 HTTP 请求。
  环形使得每个节点的职责极其简单：收消息、处理、发给下一个。

本 Demo 真实运行三个进程，模拟一次请求的完整旅程。
"""

import asyncio
import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import List

import zmq
import zmq.asyncio


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 消息结构（对应 io_struct.py）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class TokenizedRequest:
    """Tokenizer → Router: 已分词的请求"""
    rid: str
    input_ids: List[int]
    max_new_tokens: int


@dataclass
class BatchTokenOutput:
    """Router → Detokenizer: 模型输出的 token IDs"""
    rids: List[str]
    output_tokens: List[List[int]]
    finished: List[bool]


@dataclass
class BatchStringOutput:
    """Detokenizer → Tokenizer: 解码后的文本"""
    rids: List[str]
    output_strs: List[str]
    finished: List[bool]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 进程 1: Tokenizer（起点和终点）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def tokenizer_process(tokenizer_port, router_port, pipe_writer):
    """
    对应 TokenizerManager:
    - 将文本分词，发送给 Router
    - 从 Detokenizer 接收解码结果
    """

    async def run():
        ctx = zmq.asyncio.Context()

        # 接收来自 Detokenizer 的结果
        recv_from_detoken = ctx.socket(zmq.PULL)
        recv_from_detoken.bind(f"tcp://127.0.0.1:{tokenizer_port}")

        # 发送给 Router
        send_to_router = ctx.socket(zmq.PUSH)
        send_to_router.connect(f"tcp://127.0.0.1:{router_port}")

        pipe_writer.send("init ok")
        await asyncio.sleep(0.3)

        # 模拟分词: "Hello world" → [101, 7592, 2088, 102]
        fake_vocab = {"Hello": 7592, "world": 2088, "How": 2129, "are": 2024, "you": 2017}
        requests = [
            ("req_1", "Hello world", 3),
            ("req_2", "How are you", 2),
        ]

        # 发送所有请求
        print("\n[Tokenizer] 发送请求:")
        for rid, text, max_tokens in requests:
            tokens = [101] + [fake_vocab.get(w, 0) for w in text.split()] + [102]
            msg = TokenizedRequest(rid=rid, input_ids=tokens, max_new_tokens=max_tokens)
            send_to_router.send_pyobj(msg)
            print(f"[Tokenizer]  → rid={rid}, text='{text}' → ids={tokens}")

        # 等待结果回来
        print("\n[Tokenizer] 等待结果:")
        results_received = 0
        while results_received < len(requests):
            result = await recv_from_detoken.recv_pyobj()
            for i, rid in enumerate(result.rids):
                if result.finished[i]:
                    results_received += 1
                print(f"[Tokenizer]  ← rid={rid}: '{result.output_strs[i]}' (finished={result.finished[i]})")

        print("\n[Tokenizer] 所有请求完成!")

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 进程 2: Router（调度 + 推理）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def router_process(router_port, detokenizer_port, pipe_writer):
    """
    对应 RouterManager:
    - 从 Tokenizer 接收请求
    - 执行"推理"（这里模拟生成随机 token）
    - 将结果发送给 Detokenizer
    """

    async def run():
        ctx = zmq.asyncio.Context()

        recv_from_tokenizer = ctx.socket(zmq.PULL)
        recv_from_tokenizer.bind(f"tcp://127.0.0.1:{router_port}")

        send_to_detokenizer = ctx.socket(zmq.PUSH)
        send_to_detokenizer.connect(f"tcp://127.0.0.1:{detokenizer_port}")

        pipe_writer.send("init ok")

        # 收集请求
        pending_reqs = {}
        generated_tokens = {}

        # 接收循环（简化版：先收完再处理）
        print("\n[Router] 等待请求...")
        await asyncio.sleep(0.5)

        # 非阻塞收取所有已到达的请求
        while True:
            try:
                req = await asyncio.wait_for(
                    recv_from_tokenizer.recv_pyobj(), timeout=0.3
                )
                pending_reqs[req.rid] = req
                generated_tokens[req.rid] = []
                print(f"[Router]  ← 收到 rid={req.rid}, 需生成 {req.max_new_tokens} tokens")
            except asyncio.TimeoutError:
                break

        # 推理循环：每步为所有请求生成一个 token
        print("\n[Router] 开始推理循环:")
        fake_output_tokens = [3456, 7890, 1234, 5678, 9012]
        step = 0

        while pending_reqs:
            step += 1
            rids = []
            outputs = []
            finished_flags = []

            for rid, req in list(pending_reqs.items()):
                # 模拟生成一个 token
                new_token = fake_output_tokens[step % len(fake_output_tokens)]
                generated_tokens[rid].append(new_token)

                rids.append(rid)
                outputs.append(list(generated_tokens[rid]))
                is_done = len(generated_tokens[rid]) >= req.max_new_tokens
                finished_flags.append(is_done)

                if is_done:
                    del pending_reqs[rid]

            # 打包发送一个 batch
            batch_out = BatchTokenOutput(
                rids=rids,
                output_tokens=outputs,
                finished=finished_flags,
            )
            send_to_detokenizer.send_pyobj(batch_out)
            print(f"  Step {step}: → 发送 batch (rids={rids}, finished={finished_flags})")

            await asyncio.sleep(0.1)  # 模拟推理耗时

        print("[Router] 所有请求处理完毕")

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 进程 3: Detokenizer（token → 文本）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def detokenizer_process(detokenizer_port, tokenizer_port, pipe_writer):
    """
    对应 DetokenizerManager:
    - 从 Router 接收 token IDs
    - 解码为文本字符串
    - 发送给 Tokenizer（回到主进程）
    """

    async def run():
        ctx = zmq.asyncio.Context()

        recv_from_router = ctx.socket(zmq.PULL)
        recv_from_router.bind(f"tcp://127.0.0.1:{detokenizer_port}")

        send_to_tokenizer = ctx.socket(zmq.PUSH)
        send_to_tokenizer.connect(f"tcp://127.0.0.1:{tokenizer_port}")

        pipe_writer.send("init ok")

        # 模拟词表（token ID → 文本）
        fake_decode = {3456: "great", 7890: " day", 1234: " today", 5678: " friend", 9012: "!"}

        print("\n[Detokenizer] 等待 Router 输出...")
        batches_processed = 0

        while batches_processed < 3:  # 处理 3 个 batch 后退出
            batch = await recv_from_router.recv_pyobj()
            batches_processed += 1

            # 解码 token IDs → 字符串
            output_strs = []
            for tokens in batch.output_tokens:
                text = "".join(fake_decode.get(t, f"[{t}]") for t in tokens)
                output_strs.append(text)

            # 发送解码结果回 Tokenizer
            str_out = BatchStringOutput(
                rids=batch.rids,
                output_strs=output_strs,
                finished=batch.finished,
            )
            send_to_tokenizer.send_pyobj(str_out)
            print(f"  解码 batch #{batches_processed}: {dict(zip(batch.rids, output_strs))}")

        print("[Detokenizer] 处理完毕")

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 主函数：启动三进程流水线
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    print("=" * 60)
    print("Demo 3: 三进程环形流水线")
    print("=" * 60)
    print()
    print("拓扑:  Tokenizer ──PUSH──▶ Router ──PUSH──▶ Detokenizer")
    print("           ▲                                      │")
    print("           └──────────────── PUSH ────────────────┘")
    print()

    # 分配端口（对应 server.py 中的 alloc_usable_network_port）
    tokenizer_port = 15701
    router_port = 15702
    detokenizer_port = 15703

    # 创建同步管道
    pipes = {}
    for name in ["tokenizer", "router", "detokenizer"]:
        r, w = mp.Pipe(duplex=False)
        pipes[name] = (r, w)

    # 启动顺序很重要：先启动 bind 端
    # Router bind router_port ← Tokenizer connect
    # Detokenizer bind detokenizer_port ← Router connect
    # Tokenizer bind tokenizer_port ← Detokenizer connect

    proc_router = mp.Process(
        target=router_process,
        args=(router_port, detokenizer_port, pipes["router"][1]),
    )
    proc_detoken = mp.Process(
        target=detokenizer_process,
        args=(detokenizer_port, tokenizer_port, pipes["detokenizer"][1]),
    )
    proc_tokenizer = mp.Process(
        target=tokenizer_process,
        args=(tokenizer_port, router_port, pipes["tokenizer"][1]),
    )

    # 先启动所有 bind 端的进程
    proc_router.start()
    proc_detoken.start()

    # 等待它们 bind 完成
    for name in ["router", "detokenizer"]:
        state = pipes[name][0].recv()
        print(f"[Main] {name}: {state}")

    # 再启动 connect 端
    proc_tokenizer.start()
    state = pipes["tokenizer"][0].recv()
    print(f"[Main] tokenizer: {state}")

    print("\n--- 流水线开始运行 ---")

    # 等待所有进程完成
    proc_tokenizer.join(timeout=10)
    proc_router.join(timeout=10)
    proc_detoken.join(timeout=10)

    # 清理
    for p in [proc_tokenizer, proc_router, proc_detoken]:
        if p.is_alive():
            p.kill()

    print("\n" + "=" * 60)
    print("[总结]")
    print("  • 三个进程各自独立，通过 ZMQ 端口连接")
    print("  • 数据流: 文本 → token IDs → 推理输出 → 解码文本")
    print("  • 每个进程只需知道: 从哪个端口收，往哪个端口发")
    print("  • 环形拓扑让结果自然流回请求发起者")
    print("=" * 60)


if __name__ == "__main__":
    main()
