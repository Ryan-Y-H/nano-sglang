"""
Demo 02: ZMQ PUSH/PULL — 异步消息传递基础
==========================================

知识点：
  - ZMQ 的 PUSH/PULL 模式（单向、可缓冲、多对一）
  - bind vs connect 的语义
  - send_pyobj / recv_pyobj 自动序列化 Python 对象
  - 异步 zmq.asyncio 与 asyncio 事件循环集成

对应源码：
  tokenizer_manager.py:71-76 — TokenizerManager 的 ZMQ socket 初始化
  router/manager.py:19-26    — RouterManager 的 ZMQ socket 初始化
  detokenizer_manager.py:22-26 — DetokenizerManager 的 ZMQ socket 初始化

为什么用 ZMQ 而不是 mp.Queue：
  1. ZMQ 原生支持 asyncio (zmq.asyncio)，mp.Queue 不支持
  2. ZMQ 吞吐量更高（零拷贝、批量发送）
  3. ZMQ 支持 TCP，未来可扩展到多机
  4. PUSH/PULL 模式自带负载均衡
"""

import asyncio
import multiprocessing as mp
import time

import zmq
import zmq.asyncio


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 1: 同步版 — 理解最基本的 PUSH/PULL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def sync_sender(port, messages):
    """PUSH 端（发送者）"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    # connect: "我去连接那个正在 bind 的端口"
    sock.connect(f"tcp://127.0.0.1:{port}")

    time.sleep(0.1)  # 等待连接建立
   
    for msg in messages:
        sock.send_pyobj(msg)  # pickle 序列化 + 发送
        print(f"  [Sender] → 发送: {msg}")
        time.sleep(0.1)

    sock.close()
    ctx.term()


def sync_receiver(port, count):
    """PULL 端（接收者）"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    # bind: "我在这个端口等待别人来连接"
    sock.bind(f"tcp://127.0.0.1:{port}")

    for _ in range(count):
        msg = sock.recv_pyobj()  # 阻塞等待 + pickle 反序列化
        print(f"  [Receiver] ← 收到: {msg}")

    sock.close()
    ctx.term()


def demo_sync():
    print("\n--- Part 1: 同步 PUSH/PULL ---")
    print("规则: PULL 端 bind(), PUSH 端 connect()")
    print("      数据单向流动: PUSH → PULL\n")

    port = 15601
    messages = [
        {"type": "request", "id": 1, "text": "Hello"},
        {"type": "request", "id": 2, "text": "World"},
        {"type": "request", "id": 3, "text": "!"},
    ]

    # 先启动接收者（bind），再启动发送者（connect）
    recv_proc = mp.Process(target=sync_receiver, args=(port, len(messages)))
    recv_proc.start()
    time.sleep(0.2)

    send_proc = mp.Process(target=sync_sender, args=(port, messages))
    send_proc.start()
    
    # 避免出现孤儿进程
    send_proc.join()
    recv_proc.join()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 2: 异步版 — nano-sglang 实际使用的方式
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def async_sender(port):
    """异步发送端（模拟 TokenizerManager 发送请求到 Router）"""

    async def run():
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.connect(f"tcp://127.0.0.1:{port}")

        await asyncio.sleep(0.2)

        for i in range(5):
            msg = {"rid": f"req_{i}", "input_ids": [1, 100 + i, 2]}
            sock.send_pyobj(msg)
            print(f"  [AsyncSender] → rid=req_{i}")
            await asyncio.sleep(0.05)  # 不阻塞事件循环

        # 发送结束信号，根据接收到的内容决定是否跳出循环
        sock.send_pyobj({"type": "EOF"})
        await asyncio.sleep(0.1)
        sock.close()

    asyncio.run(run())


def async_receiver(port):
    """
    异步接收端（模拟 RouterManager 接收请求）

    关键：recv_pyobj() 是 await 的，不会阻塞事件循环。
    这意味着同一个进程可以同时做其他事（如推理循环）。
    """

    async def run():
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.PULL)
        sock.bind(f"tcp://127.0.0.1:{port}")

        while True:
            msg = await sock.recv_pyobj()  # 非阻塞等待！
            if msg.get("type") == "EOF":
                break
            print(f"  [AsyncReceiver] ← rid={msg['rid']}, ids={msg['input_ids']}")

        sock.close()

    asyncio.run(run())


def demo_async():
    print("\n--- Part 2: 异步 PUSH/PULL (nano-sglang 实际方式) ---")
    print("关键: zmq.asyncio.Context + await recv_pyobj()")
    print("      不阻塞事件循环，可与其他协程并发\n")

    port = 15602

    recv_proc = mp.Process(target=async_receiver, args=(port,))
    recv_proc.start()
    time.sleep(0.3)

    send_proc = mp.Process(target=async_sender, args=(port,))
    send_proc.start()

    send_proc.join()
    recv_proc.join()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 3: 多发送者 → 单接收者 (Fan-in)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fan_in_sender(port, sender_id, count):
    """多个发送者连接同一个 PULL 端口"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.connect(f"tcp://127.0.0.1:{port}")
    time.sleep(0.2)

    for i in range(count):
        sock.send_pyobj({"from": sender_id, "seq": i})
        time.sleep(0.05)

    sock.close()
    ctx.term()


def fan_in_receiver(port, total_count):
    """单个接收者从多个发送者收消息"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.bind(f"tcp://127.0.0.1:{port}")

    received = {}
    for _ in range(total_count):
        msg = sock.recv_pyobj()
        sender = msg["from"]
        received.setdefault(sender, []).append(msg["seq"])

    for sender, seqs in sorted(received.items()):
        print(f"  从 {sender} 收到: {seqs}")

    sock.close()
    ctx.term()


def demo_fan_in():
    print("\n--- Part 3: 多发送者 Fan-in ---")
    print("场景: 多个 GPU worker 向同一个 Detokenizer 发送结果")
    print("      PULL 端自动轮询接收所有连接的 PUSH 端\n")

    port = 15603
    num_senders = 3
    msgs_per_sender = 4

    recv_proc = mp.Process(
        target=fan_in_receiver,
        args=(port, num_senders * msgs_per_sender),
    )
    recv_proc.start()
    time.sleep(0.2)

    senders = []
    for i in range(num_senders):
        p = mp.Process(
            target=fan_in_sender,
            args=(port, f"worker_{i}", msgs_per_sender),
        )
        p.start()
        senders.append(p)

    for p in senders:
        p.join()
    recv_proc.join()


def main():
    print("=" * 60)
    print("Demo 2: ZMQ PUSH/PULL 消息传递")
    print("=" * 60)

    demo_sync()
    demo_async()
    demo_fan_in()

    print("\n" + "=" * 60)
    print("[总结]")
    print("  • PUSH/PULL = 单向管道，自带缓冲")
    print("  • bind() = 服务端(稳定的一方), connect() = 客户端(主动连接)")
    print("  • send_pyobj/recv_pyobj = 自动 pickle 序列化")
    print("  • zmq.asyncio 让 recv 变成 await，不阻塞事件循环")
    print("  • 多个 PUSH 连同一个 PULL = 自动 fan-in")
    print("=" * 60)


if __name__ == "__main__":
    main()
