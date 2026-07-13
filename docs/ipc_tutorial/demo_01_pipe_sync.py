"""
Demo 01: mp.Pipe — 进程启动同步
================================

知识点：
  - multiprocessing.Pipe 创建单向管道
  - 子进程初始化完成后通知主进程
  - 主进程阻塞等待，确认子进程就绪后再继续

对应源码：
  server.py:97-128 — 主进程等待 Router 和 Detokenizer 就绪

为什么需要：
  子进程可能要加载几十GB的模型到GPU，耗时数十秒。
  如果主进程不等待直接开始接受HTTP请求，请求会发给还没准备好的子进程。
  Pipe 是最轻量的"我好了"信号机制。
"""

import multiprocessing as mp
import time
import sys


def model_worker(pipe_writer, should_fail=False):
    """
    模拟一个模型加载进程。
    在 nano-sglang 中对应 start_router_process / start_detokenizer_process
    """
    try:
        print(f"  [Worker PID={mp.current_process().pid}] 开始初始化...")

        # 模拟耗时操作：加载模型权重
        time.sleep(1)

        if should_fail:
            raise RuntimeError("GPU 显存不足!")

        print(f"  [Worker PID={mp.current_process().pid}] 初始化完成")
        # 关键：发送成功信号
        pipe_writer.send("init ok")

    except Exception as e:
        # 关键：失败时发送错误信息，而不是让主进程永远阻塞
        pipe_writer.send(f"init failed: {e}")
        raise


def main():
    print("=" * 60)
    print("Demo 1: mp.Pipe 进程启动同步")
    print("=" * 60)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 1：正常启动
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景1: 正常启动 ---")

    # duplex=False: 单向管道 (reader只读, writer只写)
    # 比双向管道更安全，语义更清晰
    pipe_reader, pipe_writer = mp.Pipe(duplex=False)

    proc = mp.Process(target=model_worker, args=(pipe_writer, False))
    proc.start()

    print(f"[Main] 等待子进程初始化...")
    # recv() 会阻塞，直到子进程 send() 了数据
    result = pipe_reader.recv()
    print(f"[Main] 收到信号: '{result}'")

    if result == "init ok":
        print("[Main] ✓ 子进程就绪，可以开始服务了")
    else:
        print(f"[Main] ✗ 子进程失败: {result}")
        proc.kill()

    proc.join()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 2：启动失败
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景2: 启动失败 ---")

    pipe_reader, pipe_writer = mp.Pipe(duplex=False)
    proc = mp.Process(target=model_worker, args=(pipe_writer, True))
    proc.start()

    print(f"[Main] 等待子进程初始化...")
    result = pipe_reader.recv()
    print(f"[Main] 收到信号: '{result}'")

    if result != "init ok":
        print(f"[Main] ✗ 检测到失败，终止子进程")
        proc.kill()
    proc.join()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 3：多个子进程并行启动（nano-sglang的实际做法）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景3: 并行启动多个进程 ---")

    workers = []
    for name in ["Router", "Detokenizer"]:
        reader, writer = mp.Pipe(duplex=False)
        proc = mp.Process(target=model_worker, args=(writer, False))
        proc.start()
        workers.append((name, proc, reader))

    # 依次等待所有子进程（顺序无关，谁先好谁先返回）
    all_ok = True
    for name, proc, reader in workers:
        state = reader.recv()
        print(f"[Main] {name}: {state}")
        if state != "init ok":
            all_ok = False

    if all_ok:
        print("[Main] ✓ 所有进程就绪!")
    else:
        print("[Main] ✗ 有进程失败，清理退出")
        for _, proc, _ in workers:
            proc.kill()
        sys.exit(1)

    for _, proc, _ in workers:
        proc.join()

    print("\n[总结] Pipe 用完即弃 — 只负责传递'我好了'信号")
    print("       后续高频通信全部走 ZMQ (见 demo_02)")


if __name__ == "__main__":
    main()
