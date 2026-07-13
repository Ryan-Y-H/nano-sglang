"""
Demo 05: rpyc — Router 与 Model Worker 的 RPC 通信
===================================================

知识点：
  - rpyc 让你像调用本地函数一样调用远程进程的方法
  - exposed_ 前缀标记可被远程调用的方法
  - obtain() 将远程代理对象转为本地对象
  - tp_size==1 时直接本地调用，避免网络开销 ? 不能本地调用多卡进程吗？
  - tp_size>1 时 rpyc.async_ 并行调用所有 GPU worker

对应源码：
  router/model_rpc.py:33-40   — ModelRpcServer (rpyc.Service)
  router/model_rpc.py:450-491 — ModelRpcClient (本地/远程切换)
  router/model_rpc.py:494-520 — start_model_process

为什么用 rpyc 而不是 ZMQ：
  - ZMQ 是消息传递（fire-and-forget），适合流水线（即发即弃）
  - rpyc 是 RPC（请求-响应），适合"调用一个函数等返回值"
  - GPU 推理需要"发指令 → 等结果"语义，RPC 更自然
  - rpyc 支持远程对象引用，方便传递复杂参数核心
"""

import asyncio
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 1: rpyc 基础 — 远程过程调用
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SimpleModelService(rpyc.Service):
    """
    模拟 ModelRpcServer — 运行在 GPU 进程中的服务。
    所有 exposed_ 前缀的方法都可以被远程调用。
    """

    def exposed_init_model(self, rank, model_name):
        """初始化模型（远程可调用）"""
        self.rank = rank
        self.model_name = model_name
        print(f"  [Worker rank={rank}] 模型 '{model_name}' 已加载")
        return {"status": "ok", "rank": rank}

    def exposed_step(self, input_ids_batch):
        """
        执行一步推理（远程可调用）
        对应真实的 ModelRpcServer.exposed_step()
        """
        input_ids_batch = obtain(input_ids_batch)  # 远程列表 → 本地列表
        results = []
        for ids in input_ids_batch:
            # 模拟: 输入 [1,2,3] → 输出 [4,5,6] (假装是生成的 token)
            output = [x + 3 for x in ids]
            results.append(output)
        print(f"  [Worker rank={self.rank}] 推理 batch_size={len(input_ids_batch)} → 输出 {results}")
        return results

    def exposed_get_memory_usage(self):
        """查询显存使用（远程可调用）"""
        return {"rank": self.rank, "used_gb": 12.5, "total_gb": 24.0}


def start_rpc_server(port):
    """在独立进程中启动 RPC 服务"""
    # 拉起一个进程，可以自动为不同的请求创建线程
    t = ThreadedServer(
        SimpleModelService(),
        port=port,
        protocol_config={"allow_pickle": True, "sync_request_timeout": 60},
    )
    t.start()


def demo_basic_rpyc():
    print("\n--- Part 1: rpyc 基础远程调用 ---")
    print("原理: 服务端 exposed_xxx() ↔ 客户端 conn.root.xxx()\n")

    port = 15801

    # 启动服务端进程
    proc = multiprocessing.Process(target=start_rpc_server, args=(port,))
    proc.start()
    time.sleep(1)

    try:
        # 客户端连接
        conn = rpyc.connect(
            "localhost", port,
            config={"allow_pickle": True, "sync_request_timeout": 60},
        )
        server = conn.root  # 获取远程服务对象

        # 远程调用（看起来像本地调用！）
        print("  [Client] 调用 init_model...")
        result = server.init_model(0, "llama-7b")
        print(f"  [Client] 返回: {obtain(result)}")

        print("\n  [Client] 调用 step...")
        output = server.step([[1, 2, 3], [10, 20, 30]])
        # 注意: output 是 rpyc 的 netref（远程代理），需要 obtain() 转本地
        local_output = obtain(output)
        print(f"  [Client] 返回 (netref): {output}") # 打印的时候会去取值
        print(f"  [Client] 返回 (obtain): {local_output}")
       
        print(f"  [Client] 返回 (type(netref)): {type(output)}")
        print(f"  [Client] 返回 (type(obtain)): {type(local_output)}")
        print("\n  [Client] 调用 get_memory_usage...")
        mem = obtain(server.get_memory_usage())
        print(f"  [Client] 显存: {mem}")

        conn.close()
    finally:
        proc.kill()
        proc.join()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 2: tp_size==1 的优化 — 跳过网络
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def demo_local_shortcut():
    """
    当只有 1 个 GPU 时，不启动子进程，直接在本地调用。
    这是 nano-sglang 的重要优化，避免不必要的序列化开销。
    """
    print("\n--- Part 2: tp_size==1 本地快捷路径 ---")
    print("原理: 单GPU时直接调用，不走网络序列化\n")

    class ModelRpcClient:
        """
        对应 router/model_rpc.py:450-491 的 ModelRpcClient
        """

        def __init__(self, tp_size, ports=None):
            if tp_size == 1:
                # 直接实例化，不启动子进程！
                # 直接在当前进程中实例化
                print("  [Client] tp_size=1, 使用本地直接调用")
                self.server = SimpleModelService()
                self.server.exposed_init_model(0, "llama-7b")

                # 包装成 async 函数（保持接口一致）
                async def local_step(batch):
                    return self.server.exposed_step(batch)
                self.step = local_step
            else:
                print(f"  [Client] tp_size={tp_size}, 使用 rpyc 远程调用")
                # ... 启动子进程并连接（见 Part 3）

    # 本地调用：零网络开销
    client = ModelRpcClient(tp_size=1)

    async def run():
        result = await client.step([[1, 2, 3]])
        print(f"  [Client] 推理结果: {result}")

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Part 3: tp_size>1 — 并行调用多个 GPU Worker
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MultiGPUService(rpyc.Service):
    """每个 GPU 进程运行一个这样的服务"""

    def exposed_init_model(self, rank, tp_size):
        # 根据rank和tp_size加载对应的模型权重
        self.rank = rank
        self.tp_size = tp_size
        print(f"  [GPU {rank}/{tp_size}] 模型分片已加载")
        return "ok"

    def exposed_step(self, batch):
        """每个 GPU 处理同一个 batch 的不同部分"""
        batch = obtain(batch)
        time.sleep(0.1)  # 模拟推理耗时
        # 实际中每个GPU处理模型的不同层/不同头
        result = [f"rank{self.rank}_output_{i}" for i in range(len(batch))]
        print(f"  [GPU {self.rank}] step 完成, batch_size={len(batch)}")
        return result


def start_gpu_server(port):
    # 如果不用ThreadedServer，创建出来的只是一个本地内存对象，ThreadedServer是为了给对象装上监听(port)，并支持网络传输
    t = ThreadedServer(
        MultiGPUService(),
        port=port,
        protocol_config={"allow_pickle": True, "sync_request_timeout": 60},
    )
    t.start()


def demo_tensor_parallel():
    """
    tp_size>1: 并行调用所有 GPU worker，等待全部完成。
    对应 model_rpc.py:480-491 的 async_wrap 模式。
    """
    print("\n--- Part 3: tp_size>1 张量并行调用 ---")
    print("原理: 并行调用所有GPU，gather等全部完成，取第一个的结果")
    print("     （张量并行中所有GPU计算结果相同，只需取一个）\n")

    tp_size = 3
    ports = [15811, 15812, 15813]

    # 启动多个 GPU 进程
    procs = []
    for port in ports:
        p = multiprocessing.Process(target=start_gpu_server, args=(port,))
        p.start()
        procs.append(p)

    time.sleep(1.5)

    try:
        # 连接所有 GPU
        conns = []
        servers = []
        for port in ports:
            conn = rpyc.connect(
                "localhost", port,
                config={"allow_pickle": True, "sync_request_timeout": 60},
            )
            conns.append(conn)
            servers.append(conn.root)

        # 初始化所有 GPU
        for i, server in enumerate(servers):
            server.init_model(i, tp_size)

        # 并行调用的核心模式
        async def parallel_step(batch):
            """
            对应 model_rpc.py:481-488:
                fs = [rpyc.async_(getattr(m, func_name)) for m in self.model_servers]
                tasks = [f(*args, **kwargs) for f in fs]
                await asyncio.gather(*[asyncio.to_thread(t.wait) for t in tasks])
                return obtain(tasks[0].value)
            """
            # rpyc.async_ 将同步调用变为异步（返回 AsyncResult）
            async_calls = [rpyc.async_(s.step) for s in servers]

            # 同时发送给所有 GPU
            print(f"  [Client] 并行发送 batch 给 {tp_size} 个 GPU...")
            start = time.time()
            tasks = [f(batch) for f in async_calls]

            # 等待所有 GPU 完成
            await asyncio.gather(*[asyncio.to_thread(t.wait) for t in tasks])
            elapsed = time.time() - start

            # 取第一个 GPU 的结果（张量并行中结果相同）
            result = obtain(tasks[0].value)
            print(f"  [Client] 全部完成，耗时 {elapsed:.3f}s")
            print(f"  [Client] 结果 (from GPU 0): {result}")
            return result

        batch = [["token_a", "token_b"], ["token_c", "token_d"]]
        asyncio.run(parallel_step(batch))

        for conn in conns:
            conn.close()
    finally:
        for p in procs:
            p.kill()
            p.join()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    print("=" * 60)
    print("Demo 5: rpyc — Router 与 Model Worker 的 RPC 通信")
    print("=" * 60)

    demo_basic_rpyc()
    demo_local_shortcut()
    demo_tensor_parallel()

    print("\n" + "=" * 60)
    print("[总结]")
    print("  • rpyc: 远程调用看起来像本地调用 (conn.root.xxx())")
    print("  • exposed_ 前缀: 声明哪些方法可被远程访问")
    print("  • obtain(): netref 代理 → 本地 Python 对象")
    print("  • tp=1: 跳过网络，直接本地调用 (零开销优化)")
    print("  • tp>1: rpyc.async_ + gather 并行调用所有 GPU")
    print("  • ZMQ vs rpyc: 流水线用ZMQ, 请求-响应用rpyc")
    print("=" * 60)


if __name__ == "__main__":
    main()
