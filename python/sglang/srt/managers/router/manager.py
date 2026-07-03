"""
===============================================================================
【教学要点】RouterManager — 运行在 Router 子进程里的"调度器"

这个子进程里同时跑着两条协程 (在 **同一个** asyncio 事件循环里):

    loop_for_recv_requests()     loop_for_forward()
    ─────────────────────        ──────────────────────────────
    async while True:             async while True:
      req = await recv_pyobj()      batch = list(self.recv_reqs)
      self.recv_reqs.append(req)    self.recv_reqs = []
                                    out = await model_client.step(batch)
                                    for obj in out: send_pyobj(obj)
                                    await asyncio.sleep(0.001)

两条协程**单线程协作**, 通过 self.recv_reqs 这个普通 Python list 共享数据
(不需要锁, 因为 asyncio 单线程内只有在 await 才会切换).

【新手最容易踩的坑】
  `await model_client.step(batch)` 在 tp_size=1 时本质是 **同步** 的 CUDA 调用,
  它**不会让出事件循环**, loop_for_recv_requests 在此期间完全跑不起来.
  真正让 recv 协程有机会跑的是后面的 `await asyncio.sleep(0.001)`.
  —— asyncio 并发是"协作式"的, 不 await 真正的 I/O 就不切换.

配套阅读: docs/tutorial_data_flow.md §4
===============================================================================
"""

import asyncio
import logging

import uvloop
import zmq
import zmq.asyncio
from sglang.srt.managers.router.model_rpc import ModelRpcClient
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import get_exception_traceback

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


class RouterManager:
    def __init__(self, model_client: ModelRpcClient, port_args: PortArgs):
        # Init communication
        # 约定: 接收方 bind, 发送方 connect.
        context = zmq.asyncio.Context(2)

        # 从 TokenizerManager 收分词后的请求 (接收方 → bind)
        self.recv_from_tokenizer = context.socket(zmq.PULL)
        self.recv_from_tokenizer.bind(f"tcp://127.0.0.1:{port_args.router_port}")

        # 把推理结果 push 给 DetokenizerManager (发送方 → connect)
        self.send_to_detokenizer = context.socket(zmq.PUSH)
        self.send_to_detokenizer.connect(
            f"tcp://127.0.0.1:{port_args.detokenizer_port}"
        )

        # Init status
        self.model_client = model_client
        # recv_reqs 是两条协程的"共享缓冲区":
        #   - loop_for_recv_requests 作为生产者往里 append;
        #   - loop_for_forward 作为消费者一次性取走并置空.
        # 不需要锁, 因为 asyncio 单线程 + 非 await 的纯 Python 操作天然原子.
        self.recv_reqs = []

        # Init Some Configs
        # 每当有请求在本轮 step 里 finish, 就多睡 30ms. 这 30ms 给了后续请求
        # 到达的时间窗口, 让它们在下一轮 step 里有机会命中 RadixCache 的前缀.
        self.extend_dependency_time = 0.03

    async def loop_for_forward(self):
        # 推理主循环: 每一轮把当前积攒下来的所有请求交给模型跑一次 step.
        while True:
            # 把这一轮要处理的请求快照一下, 并把 recv_reqs 清零,
            # 让 loop_for_recv_requests 后续继续往里塞下一批.
            next_step_input = list(self.recv_reqs)
            self.recv_reqs = []

            # 【关键】这个 await 在 tp_size=1 时并不真正让出事件循环(实现是 async_wrap 的
            # 空壳协程), 它就是同步跑完 CUDA forward. 也就是说:
            #   - prefill + decode 跑完前, recv 协程插不进来;
            #   - 单次 step 里已经把所有已攒请求批量交给 GPU 一起推了.
            out_pyobjs = await self.model_client.step(next_step_input)

            # 把结果推给 Detokenizer. send_pyobj 是非阻塞的.
            for obj in out_pyobjs:
                self.send_to_detokenizer.send_pyobj(obj)

            # async sleep for recving the subsequent request, and avoiding cache miss
            # 【优化】 有请求刚完成时额外 sleep 30ms,
            # 增加后续新请求命中 RadixCache 前缀的概率(接续对话场景收益明显).
            if len(out_pyobjs) != 0:
                has_finished = any([obj.finished for obj in out_pyobjs])
                if has_finished:
                    await asyncio.sleep(self.extend_dependency_time)

            # 至少 sleep 1ms, 这是给 loop_for_recv_requests 抓新请求的时间窗.
            # 没有这个 sleep 的话, loop_for_forward 会把 CPU 全占光, recv 协程饿死.
            await asyncio.sleep(0.001)

    async def loop_for_recv_requests(self):
        # 请求收集循环: 只管从 ZMQ 拿请求塞缓冲区, 不做任何计算.
        # 这个协程主要阻塞在 await recv_pyobj(), 一旦有请求到达就立即返回塞队列.
        while True:
            recv_req = await self.recv_from_tokenizer.recv_pyobj()
            self.recv_reqs.append(recv_req)


def start_router_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
):
    # 【Router 子进程的入口函数】
    # 这个函数是在 mp.Process 里被调用的, 所以它运行在**另一个 Python 进程**中.
    # 主进程此时阻塞在 pipe_reader.recv() 上等我们下面发 "init ok".

    logging.basicConfig(
        level=getattr(logging, server_args.log_level.upper()),
        format="%(message)s",
    )

    try:
        # ---------- 启动推理后端(模型加载 + KV cache 池) ----------
        # ModelRpcClient 在 tp_size=1 时就是直接持有 ModelRpcServer 实例,
        # __init__ 里会触发模型权重加载、NCCL/CUDA 初始化、KV cache 池建立.
        # 这一步可能持续几十秒到几分钟, 是整个启动过程最慢的一步.
        model_client = ModelRpcClient(server_args, port_args)
        # RouterManager 不直接跑模型，它持有 model_client 这个推理执行层入口；
        # 后续 loop_for_forward 每轮都会通过 model_client.step(...) 推进一次 prefill/decode。
        # RouterManager 自身 __init__ 很快, 只是建 ZMQ + 初始化状态.
        router = RouterManager(model_client, port_args)
    except Exception:
        # 任何初始化失败, 把 traceback 通过 Pipe 发给主进程, 让主进程能打印并退出
        pipe_writer.send(get_exception_traceback())
        raise

    # 握手信号: 告诉主进程"我这边已经 ready, 可以开 HTTP 了"
    pipe_writer.send("init ok")

    # ---------- 在本子进程里创建一个全新的 asyncio 事件循环 ----------
    # 【注意】子进程里没有任何已存在的事件循环可用, 必须 new_event_loop + set_event_loop.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # 把"收请求"协程挂到循环里作为后台常驻任务
    loop.create_task(router.loop_for_recv_requests())
    # run_until_complete 一直跑, 直到 loop_for_forward 结束(事实上它是死循环, 永不结束).
    # 整个子进程的生命周期被这一行撑住.
    loop.run_until_complete(router.loop_for_forward())
