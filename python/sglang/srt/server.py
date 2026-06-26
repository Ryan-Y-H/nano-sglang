"""SRT: SGLang Runtime

===============================================================================
【教学总览】整个推理服务的编排中心。本文件做两件事:

  A) 定义 FastAPI 的 HTTP 路由(/generate、/v1/completions 等)
  B) 提供 launch_server() 函数, 负责:
     ① 分配端口
     ② 主进程内实例化 TokenizerManager
     ③ fork 出 Router 子进程 + Detokenizer 子进程
     ④ 通过 mp.Pipe 同步等待两个子进程"init ok"
     ⑤ 在**另一个新线程**里开 uvicorn 跑 FastAPI

进程/线程拓扑一览:

  主进程
    ├─ 主线程: 跑 launch_server(), 启动完就 return
    ├─ HTTP 线程(uvicorn): 跑 asyncio 事件循环, 里面的协程都在这
    │     ├─ FastAPI route: generate_request / v1_completions
    │     └─ TokenizerManager.handle_loop (懒启动的后台收结果协程)
    ├─ Router 子进程: 独立 asyncio 事件循环 + ModelRpcServer + CUDA
    └─ Detokenizer 子进程: 独立 asyncio 事件循环 + HF tokenizer

配套阅读: docs/tutorial_data_flow.md  (强烈建议先读一遍)
===============================================================================
"""

import asyncio
import json
import multiprocessing as mp
import sys
import threading

# 【坑】 Python 某些版本在 multiprocessing + threading 混用时, 退出会出现
# "ValueError: Invalid dispatch_key" 之类的 bug. 这里把 _register_atexit
# 替换成空函数来规避.
setattr(threading, "_register_atexit", lambda *args, **kwargs: None)

import uvicorn
import uvloop
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from sglang.srt.managers.detokenizer_manager import start_detokenizer_process
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.openai_protocol import CompletionRequest
from sglang.srt.managers.router.manager import start_router_process
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import alloc_usable_network_port

# uvloop 是 asyncio 默认事件循环的 C 语言替代品, 显著更快. 这里把全局默认
# 事件循环策略替换成 uvloop. 后面 uvicorn.run(..., loop="uvloop") 也会配合.
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


# 【新手注意】app 和 tokenizer_manager 是模块级全局变量,
# 之所以能这么写, 是因为 FastAPI 路由函数和 TokenizerManager 都活在
# 同一个主进程里(HTTP 线程), 直接共享内存即可, 不需要 IPC.
app = FastAPI()
tokenizer_manager = None


@app.get("/get_model_info")
async def get_model_info():
    # 一个最简单的健康/信息查询接口, 用于客户端确认服务端模型是哪一个
    result = {
        "model_path": tokenizer_manager.model_path,
    }
    return result


@app.post("/generate")
async def generate_request(obj: GenerateReqInput):
    # 【数据流起点】FastAPI 自动把 JSON 反序列化成 GenerateReqInput dataclass
    obj.post_init()  # 补齐默认字段(rid、sampling_params 等)

    # tokenizer_manager.generate_request 是个 async generator,
    # 它会把请求 tokenize 并 push 到 Router, 然后 await 在 asyncio.Event 上
    # 等后台 handle_loop 协程把结果塞回来.
    result_generator = tokenizer_manager.generate_request(obj)

    if obj.stream:
        # 流式返回: 每拿到一段新内容就立刻 yield, FastAPI 负责分块推给客户端.
        # 每块之间用 "\0" 分隔, 方便客户端按 null 字节切分解析.
        async def stream_results():
            async for out in result_generator:
                yield (json.dumps(out) + "\0").encode("utf-8")

        return StreamingResponse(stream_results(), media_type="text/event-stream")
    else:
        # 非流式: 只取第一个(也是最后一个) yield 就返回
        ret = await result_generator.__anext__()
        return ret


@app.post("/v1/completions")
async def v1_completions(obj: CompletionRequest):
    # OpenAI 兼容层. 内部转成 GenerateReqInput 后走同一套 /generate 的实现.
    assert obj.n == 1
    obj = GenerateReqInput(
        text=obj.prompt,
        sampling_params={
            "temperature": obj.temperature,
            "max_new_tokens": obj.max_tokens,
            "stop": obj.stop,
        },
    )
    ret = await generate_request(obj)
    return {
        "choices": [{"text": ret["text"]}],
    }
# ======================================================================
# 【启动步骤总览】 launch_server() 的工作可以概括为:
#
# 主进程层级
#   ✅ 主进程创建 TokenizerManager
#   ✅ 子进程启动 router 和 detokenizer
#   ✅ 通过 Pipe 阻塞等待两个子进程的 "init ok" 信号
#   ✅ 新线程启动 HTTP API 服务 ← 就是最后一步
#
# 子进程层级
#   ✅ router 进程创建 ModelRpcClient (内部加载模型权重、建 KV cache)
#   ✅ detokenizer 进程创建 DetokenizerManager (加载 HF tokenizer)
#   ✅ 各自向 pipe_writer.send("init ok")
#   ✅ router 进程启动两条协程: loop_for_recv_requests + loop_for_forward
#   ✅ detokenizer 进程启动 handle_loop 协程
# ======================================================================

def launch_server(server_args):
    global tokenizer_manager

    # ---------- ① 分配可用端口 ----------
    # 一共要 4 + tp_size 个: tokenizer / router / detokenizer / nccl / 每 rank 一个 RPC 端口
    # used_list 里传进 server_args.port 是为了避免和 FastAPI 对外端口冲突.
    can_use_ports = alloc_usable_network_port(
        num=4 + server_args.tp_size, used_list=(server_args.port,)
    )
    port_args = PortArgs(
        tokenizer_port=can_use_ports[0],
        router_port=can_use_ports[1],
        detokenizer_port=can_use_ports[2],
        nccl_port=can_use_ports[3],
        model_rpc_ports=can_use_ports[4:],
    )

    # ---------- ② 主进程内实例化 TokenizerManager ----------
    # 注意 TokenizerManager 不是一个独立进程! 它就是个 Python 对象,
    # 活在主进程里, 后面会被 HTTP 线程里的协程访问.
    # 这里的 __init__ 做了: 建 ZMQ socket、加载 HF tokenizer/processor.
    # tokenizer是放在主进程的
    tokenizer_manager = TokenizerManager(server_args, port_args) # 构造多模态tokenizer

    # ---------- ③ 建立"启动握手"管道 ----------
    # mp.Pipe(duplex=False) 返回 (读端, 写端), 单向管道.
    # 用途: 子进程启动完成后, 子进程用 writer.send("init ok"),
    #      主进程在 reader.recv() 上阻塞, 以此确认子进程已就绪.
    # 这是跨进程同步的一种最朴素的"生产者-消费者"模式.
    # 管道的作用：让主进程知道子进程是否创建成功
    pipe_router_reader, pipe_router_writer = mp.Pipe(duplex=False)
    pipe_detoken_reader, pipe_detoken_writer = mp.Pipe(duplex=False)

    # ---------- ④ 启动 Router 子进程 ----------
    # mp.Process 会 fork(或 spawn) 一个新的 Python 解释器进程,
    # 新进程里会调用 start_router_process(server_args, port_args, writer).
    # 在那个函数里会实例化 ModelRpcClient(加载权重)、RouterManager(建 ZMQ).
    # pipe_router_writer 是为了通知数据的
    # 启动后创建了 router 和 modelrpc 两个子进程
    proc_router = mp.Process(
        target=start_router_process,
        args=(
            server_args,
            port_args,
            pipe_router_writer,
        ),
    )
    proc_router.start()

    # ---------- ⑤ 启动 Detokenizer 子进程 ----------
    proc_detoken = mp.Process(
        target=start_detokenizer_process,
        args=(
            server_args,
            port_args,
            pipe_detoken_writer,
        ),
    )
    proc_detoken.start()

    # ---------- ⑥ 阻塞等两个子进程就绪 ----------
    # 这两个 recv() 会阻塞主线程, 直到子进程发来 "init ok" 或 exception traceback.
    # 为什么必须等? 因为子进程加载模型权重需要几十秒, 如果不等就打开 HTTP 端口,
    # 用户发来的请求会打到一个还没有模型的引擎上, 直接报错.
    # router_init_state 和 detoken_init_state 是为了检查启动状态的  
    # 生产者和消费者模式
    router_init_state = pipe_router_reader.recv()
    detoken_init_state = pipe_detoken_reader.recv()
    # 检查启动状态: 任一失败就把所有子进程都 kill, 主进程退出.
    if router_init_state != "init ok" or detoken_init_state != "init ok":
        proc_router.kill()
        proc_detoken.kill()
        print("router init state:", router_init_state)
        print("detoken init state:", detoken_init_state)
        sys.exit(1)
    # 到这一步: tokenizer(主进程)、router(子进程)、detokenizer(子进程)都就绪了.
    assert proc_router.is_alive() and proc_detoken.is_alive()

    # ---------- ⑦ 新线程启动 HTTP 服务 ----------
    # 【为什么必须放到新线程?】
    #   uvicorn.run() 内部是一个 while True 的事件循环, 永远不会 return.
    #   如果直接在主线程里调, launch_server() 就被卡死无法返回;
    #   如果再 fork 一个进程, HTTP 那边就访问不到主进程里的 tokenizer_manager
    #   全局对象(进程之间内存不共享).
    #   所以选择开新线程: 既能异步跑起来, 又天然和主进程共享 Python 对象.
    #
    # 【为什么 GIL 不会卡住它?】
    #   HTTP 线程做的几乎全是 I/O 等待(等网络请求、等 ZMQ), 这些调用会主动
    #   释放 GIL. 真正的 CPU/GPU 重活都在 Router 子进程里做, 不挤这条线程.
    def launch_server():
        # uvicorn.run 会在当前线程内创建 asyncio 事件循环(用 uvloop),
        # 把 FastAPI app 挂上去, 然后跑 while True 接请求.
        uvicorn.run(
            app,
            host=server_args.host,
            port=server_args.port,
            log_level=server_args.log_level,
            timeout_keep_alive=5,
            loop="uvloop",
        )

    t = threading.Thread(target=launch_server)
    t.start()
