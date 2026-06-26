"""
===============================================================================
【教学要点】TokenizerManager — 主进程内、HTTP 层与推理层之间的桥梁

这是新手最需要看懂的一块, 因为它把"同步 HTTP 请求"翻译成了"异步消息往返":

  HTTP 请求  ──┐
              ▼
       generate_request(rid)  协程 A  ← FastAPI 路由挂的
        1. tokenizer.encode(text)
        2. ZMQ PUSH → Router
        3. rid_to_state[rid] = ReqState(event,...)
        4. await event.wait()   ← 挂起, 把 HTTP 线程让给其他协程
        5. yield state.out_list[-1]
        6. event.clear() → 继续 await

       handle_loop()          协程 B  ← 后台懒启动的一条永久协程
        while True:
          msg = await recv_from_detokenizer.recv_pyobj()
          for rid in msg.rids:
            rid_to_state[rid].out_list.append(...)
            rid_to_state[rid].event.set()   ← **唤醒 A**

两条协程都活在同一个 HTTP 线程的 asyncio 事件循环里, 通过 rid 对齐, 通过
asyncio.Event 做信号灯. 这是一套典型的"协程间生产者-消费者 + 路由分发"模型.

配套阅读: docs/tutorial_data_flow.md §3
===============================================================================
"""

import asyncio
import concurrent.futures
import dataclasses
import os
from typing import List

import numpy as np
import transformers
import uvloop
import zmq
import zmq.asyncio
from sglang.srt.hf_transformers_utils import (
    get_config,
    get_context_length,
    get_processor,
    get_tokenizer,
)
from sglang.srt.managers.io_struct import (
    BatchStrOut,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import get_exception_traceback, is_multimodal_model, load_image

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


@dataclasses.dataclass
class ReqState:
    """
    单个请求的"运行态"快照. TokenizerManager 用 rid → ReqState 的字典
    维护所有 in-flight 请求. handle_loop 收到结果时, 用 rid 找到对应 state,
    往 out_list 里追加新内容, 然后 event.set() 把上面等在 await event.wait()
    的 generate_request 协程唤醒.
    """
    out_list: List              # 累积的输出(流式场景下会被多次 append)
    finished: bool              # 该请求是不是已经结束
    event: asyncio.Event        # **协程间**信号灯(不是 threading.Event!)
    lock: asyncio.Lock          # 保留的并发锁(目前代码未使用)


global global_processor


def init_global_processor(server_args: ServerArgs):
    # 仅多模态场景用. 该函数会在 ProcessPoolExecutor 的每个 worker 进程里
    # 被调用一次, 把 HF processor 加载为进程内全局变量, 避免每次 imgae 处理
    # 都重复构造.
    global global_processor
    transformers.logging.set_verbosity_error()
    global_processor = get_processor(
        server_args.tokenizer_path,
        tokenizer_mode=server_args.tokenizer_mode,
        trust_remote_code=server_args.trust_remote_code,
    )


def get_pixel_values(image_data, processor=None):
    # 在 worker 子进程里跑(多模态时), 把一张图片转成模型能吃的 pixel_values.
    # 做在子进程里是为了: a) 绕开 GIL, 让多张图片真正并行; b) 避免大张量的
    # 构造阻塞主进程的事件循环.
    try:
        processor = processor or global_processor
        image = load_image(image_data)
        image_hash = hash(image_data)
        pixel_values = processor.image_processor(image)["pixel_values"][0]
        pixel_values = pixel_values.astype(np.float16)
        return pixel_values, image_hash
    except Exception:
        print("Exception in TokenizerManager:\n" + get_exception_traceback())


class TokenizerManager:
    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # ---------- 建 ZMQ socket ----------
        # zmq.asyncio.Context 是 ZMQ 的异步上下文, 配套 `await sock.recv_pyobj()`.
        # 【约定】本工程里统一规则: **接收方 bind**(监听端口), **发送方 connect**.
        context = zmq.asyncio.Context(2)

        # 接收 detokenizer 发回的文本结果. 我们是"接收方"所以 bind.
        self.recv_from_detokenizer = context.socket(zmq.PULL)
        # 信息发送方主动连接到对方的port接口
        # 信息接收方监听port接口
        self.recv_from_detokenizer.bind(f"tcp://127.0.0.1:{port_args.tokenizer_port}")

        # 向 Router 发送分词后的请求. 我们是"发送方"所以 connect.
        self.send_to_router = context.socket(zmq.PUSH)
        self.send_to_router.connect(f"tcp://127.0.0.1:{port_args.router_port}")

        self.model_path = server_args.model_path
        self.hf_config = get_config(
            self.model_path, trust_remote_code=server_args.trust_remote_code
        )
        # 获取模型长度，乘以rope_ratio，放大上限
        self.context_len = get_context_length(self.hf_config)  # 4096 llama2-7b

        # ---------- 加载分词器 ----------
        # 多模态模型需要 processor(含 image_processor + tokenizer), 其他直接用 tokenizer.
        if is_multimodal_model(self.model_path): # 就是个字符串检测函数
            self.processor = get_processor( # 调用transformers库，能够获得多个processor，处理图像的、语音的、文本的
                server_args.tokenizer_path,
                tokenizer_mode=server_args.tokenizer_mode,
                trust_remote_code=server_args.trust_remote_code,
            )
            self.tokenizer = self.processor.tokenizer
            # 【坑】 HF tokenizers 库内置了 Rust 多线程. 和下面的 ProcessPoolExecutor(多进程)
            # 配合时容易在 fork 时死锁或报警告. 所以这里主动关掉 tokenizer 内部的多线程.
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            # 多模态图像预处理放到独立的进程池里做, 避开 GIL.
            self.executor = concurrent.futures.ProcessPoolExecutor(
                initializer=init_global_processor, initargs=(server_args,)
            )
        else:
            self.tokenizer = get_tokenizer(
                server_args.tokenizer_path,
                tokenizer_mode=server_args.tokenizer_mode,
                trust_remote_code=server_args.trust_remote_code,
            )

        # ---------- 协程状态 ----------
        # 【重要】handle_loop() 必须在 HTTP 线程的 asyncio 事件循环**已经就绪**后才
        # 能启动. 此刻 __init__ 还跑在主线程上, 事件循环都还没建好, 所以这里只能
        # 设个标志位, 等第一次请求打进来时再懒启动.
        self.to_create_loop = True # 后台接收结果的协程循环是否已经启动，只启动一次

        # rid → ReqState 映射: 请求到运行态的路由表.
        # handle_loop 收到 detokenizer 发来的 BatchStrOut 后, 靠这张表把结果
        # 塞给等待的协程, 然后 event.set() 唤醒它.
        # 请求id到请求状态的映射
        # 一个请求id对应一个请求状态，请求状态包含输出列表、是否完成、事件、锁
        # handle loop从detokenizer接收的返回结果后，会找到对应状态，把输出塞进去并event.set()，让等待该结果的协程继续执行
        self.rid_to_state = {}  # Dict[str -> ReqState] 
        

    async def get_pixel_values(self, image_data):
        # 多模态: 把图像预处理丢进 ProcessPoolExecutor 子进程, 通过 run_in_executor
        # 融入到 asyncio 事件循环中("看起来"是 await 异步, 实际底层是 future).
        if self.executor is not None:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor, get_pixel_values, image_data
            )
        else:
            return get_pixel_values(image_data, self.processor)

    async def generate_request(self, obj: GenerateReqInput):
        # 【数据流关键函数】每一个 HTTP /generate 请求, 都会进到这里.
        # 它是一个 async generator (函数内部有 yield), 调用它会返回一个异步迭代器.

        # 首次请求时懒启动后台 handle_loop (见 __init__ 的说明)
        if self.to_create_loop:
            await self.create_handle_loop()

        is_single = isinstance(obj.text, str)

        if is_single:
            # =============== 单条请求分支 ===============
            rid = obj.rid

            # 同步 CPU 动作, 会短暂占用 HTTP 线程. 因为一般 prompt 不长, 代价可接受.
            input_ids = self.tokenizer.encode(obj.text)

            # 规整采样参数(stop string → stop_token_ids、裁剪长度等)
            sampling_params = SamplingParams(**obj.sampling_params)
            if sampling_params.max_new_tokens != 0:
                sampling_params.normalize(self.tokenizer)
                sampling_params.verify()

            # 多模态: 把图片转成 pixel_values
            if obj.image_data is None:
                pixel_values, image_hash = None, None
            else:
                pixel_values, image_hash = await self.get_pixel_values(obj.image_data)

            # 封装成跨进程要发出去的结构
            tokenized_obj = TokenizedGenerateReqInput(
                rid=rid,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_hash=image_hash,
                sampling_params=sampling_params,
                return_normalized_logprob=obj.return_normalized_logprob,
                normalized_logprob_start_len=obj.normalized_logprob_start_len,
                stream=obj.stream,
            )
            # 【跨进程】 通过 ZMQ 一次 pickle + 网络拷贝, 发给 Router 子进程
            self.send_to_router.send_pyobj(tokenized_obj)

            # 注册自己的 ReqState 到路由表, 后面 handle_loop 会根据 rid 找到它.
            lock = asyncio.Lock()
            event = asyncio.Event()
            state = ReqState([], False, event, lock)
            self.rid_to_state[rid] = state

            # 等结果并流式 yield:
            while True:
                # 【挂起点】 这里让出事件循环, HTTP 线程可以去处理别的请求协程.
                # 当 handle_loop 收到该 rid 的结果并 event.set() 后, 本协程才会被唤醒.
                await event.wait()
                yield state.out_list[-1]
                state.out_list = []          # 清空, 等下一段
                if state.finished:
                    del self.rid_to_state[rid]
                    break
                event.clear()                # 重置信号灯, 等下一次 set
        else:
            # =============== 批量请求分支(非流式) ===============
            # 逻辑和单条一样, 只是对每条都 send 一次, 然后统一等所有 event 被 set.
            assert obj.stream is False
            bs = len(obj.text)
            for i in range(bs):
                rid = obj.rid[i]
                input_ids = self.tokenizer.encode(obj.text[i])
                sampling_params = SamplingParams(**obj.sampling_params[i])
                if sampling_params.max_new_tokens != 0:
                    sampling_params.normalize(self.tokenizer)
                    sampling_params.verify()
                if obj.image_data[i] is None:
                    pixel_values, image_hash = None, None
                else:
                    pixel_values, image_hash = await self.get_pixel_values(
                        obj.image_data[i]
                    )
                tokenized_obj = TokenizedGenerateReqInput(
                    rid=rid,
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_hash=image_hash,
                    sampling_params=sampling_params,
                    return_normalized_logprob=obj.return_normalized_logprob[i],
                    normalized_logprob_start_len=obj.normalized_logprob_start_len[i],
                    stream=obj.stream,
                )
                self.send_to_router.send_pyobj(tokenized_obj)

                lock = asyncio.Lock()
                event = asyncio.Event()
                state = ReqState([], False, event, lock)
                self.rid_to_state[rid] = state

            # 挨个等所有 rid 完成, 汇总结果一次性返回
            output_list = []
            for i in range(bs):
                rid = obj.rid[i]
                state = self.rid_to_state[rid]
                await state.event.wait()
                output_list.append(state.out_list[-1])
                assert state.finished
                del self.rid_to_state[rid]

            yield output_list

    async def create_handle_loop(self):
        # 把懒启动开关关掉, 避免并发请求同时启动多份 handle_loop.
        # 严格讲这里在并发下也不是原子的, 但因为 asyncio 单线程, 只要我们在 await
        # 之前把标志位设掉, 就不会被其他协程看到 True 状态.
        self.to_create_loop = False
        loop = asyncio.get_event_loop()
        # create_task 会把协程挂到当前(HTTP 线程的)事件循环里, 作为后台永久任务.
        loop.create_task(self.handle_loop())

    async def handle_loop(self):
        # 【后台协程】永不退出. 作用是: 从 detokenizer 拉结果, 按 rid 分发回
        # 对应 generate_request 协程. 这是整条数据流的"回收端".
        while True:
            # 挂在 ZMQ 的异步 recv 上, 等 detokenizer 把 BatchStrOut 推过来
            recv_obj = await self.recv_from_detokenizer.recv_pyobj()

            if isinstance(recv_obj, BatchStrOut):
                for i, rid in enumerate(recv_obj.rids):
                    recv_obj.meta_info[i]["id"] = rid
                    out_dict = {
                        "text": recv_obj.output_str[i],
                        "meta_info": recv_obj.meta_info[i],
                    }
                    state = self.rid_to_state[rid]
                    state.out_list.append(out_dict)
                    state.finished = recv_obj.finished[i]
                    # 【唤醒点】把对应的 generate_request 协程从 await event.wait() 里放出来.
                    state.event.set()
            else:
                raise ValueError(f"Invalid object: {recv_obj}")
