"""
Demo 06: 完整 mini 推理服务 — HTTP 到多进程管道
================================================

知识点：
  - FastAPI 接收 HTTP 请求，交给 TokenizerManager
  - TokenizerManager 通过 ZMQ 发给 Router 子进程
  - Router 推理后发给 Detokenizer 子进程
  - Detokenizer 解码后通过 ZMQ 回传给 TokenizerManager
  - TokenizerManager 用 asyncio.Event 唤醒等待的 HTTP handler
  - 支持流式（streaming）和非流式两种模式

对应源码：
  server.py                    — FastAPI 路由 + 进程启动
  tokenizer_manager.py         — 桥接 HTTP ↔ ZMQ
  router/manager.py            — 推理调度
  detokenizer_manager.py       — token 解码

运行方式：
  python demo_06_full_pipeline.py

  # 另一个终端测试：
  curl -X POST http://127.0.0.1:18000/generate \
       -H "Content-Type: application/json" \
       -d '{"text": "Hello world", "max_new_tokens": 5}'

  # 流式输出：
  curl -X POST http://127.0.0.1:18000/generate \
       -H "Content-Type: application/json" \
       -d '{"text": "Hello world", "max_new_tokens": 5, "stream": true}'

这是前 5 个 demo 所有知识点的综合运用。
"""

import asyncio
import json
import multiprocessing as mp
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import uvicorn
import zmq
import zmq.asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 消息结构 (对应 managers/io_struct.py)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class TokenizedRequest:
    """Tokenizer → Router"""
    rid: str
    input_ids: List[int]
    max_new_tokens: int
    stream: bool = False


@dataclass
class BatchTokenIDOut:
    """Router → Detokenizer"""
    rids: List[str]
    output_tokens: List[List[int]]
    finished: List[bool]


@dataclass
class BatchStrOut:
    """Detokenizer → Tokenizer"""
    rids: List[str]
    output_strs: List[str]
    finished: List[bool]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 请求状态追踪 (对应 tokenizer_manager.py 的 ReqState)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class ReqState:
    """
    每个 HTTP 请求对应一个 ReqState。
    HTTP handler await event.wait()，结果回来时 event.set() 唤醒它。
    """
    out_list: List = field(default_factory=list)
    finished: bool = False
    event: asyncio.Event = field(default_factory=asyncio.Event)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TokenizerManager — 桥接 HTTP 和 ZMQ 世界
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TokenizerManager:
    """
    运行在主进程中，职责：
    1. 接收 HTTP 请求 → 分词 → ZMQ 发给 Router
    2. ZMQ 收到 Detokenizer 结果 → 唤醒对应的 HTTP handler

    核心模式：
    - generate_request() 是个 async generator
    - 它注册 Event 后挂起，等 handle_loop() 唤醒
    - handle_loop() 是后台协程，持续从 ZMQ 接收结果
    """

    def __init__(self, tokenizer_port: int, router_port: int):
        context = zmq.asyncio.Context(2)

        # 从 Detokenizer 接收结果 (PULL, bind)
        self.recv_from_detokenizer = context.socket(zmq.PULL)
        self.recv_from_detokenizer.bind(f"tcp://127.0.0.1:{tokenizer_port}")

        # 向 Router 发送请求 (PUSH, connect)
        self.send_to_router = context.socket(zmq.PUSH)
        self.send_to_router.connect(f"tcp://127.0.0.1:{router_port}")

        # 请求状态追踪: rid → ReqState
        self.rid_to_state: Dict[str, ReqState] = {}

        # 模拟分词器
        self.vocab = {
            "Hello": 101, "world": 102, "How": 103,
            "are": 104, "you": 105, "today": 106,
            "the": 107, "weather": 108, "is": 109, "nice": 110,
        }

        self.loop_started = False

    def tokenize(self, text: str) -> List[int]:
        """简单分词: 按空格拆分，查词表"""
        return [self.vocab.get(w, 999) for w in text.split()]

    async def ensure_handle_loop(self):
        """懒启动后台接收循环（首次请求时启动）"""
        if not self.loop_started:
            self.loop_started = True
            asyncio.get_event_loop().create_task(self.handle_loop())

    async def generate_request(self, text: str, max_new_tokens: int, stream: bool):
        """
        HTTP handler 调用此方法。
        这是一个 async generator：
        - 非流式: yield 一次最终结果
        - 流式: 每个 token 生成后 yield 一次中间结果

        对应 tokenizer_manager.py:114-203
        """
        await self.ensure_handle_loop()

        rid = uuid.uuid4().hex[:8]
        input_ids = self.tokenize(text)

        # 打包并发送给 Router (ZMQ)
        req = TokenizedRequest(
            rid=rid,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            stream=stream,
        )
        self.send_to_router.send_pyobj(req)
        print(f"[TokenizerMgr] → rid={rid}, text='{text}', ids={input_ids}")

        # 注册状态，等待结果
        state = ReqState()
        self.rid_to_state[rid] = state

        # 挂起等待 — 这里让出控制权给事件循环
        # handle_loop() 收到结果后会 event.set() 唤醒我们
        while True:
            await state.event.wait()
            yield state.out_list[-1]

            if state.finished:
                del self.rid_to_state[rid]
                break
            state.event.clear()  # 流式模式：重置，等下一个 chunk

    async def handle_loop(self):
        """
        后台协程：持续从 Detokenizer 接收 ZMQ 结果，
        找到对应的 ReqState，写入结果并唤醒。

        对应 tokenizer_manager.py:210-229
        """
        print("[TokenizerMgr] handle_loop 启动，等待 Detokenizer 结果...")
        while True:
            recv_obj = await self.recv_from_detokenizer.recv_pyobj()

            if isinstance(recv_obj, BatchStrOut):
                for i, rid in enumerate(recv_obj.rids):
                    if rid in self.rid_to_state:
                        state = self.rid_to_state[rid]
                        state.out_list.append(recv_obj.output_strs[i])
                        state.finished = recv_obj.finished[i]
                        state.event.set()  # 唤醒等待的 HTTP handler!
                        print(f"[TokenizerMgr] ← rid={rid}: '{recv_obj.output_strs[i]}' "
                              f"(finished={recv_obj.finished[i]})")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Router 子进程 — 推理调度
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def router_process(router_port: int, detokenizer_port: int, pipe_writer):
    """
    对应 router/manager.py
    双循环：接收请求 + 推理转发
    """

    async def run():
        ctx = zmq.asyncio.Context(2)

        recv_from_tokenizer = ctx.socket(zmq.PULL)
        recv_from_tokenizer.bind(f"tcp://127.0.0.1:{router_port}")

        send_to_detokenizer = ctx.socket(zmq.PUSH)
        send_to_detokenizer.connect(f"tcp://127.0.0.1:{detokenizer_port}")

        pipe_writer.send("init ok")

        # 状态
        recv_reqs: List[TokenizedRequest] = []
        pending: Dict[str, TokenizedRequest] = {}
        generated: Dict[str, List[int]] = {}

        # 模拟的 "模型"：输入任何内容，输出固定 token 序列
        model_output_vocab = [201, 202, 203, 204, 205, 206, 207, 208]
        step_counter = 0

        async def recv_loop():
            """循环1: 接收来自 Tokenizer 的请求"""
            while True:
                req = await recv_from_tokenizer.recv_pyobj()
                recv_reqs.append(req)
                print(f"[Router] ← 收到 rid={req.rid}")

        async def forward_loop():
            """
            循环2: 推理 + 转发
            每步取走所有等待的请求，加入 pending，
            然后为所有 pending 请求各生成一个 token
            """
            nonlocal step_counter

            while True:
                # 取走新到达的请求
                if recv_reqs:
                    for req in recv_reqs:
                        pending[req.rid] = req
                        generated[req.rid] = []
                    recv_reqs.clear()

                # 如果没有活跃请求，短暂等待
                if not pending:
                    await asyncio.sleep(0.05)
                    continue

                # 模拟一步推理 (对应 model_client.step())
                step_counter += 1
                await asyncio.sleep(0.15)  # 模拟GPU推理耗时

                rids = []
                outputs = []
                finished_flags = []

                for rid, req in list(pending.items()):
                    new_token = model_output_vocab[step_counter % len(model_output_vocab)]
                    generated[rid].append(new_token)

                    rids.append(rid)
                    outputs.append(list(generated[rid]))
                    is_done = len(generated[rid]) >= req.max_new_tokens
                    finished_flags.append(is_done)

                    if is_done:
                        del pending[rid]
                        del generated[rid]

                # 发送一个 batch 给 Detokenizer
                batch_out = BatchTokenIDOut(
                    rids=rids,
                    output_tokens=outputs,
                    finished=finished_flags,
                )
                send_to_detokenizer.send_pyobj(batch_out)
                print(f"[Router] → step {step_counter}: batch rids={rids}, finished={finished_flags}")

                await asyncio.sleep(0.01)

        # 双循环并发运行
        await asyncio.gather(recv_loop(), forward_loop())

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Detokenizer 子进程 — token 解码
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def detokenizer_process(detokenizer_port: int, tokenizer_port: int, pipe_writer):
    """
    对应 detokenizer_manager.py
    接收 token IDs，解码为文本，发回 Tokenizer
    """

    async def run():
        ctx = zmq.asyncio.Context(2)

        recv_from_router = ctx.socket(zmq.PULL)
        recv_from_router.bind(f"tcp://127.0.0.1:{detokenizer_port}")

        send_to_tokenizer = ctx.socket(zmq.PUSH)
        send_to_tokenizer.connect(f"tcp://127.0.0.1:{tokenizer_port}")

        pipe_writer.send("init ok")

        # 模拟反向词表
        decode_vocab = {
            201: "I", 202: " think", 203: " therefore",
            204: " I", 205: " am", 206: " happy",
            207: " today", 208: "!",
        }

        print("[Detokenizer] 就绪，等待 Router 输出...")

        while True:
            batch = await recv_from_router.recv_pyobj()

            output_strs = []
            for tokens in batch.output_tokens:
                text = "".join(decode_vocab.get(t, f"[{t}]") for t in tokens)
                output_strs.append(text)

            str_out = BatchStrOut(
                rids=batch.rids,
                output_strs=output_strs,
                finished=batch.finished,
            )
            send_to_tokenizer.send_pyobj(str_out)
            print(f"[Detokenizer] 解码: {dict(zip(batch.rids, output_strs))}")

    asyncio.run(run())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FastAPI HTTP 服务 (对应 server.py)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

app = FastAPI()
tokenizer_manager: Optional[TokenizerManager] = None


@app.post("/generate")
async def generate(request: dict):
    """
    对应 server.py:40-60
    接收用户请求，调用 TokenizerManager，返回结果

    请求格式:
      {"text": "Hello world", "max_new_tokens": 5, "stream": false}
    """
    text = request.get("text", "Hello world")
    max_new_tokens = request.get("max_new_tokens", 3)
    stream = request.get("stream", False)

    result_gen = tokenizer_manager.generate_request(text, max_new_tokens, stream)

    if stream:
        # 流式: 每生成一个 token 就返回一个 chunk
        async def stream_results():
            async for chunk in result_gen:
                yield (json.dumps({"text": chunk}) + "\n").encode()

        return StreamingResponse(stream_results(), media_type="text/event-stream")
    else:
        # 非流式: 等待全部生成完毕，一次性返回
        final_text = None
        async for chunk in result_gen:
            final_text = chunk
        return {"text": final_text}


@app.get("/health")
async def health():
    return {"status": "ok"}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 启动入口 (对应 server.py:80-145)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def launch_server():
    """
    完整启动流程：
    1. 分配端口
    2. 创建 TokenizerManager (主进程)
    3. 启动 Router 子进程
    4. 启动 Detokenizer 子进程
    5. 用 Pipe 等待子进程就绪
    6. 启动 HTTP 服务
    """
    global tokenizer_manager

    # 端口分配 (对应 alloc_usable_network_port)
    tokenizer_port = 18101
    router_port = 18102
    detokenizer_port = 18103
    http_port = 18000

    print("=" * 60)
    print("Demo 6: 完整 mini 推理服务")
    print("=" * 60)
    print()
    print("架构:")
    print(f"  HTTP :{http_port} → [TokenizerMgr] →(ZMQ:{router_port})→ [Router]")
    print(f"                 ↑                              ↓")
    print(f"          (ZMQ:{tokenizer_port})           (ZMQ:{detokenizer_port})")
    print(f"                 ↑                              ↓")
    print(f"                 └────────── [Detokenizer] ←────┘")
    print()

    # 1. 创建 TokenizerManager (主进程，桥接 HTTP ↔ ZMQ)
    tokenizer_manager = TokenizerManager(tokenizer_port, router_port)

    # 2. 启动子进程 (用 Pipe 做启动同步 — Demo 01 的知识)
    pipe_router_r, pipe_router_w = mp.Pipe(duplex=False)
    pipe_detoken_r, pipe_detoken_w = mp.Pipe(duplex=False)

    proc_router = mp.Process(
        target=router_process,
        args=(router_port, detokenizer_port, pipe_router_w),
    )
    proc_detoken = mp.Process(
        target=detokenizer_process,
        args=(detokenizer_port, tokenizer_port, pipe_detoken_w),
    )

    proc_router.start()
    proc_detoken.start()

    # 3. 等待子进程就绪 (阻塞! 对应 server.py:120-128)
    router_state = pipe_router_r.recv()
    detoken_state = pipe_detoken_r.recv()

    print(f"[Main] Router: {router_state}")
    print(f"[Main] Detokenizer: {detoken_state}")

    if router_state != "init ok" or detoken_state != "init ok":
        proc_router.kill()
        proc_detoken.kill()
        raise RuntimeError("子进程初始化失败")

    # 4. 启动 HTTP 服务
    print(f"\n[Main] 所有进程就绪! 启动 HTTP 服务在 http://127.0.0.1:{http_port}")
    print()
    print("测试命令:")
    print(f'  curl -X POST http://127.0.0.1:{http_port}/generate \\')
    print(f'       -H "Content-Type: application/json" \\')
    print(f'       -d \'{{"text": "Hello world", "max_new_tokens": 5}}\'')
    print()
    print(f'  # 流式:')
    print(f'  curl -X POST http://127.0.0.1:{http_port}/generate \\')
    print(f'       -H "Content-Type: application/json" \\')
    print(f'       -d \'{{"text": "Hello world", "max_new_tokens": 5, "stream": true}}\'')
    print()
    print("-" * 60)

    uvicorn.run(app, host="127.0.0.1", port=http_port, log_level="warning")


if __name__ == "__main__":
    launch_server()
