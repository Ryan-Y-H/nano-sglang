"""
===============================================================================
【教学要点】DetokenizerManager — 运行在独立子进程里的"文本还原器"

数据流上它是最后一站:
  Router  ──BatchTokenIDOut(token ids)──▶  Detokenizer
  Detokenizer ──BatchStrOut(str)──▶  TokenizerManager(主进程) → HTTP 客户端

它是整个架构里最简单的一块:
  - 只有一个协程 handle_loop
  - 只做一件事: 调 HuggingFace tokenizer.batch_decode 把 token id 还原为字符串,
    再处理一下 stop_str 截断和 SentencePiece 的▁前缀空格.

【为什么要单独开一个进程?】 不是因为它慢(其实它很快). 是因为:
  1) 保持 Router 进程的推理调度不被任何额外 CPU 工作干扰;
  2) 故障隔离: decode 阶段如果遇到奇葩 token 抛异常, 不会搞挂 Router;
  3) 给未来的增量/流式 decode、敏感词过滤等功能留扩展空间.

配套阅读: docs/tutorial_data_flow.md §5
===============================================================================
"""

import asyncio

import uvloop
import zmq
import zmq.asyncio
from sglang.srt.hf_transformers_utils import get_tokenizer
from sglang.srt.managers.io_struct import BatchStrOut, BatchTokenIDOut
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import get_exception_traceback

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


class DetokenizerManager:
    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # 约定: 接收方 bind, 发送方 connect.
        context = zmq.asyncio.Context(2)

        # 从 Router 收 token id 批次 (接收方 → bind)
        self.recv_from_router = context.socket(zmq.PULL)
        self.recv_from_router.bind(f"tcp://127.0.0.1:{port_args.detokenizer_port}")

        # 把还原好的字符串发回 TokenizerManager (发送方 → connect)
        self.send_to_tokenizer = context.socket(zmq.PUSH)
        self.send_to_tokenizer.connect(f"tcp://127.0.0.1:{port_args.tokenizer_port}")

        # 这里必须再加载一份 tokenizer —— 这是另一个进程, 和主进程的 tokenizer
        # 对象不共享. 同一份 HF tokenizer 配置, 加载两次内存里各有一份副本.
        self.tokenizer = get_tokenizer(
            server_args.tokenizer_path,
            tokenizer_mode=server_args.tokenizer_mode,
            trust_remote_code=server_args.trust_remote_code,
        )

    async def handle_loop(self):
        # 本子进程唯一的协程. 永不退出.
        while True:
            # 挂在 ZMQ 异步 recv 上等 Router 推 token id 批次过来
            recv_obj = await self.recv_from_router.recv_pyobj()

            if isinstance(recv_obj, BatchTokenIDOut):
                output_tokens = recv_obj.output_tokens

                # 【核心】一次批量解码(整批一起解码, 比逐条解码快得多)
                # TODO(lmzheng): handle skip_special_tokens per request
                output_strs = self.tokenizer.batch_decode(
                    output_tokens,
                    skip_special_tokens=recv_obj.skip_special_tokens[0],
                )

                # Trim stop str
                # TODO(lmzheng): handle the case where multiple stop strs are hit
                for i in range(len(output_strs)):
                    # 如果命中了 stop string, 把 stop 之后的内容裁掉
                    if recv_obj.hit_stop_str[i] is not None:
                        pos = output_strs[i].find(recv_obj.hit_stop_str[i])
                        if pos != -1:
                            output_strs[i] = output_strs[i][:pos]

                    # 【SentencePiece 特有的坑】LLaMA 家族 tokenizer 用 U+2581 (▁)
                    # 表示"原始文本这里有个空格". batch_decode 在某些实现下会把
                    # 首词的前导空格吃掉, 这里人工补回来, 保证输出和训练时一致.
                    if len(output_tokens[i]) > 0:
                        first_token = self.tokenizer.convert_ids_to_tokens(
                            int(output_tokens[i][0])
                        )
                        if first_token.startswith("▁"):
                            output_strs[i] = " " + output_strs[i]

                # 把字符串结果推回主进程的 TokenizerManager.handle_loop,
                # 后者拿到后会 event.set() 唤醒对应的 generate_request 协程.
                self.send_to_tokenizer.send_pyobj(
                    BatchStrOut(
                        recv_obj.rids,
                        output_strs,
                        recv_obj.meta_info,
                        recv_obj.finished,
                    )
                )
            else:
                raise ValueError(f"Invalid object: {recv_obj}")


def start_detokenizer_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
):
    # 【Detokenizer 子进程的入口函数】结构和 start_router_process 完全对称.
    try:
        manager = DetokenizerManager(server_args, port_args)
    except Exception as e:
        # 初始化失败(比如 tokenizer 路径错), 把 traceback 回传主进程, 由主进程退出.
        pipe_writer.send(get_exception_traceback())
        raise

    # 握手信号: 告诉主进程本进程已就绪
    pipe_writer.send("init ok")

    # 在本子进程里创建 asyncio 事件循环(用 uvloop), 跑 handle_loop 直到永远
    loop = uvloop.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(manager.handle_loop())
