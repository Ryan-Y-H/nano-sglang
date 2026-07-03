"""
===============================================================================
【教学要点】ModelRpcServer / ModelRpcClient — 推理执行层

这一层是"真正跑 GPU 的地方". 结构分两半:

  ModelRpcServer  (真正执行者)
    ├─ ModelRunner (load weights, forward_extend / forward_decode)
    ├─ RadixCache (KV 前缀复用)
    ├─ Scheduler (LPM / FCFS / 随机调度)
    └─ forward_queue + running_batch (两级队列: 等 prefill / 正在 decode)

  ModelRpcClient (Router 看到的对外接口)
    ├─ tp_size == 1: 直接持有 ModelRpcServer 实例, 不走 RPC, 零开销.
    └─ tp_size > 1 : 每个 rank 一个子进程 + ThreadedServer + rpyc,
                     ModelRpcClient 并行 rpyc.async_ 调用所有 rank, 再 gather 结果.

一条请求在 ModelRpcServer 内部的生命周期:

  入队 forward_queue
      │
      ▼  (某一次 forward_step 挑中)
  prefill (EXTEND):  forward_fill_batch → 一次性计算整段 prompt 的 KV → 吐首 token
      │
      ▼  (之后每次 forward_step 都轮到它)
  decode ×N:          forward_decode_batch → 每次吐 1 个新 token
      │
      ▼
  check_finished     (命中 EOS / stop / max_new_tokens)
      │
      ▼
  handle_finished_requests
      │   组 BatchTokenIDOut, 放到 out_pyobjs
      │   释放 KV cache 回池子, 把 prompt+output 写回 RadixCache
      ▼
  Router 从 exposed_step 拿到返回值, ZMQ PUSH → Detokenizer

配套阅读: docs/tutorial_data_flow.md §4.3 / §4.4
===============================================================================
"""

import asyncio
import logging
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import rpyc
import torch
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer
from sglang.srt.constrained.fsm_cache import FSMCache
from sglang.srt.hf_transformers_utils import get_processor, get_tokenizer
from sglang.srt.managers.io_struct import BatchTokenIDOut, TokenizedGenerateReqInput
from sglang.srt.managers.router.infer_batch import Batch, ForwardMode, Req
from sglang.srt.managers.router.model_runner import ModelRunner
from sglang.srt.managers.router.radix_cache import RadixCache
from sglang.srt.managers.router.scheduler import Scheduler
from sglang.srt.model_config import ModelConfig
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import (
    get_exception_traceback,
    get_int_token_logit_bias,
    is_multimodal_model,
    set_random_seed,
)

logger = logging.getLogger("model_rpc")


class ModelRpcServer(rpyc.Service):
    # 继承自 rpyc.Service 是为了支持 tp_size>1 的 RPyC 远程调用;
    # tp_size=1 时本类会被直接实例化 + 调用, 和 RPyC 无关.

    def exposed_init_model(
        self,
        tp_rank: int,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # 【启动最慢的一步】在 Router 子进程(或 rank 子进程)里执行:
        #   1) 解析配置
        #   2) 初始化 NCCL + CUDA context
        #   3) 加载模型权重到 GPU
        #   4) 规划 KV cache 内存池
        #   5) 构建 Scheduler / RadixCache / FSMCache
        # 全部完成后, Router 才会向主进程发 "init ok".
        server_args, port_args = [obtain(x) for x in [server_args, port_args]]

        # Copy arguments
        self.model_mode = server_args.model_mode
        self.tp_rank = tp_rank
        self.tp_size = server_args.tp_size
        self.schedule_heuristic = server_args.schedule_heuristic

        # Init model and tokenizer
        # ModelConfig中封装了huggingface_config
        self.model_config = ModelConfig(
            server_args.model_path, server_args.trust_remote_code
        )
        # ModelRunner 内部做了:
        #   - NCCL 通信 group 建立
        #   - 模型权重加载到 GPU
        #   - KV cache 池预分配(max_total_num_token 个 slot)
        self.model_runner = ModelRunner(
            self.model_config,
            server_args.mem_fraction_static,  # 决定权重以外预留给 KV cache 池的显存比例
            tp_rank,
            server_args.tp_size,
            port_args.nccl_port,  # TP 多卡场景下 NCCL 通信使用的端口
            server_args.load_format,
            server_args.trust_remote_code,
            server_args.model_mode,
        )
        # 多模态模型需要 processor；纯文本模型只需要 tokenizer。
        if is_multimodal_model(server_args.model_path):
            self.processor = get_processor(
                server_args.tokenizer_path,
                tokenizer_mode=server_args.tokenizer_mode,
                trust_remote_code=server_args.trust_remote_code,
            )
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = get_tokenizer(
                server_args.tokenizer_path,
                tokenizer_mode=server_args.tokenizer_mode,
                trust_remote_code=server_args.trust_remote_code,
            )
        self.eos_token_id = self.tokenizer.eos_token_id
        self.max_total_num_token = self.model_runner.max_total_num_token
        self.max_num_running_seq = self.max_total_num_token // 2
        self.max_prefill_num_token = max(
            self.model_config.context_len, self.max_total_num_token // 6
        )
        self.int_token_logit_bias = torch.tensor(
            get_int_token_logit_bias(self.tokenizer, self.model_config.vocab_size)
        )
        set_random_seed(server_args.random_seed)
        logger.info(
            f"Rank {self.tp_rank}: "
            f"max_total_num_token={self.max_total_num_token}, "
            f"max_prefill_num_token={self.max_prefill_num_token}, "
            f"context_len={self.model_config.context_len}, "
            f"model_mode={self.model_mode}"
        )

        # Init cache
        # RadixCache: 基数树, 用来在多请求之间复用已经计算过的前缀 KV cache.
        # (比如 system prompt 相同的多轮对话, 前面那段不用重复 prefill)
        self.tree_cache = RadixCache(disable="no-cache" in self.model_mode)

        # Scheduler: 从 forward_queue 里按策略挑请求出来组 batch.
        # schedule_heuristic 可选 "lpm"(最长前缀匹配优先) / "fcfs" / ...
        self.scheduler = Scheduler(
            self.schedule_heuristic,
            self.max_num_running_seq,
            self.max_prefill_num_token,
            self.max_total_num_token,
            self.tree_cache,
        )
        self.req_to_token_pool = self.model_runner.req_to_token_pool
        self.token_to_kv_pool = self.model_runner.token_to_kv_pool

        # Init running status
        # 两级队列:
        #   forward_queue  : 新来的、还没 prefill 过的请求
        #   running_batch  : 已 prefill, 正在 decode 的请求集合(打成 Batch)
        self.forward_queue: List[Req] = []
        self.running_batch: Batch = None
        # 本轮 step 要返回给 Router 的输出(积攒多次 forward 的结果一起发)
        self.out_pyobjs = []
        self.decode_forward_ct = 0
        self.stream_interval = 2

        # Init the FSM cache for constrained generation
        self.regex_fsm_cache = FSMCache(self.tokenizer)

    def exposed_step(self, recv_reqs):
        # 【Router 每轮 forward 调用的入口】做三件事:
        #   1) 把新请求(TokenizedGenerateReqInput)塞进 forward_queue;
        #   2) 调 forward_step() 做一轮推理(prefill 或 decode ×10);
        #   3) 把这一轮攒下来的 out_pyobjs 返回给 Router.
        if self.tp_size != 1:
            # tp>1 时 recv_reqs 可能是 rpyc 的 netref, 要先 obtain 到本地.
            recv_reqs = obtain(recv_reqs)

        try:
            # Recv requests
            for recv_req in recv_reqs:
                if isinstance(recv_req, TokenizedGenerateReqInput):
                    self.handle_generate_request(recv_req)
                else:
                    raise ValueError(f"Invalid request: {recv_req}")

            # Forward
            self.forward_step()
        except Exception:
            logger.error("Exception in ModelRpcClient:\n" + get_exception_traceback())

        # Return results
        ret = self.out_pyobjs
        self.out_pyobjs = []
        return ret

    @torch.inference_mode()
    def forward_step(self):
        # 【连续批处理(continuous batching)的核心调度】
        # 每次被 Router 调用, 选择一种模式跑:
        #   A) 有新请求可以组 prefill batch → 跑 1 次 prefill, 然后并入 running_batch
        #   B) 没新请求但 running_batch 非空 → 连续跑 10 步 decode(摊薄 Python 开销)
        #   C) 啥都没有 → 只做一个 KV cache 容量自检
        new_batch = self.get_new_fill_batch()

        if new_batch is not None:
            # Run new fill batch
            self.forward_fill_batch(new_batch)

            if not new_batch.is_empty():
                if self.running_batch is None:
                    self.running_batch = new_batch
                else:
                    # 把新 prefill 完的请求并入正在 decode 的那批, 之后一起 decode
                    self.running_batch.merge(new_batch)
        else:
            # Run decode batch
            if self.running_batch is not None:
                # Run a few decode batches continuously for reducing overhead
                # 【吞吐量优化】 每次回 Python 层都有固定开销(kernel launch 排队等).
                # 这里 decode 阶段连跑 10 步, 中间不返回, 显著提升 throughput.
                # 代价: 新请求最多要等 10 个 decode step 才被看到.
                for _ in range(10):
                    self.forward_decode_batch(self.running_batch)

                    if self.running_batch.is_empty():
                        self.running_batch = None
                        break
            else:
                # check the available size
                # 空闲时做一次 KV cache 容量的完整性检查, 早期发现泄漏.
                available_size = (
                    self.token_to_kv_pool.available_size()
                    + self.tree_cache.evictable_size()
                )
                if available_size != self.max_total_num_token:
                    logger.warning(
                        "Warning: "
                        f"available_size={available_size}, max_total_num_token={self.max_total_num_token}\n"
                        "KV cache pool leak detected!"
                    )

        if self.running_batch is not None and self.tp_rank == 0:
            if self.decode_forward_ct >= 20:
                self.decode_forward_ct = 0
                num_used = self.max_total_num_token - (
                    self.token_to_kv_pool.available_size()
                    + self.tree_cache.evictable_size()
                )
                logger.info(
                    f"#running-req: {len(self.running_batch.reqs)}, "
                    f"#token: {num_used}, "
                    f"token usage: {num_used / self.max_total_num_token:.2f}, "
                    f"#queue-req: {len(self.forward_queue)}"
                )

    def handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
    ):
        # 把 TokenizedGenerateReqInput 转成内部 Req 对象, 放入 forward_queue 等 prefill.
        # 这里**只做入队**, 不启动推理, 推理由 forward_step 在后面统一调度.
        req = Req(recv_req.rid)
        req.input_ids = recv_req.input_ids
        req.pixel_values = recv_req.pixel_values
        if req.pixel_values is not None:
            # 多模态: 给图像占位符生成 pad token, 便于后面模型把 pixel_values 拼进去.
            pad_value = [
                (recv_req.image_hash) % self.model_config.vocab_size,
                (recv_req.image_hash >> 16) % self.model_config.vocab_size,
                (recv_req.image_hash >> 32) % self.model_config.vocab_size,
                (recv_req.image_hash >> 64) % self.model_config.vocab_size,
            ]
            req.input_ids, req.image_offset = self.model_runner.model.pad_input_ids(
                req.input_ids, pad_value
            )
        req.sampling_params = recv_req.sampling_params
        req.return_normalized_logprob = recv_req.return_normalized_logprob
        req.normalized_logprob_start_len = recv_req.normalized_logprob_start_len
        req.stream = recv_req.stream
        req.tokenizer = self.tokenizer

        # init the regex fsm
        if req.sampling_params.regex is not None:
            req.regex_fsm_state = 0
            req.regex_fsm = self.regex_fsm_cache.get_fsm(req.sampling_params.regex)

        # Truncate long prompts
        # 防御: 如果 prompt 超过模型 context 长度, 截断
        req.input_ids = req.input_ids[: self.model_config.context_len - 1]
        req.sampling_params.max_new_tokens = min(
            req.sampling_params.max_new_tokens,
            self.model_config.context_len - 1 - len(req.input_ids),
        )
        self.forward_queue.append(req)

    def get_new_fill_batch(self):
        if (
            self.running_batch is not None
            and len(self.running_batch.reqs) > self.max_num_running_seq
        ):
            return None

        for req in self.forward_queue:
            prefix_indices, last_node = self.tree_cache.match_prefix(req.input_ids)
            if req.return_normalized_logprob:
                prefix_indices = prefix_indices[: req.normalized_logprob_start_len]
            req.adjust_input_len = len(req.input_ids) - len(prefix_indices)
            req.prefix_indices = prefix_indices
            req.last_node = last_node

        # Get priority queue
        self.forward_queue = self.scheduler.get_priority_queue(self.forward_queue)

        # Add requests if there is available space
        can_run_list = []
        new_batch_total_tokens = 0
        new_batch_input_tokens = 0

        available_size = (
            self.token_to_kv_pool.available_size() + self.tree_cache.evictable_size()
        )
        new_ratio = self.scheduler.new_token_estimation_ratio()
        if self.running_batch:
            available_size -= sum(
                [
                    (r.max_new_tokens() - len(r.output_ids)) * new_ratio
                    for r in self.running_batch.reqs
                ]
            )

        for req in self.forward_queue:
            if req.return_normalized_logprob:
                # Need at least two tokens to compute normalized logprob
                if req.adjust_input_len < 2:
                    delta = 2 - req.adjust_input_len
                    req.adjust_input_len += delta
                    req.prefix_indices = req.prefix_indices[:-delta]
                    if req.image_offset is not None:
                        req.image_offset += delta
            if req.adjust_input_len == 0 and req.max_new_tokens() > 0:
                # Need at least one token to compute logits
                req.adjust_input_len = 1
                req.prefix_indices = req.prefix_indices[:-1]
                if req.image_offset is not None:
                    req.image_offset += 1

            if (
                req.adjust_input_len + req.max_new_tokens() + new_batch_total_tokens
                < available_size
                and req.adjust_input_len + new_batch_input_tokens
                < self.max_prefill_num_token
            ):
                delta = self.tree_cache.inc_ref_counter(req.last_node)
                available_size += delta

                if not (
                    req.adjust_input_len + req.max_new_tokens() + new_batch_total_tokens
                    < available_size
                ):
                    delta = self.tree_cache.dec_ref_counter(req.last_node)
                    available_size += delta
                else:
                    self.token_to_kv_pool.add_refs(req.prefix_indices)
                    can_run_list.append(req)
                    new_batch_total_tokens += (
                        req.adjust_input_len + req.max_new_tokens()
                    )
                    new_batch_input_tokens += req.adjust_input_len

        if len(can_run_list) == 0:
            return None

        if self.tp_rank == 0:
            logger.info(
                f"new fill batch. #seq: {len(can_run_list)}. "
                f"#cached_token: {sum(len(x.prefix_indices) for x in can_run_list)}. "
                f"#new_token: {new_batch_input_tokens}. "
                f"#remaining_req: {len(self.forward_queue) - len(can_run_list)}. "
                f"#running_req: {0 if self.running_batch is None else len(self.running_batch.reqs)}"
            )

        new_batch = Batch(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool,
            self.tree_cache,
        )
        self.forward_queue = [x for x in self.forward_queue if x not in can_run_list]
        return new_batch

    def forward_fill_batch(self, batch: Batch):
        # 【Prefill 阶段】对整批新请求的 prompt 一次性跑前向:
        #   - 计算整段 prompt 的 KV cache(注意力计算 ∝ seq_len²)
        #   - 从最后一个位置的 logits 采出每条的第一个输出 token.
        # Build batch tensors
        batch.init_extend_batch(self.model_config.vocab_size, self.int_token_logit_bias)
        if batch.extend_num_tokens != 0:
            # Forward
            logits, normalized_logprobs = self.model_runner.forward(
                batch, ForwardMode.EXTEND, batch.return_normalized_logprob
            )
            # print("extend logits", logits)
            if normalized_logprobs is not None:
                normalized_logprobs = normalized_logprobs.cpu().tolist()

            next_token_ids, next_token_probs = batch.sample(logits)
            next_token_ids = next_token_ids.cpu().tolist()
        else:
            # 极端情况: 整批的 prompt 都被前缀缓存命中, 没有新 token 要算, 直接填 EOS.
            next_token_ids = [self.tokenizer.eos_token_id] * len(batch.reqs)
            normalized_logprobs = None

        # Check finish condition
        reqs = batch.reqs
        for i in range(len(reqs)):
            reqs[i].output_ids = [next_token_ids[i]]
            reqs[i].check_finished()

            if normalized_logprobs is not None:
                reqs[i].normalized_logprob = normalized_logprobs[i]

        self.handle_finished_requests(batch)

    def forward_decode_batch(self, batch: Batch):
        # 【Decode 阶段】对 running_batch 里每条请求各推进 1 个 token.
        #   - 每条请求只算新 token 对历史的注意力(计算量 ∝ seq_len)
        #   - 采样出 next_token_ids, 检查是否命中 EOS / stop / max_new_tokens
        # Update batch tensors
        self.decode_forward_ct += 1
        batch.update_for_decode()

        # Forward
        logits = self.model_runner.forward(batch, ForwardMode.DECODE)
        next_token_ids, next_token_probs = batch.sample(logits)
        next_token_ids = next_token_ids.cpu().tolist()

        # Check finish condition
        reqs = batch.reqs
        for i in range(len(reqs)):
            reqs[i].output_ids.append(next_token_ids[i])
            reqs[i].check_finished()

        self.handle_finished_requests(batch)

    def handle_finished_requests(self, batch: Batch):
        # 扫一遍 batch, 挑出:
        #   - 完成的请求: 必须返回最终结果, 并释放其 KV cache 回池子(写回 RadixCache)
        #   - 流式请求: 每 stream_interval 步也要把当前片段推出去
        output_rids = []
        output_tokens = []
        output_hit_stop_str = []
        output_skip_special_tokens = []
        output_meta_info = []
        output_finished = []
        finished_indices = []
        unfinished_indices = []
        for i, req in enumerate(batch.reqs):
            if req.finished:
                finished_indices.append(i)
            else:
                unfinished_indices.append(i)

            if req.finished or (
                req.stream and self.decode_forward_ct % self.stream_interval == 0
            ):
                output_rids.append(req.rid)
                output_tokens.append(req.output_ids)
                output_hit_stop_str.append(req.hit_stop_str)
                output_skip_special_tokens.append(
                    req.sampling_params.skip_special_tokens
                )
                meta_info = {
                    "prompt_tokens": len(req.input_ids),
                    "completion_tokens": len(req.output_ids),
                }
                if req.return_normalized_logprob:
                    meta_info["normalized_logprob"] = req.normalized_logprob
                output_meta_info.append(meta_info)
                output_finished.append(req.finished)

        # Send to detokenizer
        # 注意这里是"存到 self.out_pyobjs", 真正 send 是由 RouterManager.loop_for_forward
        # 在拿到 step() 返回值之后做的.
        if output_rids:
            self.out_pyobjs.append(
                BatchTokenIDOut(
                    output_rids,
                    output_tokens,
                    output_hit_stop_str,
                    output_skip_special_tokens,
                    output_meta_info,
                    output_finished,
                )
            )

        # Remove finished reqs
        if finished_indices:
            # Update radix cache
            # 把已完成请求的 (prompt + output) 写回 RadixCache, 供后续新请求前缀复用.
            req_pool_indices_cpu = batch.req_pool_indices.cpu().tolist()
            for i in finished_indices:
                req = batch.reqs[i]
                req_pool_idx = req_pool_indices_cpu[i]
                token_ids = tuple(req.input_ids + req.output_ids)
                seq_len = len(token_ids) - 1
                indices = self.req_to_token_pool.req_to_token[req_pool_idx, :seq_len]
                prefix_len = self.tree_cache.insert(
                    token_ids[:seq_len], indices.clone()
                )

                # 释放该请求占用的 KV slot 回池子
                self.token_to_kv_pool.free(indices[:prefix_len])
                self.req_to_token_pool.free(req_pool_idx)
                self.tree_cache.dec_ref_counter(req.last_node)

            # Update batch tensors
            if unfinished_indices:
                # 把 batch 里只保留还没完成的那些请求(继续 decode)
                batch.filter_batch(unfinished_indices)
            else:
                batch.reqs = []


class ModelRpcClient:
    # 【对 Router 屏蔽"单卡/多卡"差异的门面】
    # Router 只知道 self.step(batch), 调一下就行, 不关心底下是不是 RPyC.

    def __init__(self, server_args: ServerArgs, port_args: PortArgs):
        tp_size = server_args.tp_size

        if tp_size == 1:
            # ===== 单卡: 直接持有 ModelRpcServer 实例, 无 RPC 开销 =====
            # server中init_model
            self.model_server = ModelRpcServer()
            self.model_server.exposed_init_model(0, server_args, port_args)

            # 把同步的 exposed_step 包成 async 函数, 让 Router 可以 `await` 它.
            # 注意: 这里包出来的 async 函数**不会真正异步**, 它就是同步执行完再返回.
            # (这也是 loop_for_forward 里 await step 不让出事件循环的原因)
            def async_wrap(f):
                async def _func(*args, **kwargs):
                    return f(*args, **kwargs)

                return _func

            self.step = async_wrap(self.model_server.exposed_step)
        else:
            # ===== 多卡: 为每个 rank 启动一个独立子进程, 通过 RPyC 调用 =====
            with ThreadPoolExecutor(tp_size) as executor:
                # Launch model processes
                # 并行启动 tp_size 个 model 子进程, 每个监听一个 RPyC 端口
                rets = executor.map(start_model_process, port_args.model_rpc_ports)
                self.model_servers = [x[0] for x in rets]
                self.procs = [x[1] for x in rets]

                # Init model
                # 并行在每个 rank 上 init_model(加载权重 + NCCL)
                def init_model(i):
                    return self.model_servers[i].init_model(i, server_args, port_args)

                rets = [obtain(x) for x in executor.map(init_model, range(tp_size))]

            # Wrap functions
            # 把每个 rank 的 step 转成 rpyc.async_, 然后 gather 等所有 rank 完成,
            # 取 rank 0 的结果作为最终返回(所有 rank 产出的是同一份数据).
            def async_wrap(func_name):
                fs = [rpyc.async_(getattr(m, func_name)) for m in self.model_servers]

                async def _func(*args, **kwargs):
                    tasks = [f(*args, **kwargs) for f in fs]
                    await asyncio.gather(*[asyncio.to_thread(t.wait) for t in tasks])
                    return obtain(tasks[0].value)

                return _func

            self.step = async_wrap("step")


def start_model_process(port):
    # 【tp>1 专用】在子进程里起一个 RPyC ThreadedServer, 让 ModelRpcClient
    # 可以通过网络调用到 exposed_init_model / exposed_step.
    def _init_service(port):
        t = ThreadedServer(
            ModelRpcServer(),
            port=port,
            protocol_config={"allow_pickle": True, "sync_request_timeout": 600},
        )
        t.start()

    proc = multiprocessing.Process(target=_init_service, args=(port,))
    proc.start()
    time.sleep(1)

    # 重试连接, 最多 20 次, 每次间隔 1s. RPyC 服务启动需要一点时间.
    repeat_count = 0
    while repeat_count < 20:
        try:
            con = rpyc.connect(
                "localhost",
                port,
                config={"allow_pickle": True, "sync_request_timeout": 600},
            )
            break
        except ConnectionRefusedError:
            time.sleep(1)
        repeat_count += 1
    if repeat_count == 20:
        raise RuntimeError("init rpc env error!")

    assert proc.is_alive()
    return con.root, proc
