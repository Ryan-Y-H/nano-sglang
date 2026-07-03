"""
===============================================================================
【教学要点】memory_pool — 推理时两类核心显存池

Serving 框架不能每个请求都临时 cuda malloc/free，否则吞吐会被内存分配拖垮。
本文件把运行时显存提前切成可复用的“槽位”：

  ReqToTokenPool
      请求维度的映射表：req_pool_index → 这个请求当前占用的 token slot 列表。
      它回答的是：“某个请求的第 i 个 token 对应 TokenToKVPool 的哪个位置？”

  TokenToKVPool
      真正存放每层 key/value cache 的大池子。
      它回答的是：“某个 token slot 的 K/V 张量存在哪里，以及引用计数是多少？”

二者配合后，Router 调度层只需要搬 int32 索引，不需要频繁移动真实 KV 张量。
===============================================================================
"""

import logging

import torch

logger = logging.getLogger(__name__)


class ReqToTokenPool:
    """请求到 token slot 的映射池：为每个正在运行的请求分配一个 req_pool_index。"""

    def __init__(self, size, max_context_len):
        # mem_state=True 表示这个请求槽位空闲；False 表示已被某个请求占用。
        self.mem_state = torch.ones((size,), dtype=torch.bool, device="cuda")
        self.can_use_mem_size = size

        # req_to_token[req_pool_index, token_offset] = token_to_kv_pool 中的 token slot。
        # 这张表让 attention 能根据请求维度快速找到历史 KV cache 的真实位置。
        self.req_to_token = torch.empty(
            (size, max_context_len), dtype=torch.int32, device="cuda"
        )

    def alloc(self, need_size):
        # 一次为 need_size 个新请求分配请求槽位；返回的是 req_pool_indices。
        if need_size > self.can_use_mem_size:
            return None

        available_indices = torch.nonzero(self.mem_state)
        if available_indices.numel() == 0:
            return None
        select_index = available_indices.squeeze(1)[:need_size]
        if select_index.numel() == 0:
            return None
        self.mem_state[select_index] = 0
        self.can_use_mem_size -= need_size
        return select_index.to(torch.int32)

    def free(self, free_index):
        if isinstance(free_index, (int,)):
            # Clamp individual integer indices
            free_index = max(0, min(free_index, len(self.mem_state) - 1))
            self.can_use_mem_size += 1
        else:
            if len(free_index) == 0:
                return
            # Clamp tensor indices to prevent out of bounds access
            free_index = torch.clamp(free_index, 0, len(self.mem_state) - 1)
            self.can_use_mem_size += free_index.shape[0]
        self.mem_state[free_index] = 1

        # if self.can_use_mem_size == len(self.mem_state):
        #     print(f"ReqToTokenPool: freed all. size = {self.can_use_mem_size}.")


class TokenToKVPool:
    """token slot 到真实 KV cache 张量的池子，带引用计数以支持前缀复用。"""

    def __init__(self, size, dtype, head_num, head_dim, layer_num):
        # mem_state 是引用计数：0 表示空闲；>0 表示被运行请求或 RadixCache 前缀引用。
        self.mem_state = torch.zeros((size,), dtype=torch.int16, device="cuda")
        self.alloc_ct = 0

        # 每一层一块大 KV 张量：[token_slot, key/value, head_num, head_dim]。
        # forward 时不会搬动 KV 本体，只把 token slot 索引写进 metadata。
        self.kv_data = [
            torch.empty((size, 2, head_num, head_dim), dtype=dtype, device="cuda")
            for _ in range(layer_num)
        ]

    def get_key_buffer(self, layer_id):
        return self.kv_data[layer_id][:, 0]

    def get_value_buffer(self, layer_id):
        return self.kv_data[layer_id][:, 1]

    def get_kv_data_flashinfer(self, layer_id):
        """Get kv_data in 5D format for flashinfer: [num_pages, 2, 1, num_kv_heads, head_dim] for NHD layout (page_size=1)"""
        kv_data = self.kv_data[layer_id]
        size, _, head_num, head_dim = kv_data.shape
        # Reshape to [size, 2, 1, head_num, head_dim] for NHD layout
        # Add page_size dimension (size=1) at position 2
        return kv_data.view(size, 2, head_num, head_dim).unsqueeze(2)

    def alloc(self, need_size):
        # 分配任意 need_size 个空闲 token slot，适合 prefill/decode 的普通 KV 写入。
        available_indices = torch.nonzero(self.mem_state == 0)
        if available_indices.numel() == 0:
            return None
        select_index = available_indices.squeeze(1)[:need_size]
        if select_index.numel() < need_size:
            return None

        self.add_refs(select_index)
        return select_index.to(torch.int32)

    def alloc_contiguous(self, need_size):
        # 尝试分配连续 token slot，给需要连续 KV 地址的后端或优化路径使用。
        available_indices = torch.nonzero(self.mem_state == 0)
        if available_indices.numel() == 0:
            return None
        empty_index = available_indices.squeeze(1)[:need_size]
        if empty_index.numel() < need_size:
            return None
        empty_size = len(empty_index)
        loc_sum = (
            empty_index[need_size - 1 :] - empty_index[: empty_size - (need_size - 1)]
        )
        can_used_loc = empty_index[: empty_size - (need_size - 1)][
            loc_sum == need_size - 1
        ]
        if can_used_loc.shape[0] == 0:
            return None

        start_loc = can_used_loc[0].item()
        select_index = torch.arange(start_loc, start_loc + need_size, device="cuda")
        self.add_refs(select_index)
        return select_index.to(torch.int32), start_loc, start_loc + need_size

    def free(self, free_index):
        return self.decrease_refs(free_index)

    def available_size(self):
        return torch.sum(self.mem_state == 0).item()

    def add_refs(self, token_index: torch.Tensor):
        if len(token_index) == 0:
            return
        # Clamp indices to prevent out of bounds access
        token_index = torch.clamp(token_index, 0, len(self.mem_state) - 1)
        self.alloc_ct += len(token_index)
        self.mem_state[token_index] += 1

    def decrease_refs(self, token_index: torch.Tensor):
        if len(token_index) == 0:
            return 0
        # Clamp indices to prevent out of bounds access
        token_index = torch.clamp(token_index, 0, len(self.mem_state) - 1)
        self.alloc_ct -= len(token_index)
        self.mem_state[token_index] -= 1

        num_freed = torch.sum(self.mem_state[token_index] == 0)

        # if self.alloc_ct == 0:
        #     print(f"TokenToKVPool: freed all. size = {len(self.mem_state)}.")

        return num_freed
