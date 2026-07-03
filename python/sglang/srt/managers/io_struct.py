"""
===============================================================================
【教学要点】io_struct — 各进程之间传递的“消息协议”

nano-sglang 的主链路不是函数一层层直接调用，而是多个进程通过 ZMQ 传 Python
对象。这个文件里的 dataclass 就是这些对象的结构约定：

  HTTP JSON
      │ FastAPI 反序列化
      ▼
  GenerateReqInput                 客户端原始请求(text / image / sampling_params)
      │ TokenizerManager tokenize
      ▼
  TokenizedGenerateReqInput        发给 Router 的 token 化请求(input_ids / pixel_values)
      │ ModelRpcServer forward
      ▼
  BatchTokenIDOut                  Router 输出的 token id 批次
      │ DetokenizerManager decode
      ▼
  BatchStrOut                      返回主进程的字符串结果，用 rid 唤醒等待的 HTTP 协程

阅读这份文件时，重点不是字段类型本身，而是看懂每个结构位于
“HTTP → Tokenizer → Router → Detokenizer → HTTP”链路的哪一段。
===============================================================================
"""

import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from sglang.srt.sampling_params import SamplingParams


@dataclass
class GenerateReqInput:
    """HTTP 层收到的原始生成请求，支持单条请求和批量请求两种形态。"""

    # text 是主字段：str 表示单请求，List[str] 表示批量非流式请求。
    text: Union[List[str], str]
    image_data: Optional[Union[List[str], str]] = None
    sampling_params: Union[List[Dict], Dict] = None

    # rid 是跨进程追踪请求的唯一 ID；如果客户端不传，post_init 会自动生成。
    rid: Optional[Union[List[str], str]] = None
    return_normalized_logprob: Optional[Union[List[bool], bool]] = None
    normalized_logprob_start_len: Optional[Union[List[int], int]] = None
    stream: bool = False

    def post_init(self):
        # 【输入规整】FastAPI 只负责把 JSON 填进 dataclass，不会自动补业务默认值。
        # 所以 /generate 一进来就会调用这里，把单请求和批量请求都规整成后续代码
        # 容易处理的形态。
        is_single = isinstance(self.text, str)

        if is_single:
            # 单请求保持标量字段，TokenizerManager.generate_request 直接按一个 rid 处理。
            if self.sampling_params is None:
                self.sampling_params = {}
            if self.rid is None:
                self.rid = uuid.uuid4().hex
            if self.return_normalized_logprob is None:
                self.return_normalized_logprob = False
            if self.normalized_logprob_start_len is None:
                self.normalized_logprob_start_len = 0
        else:
            # 批量请求要求每个可变字段都扩展成等长 list，后面按下标逐条发给 Router。
            num = len(self.text)

            if self.image_data is None:
                self.image_data = [None] * num
            elif not isinstance(self.image_data, list):
                self.image_data = [self.image_data] * num

            if self.sampling_params is None:
                self.sampling_params = [{}] * num
            elif not isinstance(self.sampling_params, list):
                self.sampling_params = [self.sampling_params] * num

            if self.rid is None:
                self.rid = [uuid.uuid4().hex for _ in range(num)]
            else:
                assert isinstance(self.rid, list)

            if self.return_normalized_logprob is None:
                self.return_normalized_logprob = [False] * num
            elif not isinstance(self.return_normalized_logprob, list):
                self.return_normalized_logprob = [self.return_normalized_logprob] * num

            if self.normalized_logprob_start_len is None:
                self.normalized_logprob_start_len = [0] * num
            elif not isinstance(self.normalized_logprob_start_len, list):
                self.normalized_logprob_start_len = [
                    self.normalized_logprob_start_len
                ] * num


@dataclass
class TokenizedGenerateReqInput:
    """TokenizerManager 发给 Router 的请求，已经把文本转成模型可处理的 token。"""

    rid: str
    input_ids: List[int]
    pixel_values: List[float]
    image_hash: int
    sampling_params: SamplingParams
    return_normalized_logprob: bool
    normalized_logprob_start_len: int
    stream: bool


@dataclass
class BatchTokenIDOut:
    """Router 发给 Detokenizer 的批量 token 输出。"""

    # rids 和 output_tokens 一一对应；Detokenizer 解码后仍靠 rid 找回原 HTTP 协程。
    rids: List[str]
    output_tokens: List[List[int]]
    hit_stop_str: List[Optional[str]]
    skip_special_tokens: List[bool]
    meta_info: List[Dict]
    finished: List[bool]


@dataclass
class BatchStrOut:
    """Detokenizer 发回 TokenizerManager 的批量字符串输出。"""

    rids: List[str]
    output_str: List[str]
    meta_info: List[Dict]
    finished: List[bool]
