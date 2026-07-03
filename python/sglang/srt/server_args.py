"""
===============================================================================
【教学要点】ServerArgs / PortArgs — 服务启动时的“配置中枢”

这份文件不参与推理计算，但它决定了整套 runtime 如何被拼起来：

  命令行参数
      │
      ▼
  ServerArgs.from_cli_args()
      │
      ├─ model_path / tokenizer_path：决定加载哪套模型和 tokenizer
      ├─ host / port：决定 FastAPI 对外监听地址
      ├─ tp_size / nccl_port / model_rpc_ports：决定张量并行进程拓扑
      ├─ mem_fraction_static：决定 GPU 上预留给权重 + KV cache 池的比例
      └─ schedule_heuristic：决定 Router 里新请求的排队策略

  launch_server()
      │
      └─ PortArgs：把一组临时端口分配给 Tokenizer / Router / Detokenizer /
                  NCCL / 每个 ModelRpc rank，供各进程用 ZMQ 或 NCCL 互联。

新手阅读建议：先看字段含义，再回到 `server.py::launch_server()` 对照这些字段
分别在哪里被消费。
===============================================================================
"""

import argparse
import dataclasses
from typing import List, Optional


@dataclasses.dataclass
class ServerArgs:
    """服务级配置：从 CLI 解析后，贯穿主进程和所有子进程。"""

    # 模型与 tokenizer。默认 tokenizer_path 跟 model_path 相同，兼容 HF 常见目录结构。
    model_path: str
    tokenizer_path: Optional[str] = None

    # 对外 HTTP 服务地址；内部进程通信端口不在这里写死，而是在 launch_server 里动态分配。
    host: str = "127.0.0.1"
    port: int = 30000

    # 权重 / tokenizer / trust_remote_code 控制 HuggingFace 加载行为。
    load_format: str = "auto"
    tokenizer_mode: str = "auto"
    trust_remote_code: bool = True

    # GPU 内存与并行配置。mem_fraction_static 影响 KV cache 池能预分配多大。
    mem_fraction_static: Optional[float] = None
    tp_size: int = 1

    # 运行模式与调度策略。model_mode 可关闭 cache 或启用特定后端；schedule_heuristic 控制排队优先级。
    model_mode: List[str] = ()
    schedule_heuristic: str = "lpm"
    random_seed: int = 42
    log_level: str = "info"

    def __post_init__(self):
        # 【默认值规整】dataclass 构造完成后补齐依赖其他字段才能确定的默认值。
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path
        if self.mem_fraction_static is None:
            # TP 多卡时通信和中间 buffer 更复杂，默认少占一点静态显存，给运行时留余量。
            if self.tp_size > 1:
                self.mem_fraction_static = 0.8
            else:
                self.mem_fraction_static = 0.9

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        # 【CLI 注册入口】这里只负责声明命令行参数；真正变成 dataclass 字段，
        # 发生在 from_cli_args()。字段名要和 ServerArgs 的属性名保持一致。
        parser.add_argument(
            "--model-path",
            type=str,
            help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
            required=True,
        )
        parser.add_argument(
            "--tokenizer-path",
            type=str,
            default=ServerArgs.tokenizer_path,
            help="The path of the tokenizer.",
        )
        parser.add_argument("--host", type=str, default=ServerArgs.host)
        parser.add_argument("--port", type=int, default=ServerArgs.port)
        parser.add_argument(
            "--load-format",
            type=str,
            default=ServerArgs.load_format,
            choices=["auto", "pt", "safetensors", "npcache", "dummy"],
            help="The format of the model weights to load. "
            '"auto" will try to load the weights in the safetensors format '
            "and fall back to the pytorch bin format if safetensors format "
            "is not available. "
            '"pt" will load the weights in the pytorch bin format. '
            '"safetensors" will load the weights in the safetensors format. '
            '"npcache" will load the weights in pytorch format and store '
            "a numpy cache to speed up the loading. "
            '"dummy" will initialize the weights with random values, '
            "which is mainly for profiling.",
        )
        parser.add_argument(
            "--tokenizer-mode",
            type=str,
            default=ServerArgs.tokenizer_mode,
            choices=["auto", "slow"],
            help="Tokenizer mode. 'auto' will use the fast "
            "tokenizer if available, and 'slow' will "
            "always use the slow tokenizer.",
        )
        parser.add_argument(
            "--trust-remote-code",
            action="store_true",
            help="Whether or not to allow for custom models defined on the Hub in their own modeling files.",
        )
        parser.add_argument(
            "--mem-fraction-static",
            type=float,
            default=ServerArgs.mem_fraction_static,
            help="The fraction of the memory used for static allocation (model weights and KV cache memory pool)",
        )
        parser.add_argument(
            "--tp-size",
            type=int,
            default=ServerArgs.tp_size,
            help="Tensor parallelism degree.",
        )
        parser.add_argument(
            "--model-mode",
            type=str,
            default=[],
            nargs="+",
            choices=["flashinfer", "no-cache"],
            help="Model mode: [flashinfer, no-cache]",
        )
        parser.add_argument(
            "--schedule-heuristic",
            type=str,
            default=ServerArgs.schedule_heuristic,
            help="Schudule mode: [lpm, weight, random, fcfs]",
        )
        parser.add_argument(
            "--random-seed",
            type=int,
            default=ServerArgs.random_seed,
            help="Random seed.",
        )
        parser.add_argument(
            "--log-level",
            type=str,
            default=ServerArgs.log_level,
            help="Log level",
        )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        # 【CLI → dataclass】只抽取 ServerArgs 声明过的字段，避免 argparse 里混入
        # 其他参数时污染服务配置。
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        return cls(**{attr: getattr(args, attr) for attr in attrs})


@dataclasses.dataclass
class PortArgs:
    """内部通信端口集合，由 launch_server 动态分配后传给各个进程。"""

    tokenizer_port: int  # Detokenizer → TokenizerManager 的字符串结果通道
    router_port: int  # TokenizerManager → Router 的 token 化请求通道
    detokenizer_port: int  # Router → Detokenizer 的 token id 输出通道
    nccl_port: int  # TP 多卡时 NCCL 初始化通信端口
    model_rpc_ports: List[int]  # TP 多卡时每个 ModelRpc rank 的 RPC 端口
