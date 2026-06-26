# =============================================================================
# 【教学入口】nano-sglang 的 CLI 启动脚本
#
# 用法: python -m sglang.launch_server --model-path <path> [--tp-size N ...]
#
# 新手阅读路径建议:
#   1) 本文件: 只做命令行参数解析, 真正的"编排"在 srt/server.py::launch_server
#   2) srt/server.py: 启动 TokenizerManager(主进程)、Router 子进程、Detokenizer 子进程
#   3) srt/managers/tokenizer_manager.py: 主进程内的请求入口/结果回收协程
#   4) srt/managers/router/manager.py + model_rpc.py: Router 子进程 + 模型推理主循环
#   5) srt/managers/detokenizer_manager.py: Detokenize 子进程
#
# 配套阅读: docs/tutorial_data_flow.md (面向新手的数据流教学文档)
# =============================================================================
import argparse

from sglang.srt.server import ServerArgs, launch_server

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 把 ServerArgs 的所有字段注册为 --xxx 形式的 CLI 参数 (见 srt/server_args.py)
    ServerArgs.add_cli_args(parser) # 参数处理
    args = parser.parse_args()
    # 从 argparse.Namespace 还原成 ServerArgs dataclass, 方便后续按字段访问
    server_args = ServerArgs.from_cli_args(args)

    # 进入真正的启动编排(详见 srt/server.py)
    launch_server(server_args)
