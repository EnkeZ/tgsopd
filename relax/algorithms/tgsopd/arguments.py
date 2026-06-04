# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD CLI arguments。

由 :func:`relax.utils.arguments.add_slime_arguments` 调用，把 TGSOPD 相关
参数注册到主 argparse parser。
"""

from __future__ import annotations

import argparse


def add_tgsopd_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """注册 TGSOPD 相关 CLI 参数。

    用法::

        from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments
        parser = add_tgsopd_arguments(parser)
    """
    group = parser.add_argument_group("TGSOPD: Teacher Guided Sample OPD")
    group.add_argument(
        "--use-tgsopd",
        action="store_true",
        help=(
            "启用 TGSOPD：学生 rollout 时被教师 top-K mask（互斥于普通 OPD 的"
            "事后 HTTP 教师打分模式）。"
        ),
    )
    group.add_argument(
        "--tgsopd-mode",
        type=str,
        choices=("legacy-zmq", "native-sglang"),
        default="legacy-zmq",
        help=(
            "TGSOPD implementation mode. 'legacy-zmq' keeps the current coordinator + "
            "custom logit processor path. 'native-sglang' sends a native TGSOPD payload "
            "to an SGLang checkout that implements the fast path."
        ),
    )
    group.add_argument(
        "--tgsopd-top-k",
        type=int,
        default=32,
        help="教师 top-K 候选集大小（学生采样空间）。",
    )
    group.add_argument(
        "--tgsopd-coord-endpoint",
        type=str,
        default=None,
        help=(
            "ZMQ ROUTER endpoint。默认 ``tcp://127.0.0.1:29555``（或环境变量 "
            "TGSOPD_COORD_ENDPOINT / TGSOPD_COORD_PORT）。"
            "跨节点请用 ``tcp://<coord_host>:<port>``。"
        ),
    )
    group.add_argument(
        "--tgsopd-step-timeout-ms",
        type=int,
        default=5000,
        help="单步 ZMQ 同步超时（毫秒）。超时则 notify EOS 并兜底只允许 EOS。",
    )
    group.add_argument(
        "--tgsopd-teacher-drain-timeout-s",
        type=float,
        default=60.0,
        help="学生 generate 完成后等待教师 fanout 收尾的最长时间（秒）。",
    )
    group.add_argument(
        "--tgsopd-teacher-temperature",
        type=float,
        default=1.0,
        help="教师 logits 温度缩放（影响 top-K log_probs 的尺度）。",
    )
    group.add_argument(
        "--tgsopd-coord-poll-timeout-ms",
        type=int,
        default=50,
        help="协调器 ROUTER socket 的 poll 超时。越小越响应，但 CPU 占用更高。",
    )
    group.add_argument(
        "--tgsopd-coord-request-timeout-s",
        type=float,
        default=600.0,
        help="协调器对单个 request 的 stale GC 超时（秒）。",
    )
    group.add_argument(
        "--tgsopd-teacher-load",
        type=str,
        default=None,
        help=(
            "教师模型 HF 路径，供 TeacherRollout component 使用（Step 4.5 托管模式）。"
            "缺省时复用 ``--opd-teacher-load``。"
        ),
    )
    group.add_argument(
        "--tgsopd-teacher-router-url",
        type=str,
        default=None,
        help=(
            "教师 SGLang router 的 base URL（如 ``http://127.0.0.1:30010``）。"
            "用户脚本独立启动教师 SGLang server 时配置；学生 Rollout 会向此 URL "
            "并发 fanout 一份相同 prompt 的 generate 请求。"
            "缺省时不启用 fanout（适用于只有协调器 + 单侧 LP 调试场景）。"
        ),
    )
    group.add_argument(
        "--tgsopd-native-mem-fraction-static",
        type=float,
        default=0.20,
        help="native-sglang Engine smoke path static memory fraction for both teacher and student engines.",
    )
    group.add_argument(
        "--tgsopd-native-attention-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path attention backend; use triton first to avoid FlashInfer issues.",
    )
    group.add_argument(
        "--tgsopd-native-sampling-backend",
        type=str,
        default="pytorch",
        help="native-sglang Engine smoke path sampling backend.",
    )
    group.add_argument(
        "--tgsopd-native-moe-runner-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path MoE runner backend.",
    )
    group.add_argument(
        "--tgsopd-native-fp8-gemm-runner-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path FP8 GEMM runner backend.",
    )
    group.add_argument(
        "--tgsopd-native-max-total-tokens",
        type=int,
        default=2048,
        help="native-sglang Engine smoke path max_total_tokens for both teacher and student engines.",
    )
    group.add_argument(
        "--tgsopd-native-teacher-gpu-id",
        type=int,
        default=0,
        help="GPU device id for the native-sglang teacher engine.  Same as student by default (shared GPU).",
    )
    group.add_argument(
        "--tgsopd-native-student-gpu-id",
        type=int,
        default=0,
        help="GPU device id for the native-sglang student engine.  Same as teacher by default (shared GPU).",
    )
    group.add_argument(
        "--tgsopd-native-decode-mode",
        type=str,
        choices=("strict", "student-draft-replay"),
        default="strict",
        help=(
            "native-sglang decode mode. 'strict' keeps per-token paired decode. "
            "'student-draft-replay' lets the student draft multiple tokens and verifies "
            "them with one teacher forced-replay prefill/scoring request."
        ),
    )
    group.add_argument(
        "--tgsopd-native-student-draft-len",
        type=int,
        default=4,
        help="Number of candidate tokens drafted by the student per teacher forced-replay verification chunk.",
    )
    return parser
