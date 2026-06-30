# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD CLI arguments。

由 :func:`relax.utils.arguments.add_slime_arguments` 调用，把 TGSOPD 相关 参数注册到主
argparse parser。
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
        help=("启用 TGSOPD：学生 rollout 时被教师 top-K mask（互斥于普通 OPD 的事后 HTTP 教师打分模式）。"),
    )
    group.add_argument(
        "--tgsopd-mode",
        type=str,
        choices=("legacy-zmq",),
        default="legacy-zmq",
        help="TGSOPD implementation mode. Only legacy-zmq is kept in this tree.",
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
        "--tgsopd-zmq-draft-verify",
        action="store_true",
        help="Enable legacy-ZMQ outer-http multi-token draft/verify custom generation.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-mode",
        type=str,
        choices=("outer-http",),
        default="outer-http",
        help="ZMQ draft/verify implementation mode. Only outer-http is kept.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-len",
        type=int,
        default=32,
        help="Draft length for legacy-ZMQ outer-http draft/verify mode.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-adaptive-min-len",
        type=int,
        default=24,
        help="Minimum adaptive draft length for outer-http ZMQ draft/verify.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-adaptive-max-len",
        type=int,
        default=48,
        help="Maximum adaptive draft length for outer-http ZMQ draft/verify.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-adaptive-step",
        type=int,
        default=4,
        help="Adaptive draft length adjustment step for outer-http ZMQ draft/verify.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-adaptive-policy",
        type=str,
        choices=("accept_ratio", "accepted_per_call", "latency_aware", "cost_aware"),
        default="accept_ratio",
        help="Adaptive draft length policy for outer-http ZMQ draft/verify.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-target-accepted-per-call",
        type=int,
        default=28,
        help="Target accepted tokens per student HTTP call for accepted_per_call/latency_aware adaptive draft policy.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-latency-backoff-ms",
        type=float,
        default=800.0,
        help="Do not increase draft length when adaptive student HTTP latency exceeds this hard backoff ms.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-target-latency-ms",
        type=float,
        default=0.0,
        help="Soft per-chunk student HTTP latency target for latency_aware adaptive draft policy; 0 disables it.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-attribution",
        action="store_true",
        help="Opt-in: log student confidence/risk attribution metrics for ZMQ draft/verify chunks.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-scheduler",
        type=str,
        choices=("off", "cap", "two_speed"),
        default="off",
        help="Opt-in risk-aware scheduler mode for ZMQ draft/verify chunks.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-low-conf-threshold",
        type=float,
        default=-5.0,
        help="Logprob threshold used to count low-confidence student draft tokens for risk scheduling.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-tail-tokens",
        type=int,
        default=8,
        help="Number of trailing student draft tokens used for tail confidence risk metrics.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-red-cap",
        type=int,
        default=28,
        help="Maximum next draft length when risk scheduler classifies a chunk as red.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-yellow-cap",
        type=int,
        default=40,
        help="Maximum next draft length when risk scheduler classifies a chunk as yellow.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-aware-scheduler",
        action="store_true",
        help="Enable tail-aware scheduling on top of ZMQ draft/verify risk scheduling.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-watch-chunks",
        type=int,
        default=48,
        help="Chunk threshold for tail-aware watch state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-chunks",
        type=int,
        default=64,
        help="Chunk threshold for tail-aware tail state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-severe-chunks",
        type=int,
        default=80,
        help="Chunk threshold for tail-aware severe state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-small-prefetch",
        type=int,
        default=12,
        help="Bounded draft length used for red/recovery tail prefetch.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-medium-prefetch",
        type=int,
        default=32,
        help="Bounded draft length used for yellow/watch tail prefetch.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-fast-draft",
        type=int,
        default=64,
        help="Minimum draft target for good-accept tail responses.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-teacher-url",
        type=str,
        default="http://127.0.0.1:30010",
        help="Teacher SGLang base URL for legacy-ZMQ outer-http draft/verify mode.",
    )
    group.add_argument(
        "--tgsopd-paired-scheduler",
        action="store_true",
        help=(
            "Opt-in: enable paired-decode scheduler control-plane preview for TGSOPD. "
            "This currently only affects probe metadata and future dispatch plumbing."
        ),
    )
    group.add_argument(
        "--tgsopd-paired-backend-function-path",
        type=str,
        default=None,
        help=(
            "Optional Python function path for experimental TGSOPD paired-decode scheduler execution backend. "
            "The function receives (args, sample, sampling_params, evaluation=...) and returns a Sample."
        ),
    )
    group.add_argument(
        "--tgsopd-paired-student-worker-url",
        type=str,
        default=None,
        help=(
            "Optional direct student SGLang worker base URL for experimental paired strict stateful backend. "
            "Used by relax.algorithms.tgsopd.paired_decode_stateful_backend.generate_paired_decode_stateful_tgsopd."
        ),
    )
    group.add_argument(
        "--tgsopd-native-chunk-paired",
        action="store_true",
        help="Opt-in: enable experimental native chunk paired-decode control-plane plumbing for TGSOPD.",
    )
    group.add_argument(
        "--tgsopd-native-chunk-student-session",
        type=str,
        choices=("off", "stateful", "sglang-native"),
        default="off",
        help="Student session mode for experimental native chunk paired-decode.",
    )
    group.add_argument(
        "--tgsopd-native-chunk-session-fallback",
        type=str,
        choices=("stateless", "fail-fast"),
        default="stateless",
        help="Fallback policy when experimental native chunk student session setup fails.",
    )
    group.add_argument(
        "--tgsopd-native-chunk-reset-on-reject",
        action="store_true",
        help="Opt-in: reset the experimental native chunk student session after rejected chunks.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-direct-worker",
        action="store_true",
        help=(
            "Opt-in: send legacy-ZMQ outer-http student draft /generate requests directly to a sticky "
            "rollout SGLang worker discovered from the router, bypassing one router hop. Falls back to "
            "router /generate on discovery or request failure."
        ),
    )
    group.add_argument(
        "--tgsopd-zmq-draft-stateful-session",
        action="store_true",
        help=(
            "Opt-in: use the SGLang TGSOPD Phase 1 stateful session API for student draft calls "
            "after probing a sticky direct worker. Falls back to stateless direct-worker /generate on any failure."
        ),
    )
    group.add_argument(
        "--tgsopd-zmq-draft-coalesce-lane-key",
        type=str,
        choices=("routing", "url"),
        default="routing",
        help=(
            "Lane key used by the optional student draft coalescer. "
            "'routing' keeps the existing per routing-key isolation; 'url' batches ready chunks by "
            "student /generate URL, which enables per-direct-worker ready-queue micro-batching."
        ),
    )
    group.add_argument(
        "--tgsopd-zmq-draft-one-step-prefetch",
        action="store_true",
        help="Opt-in: prefetch the next student draft after a full-accept chunk in legacy-ZMQ outer-http mode.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-prefetch-full-accept-streak",
        type=int,
        default=2,
        help="Minimum previous full-accept chunk streak required before one-step prefetch is submitted.",
    )
    return parser
