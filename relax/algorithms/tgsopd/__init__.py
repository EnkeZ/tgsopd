# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD ── Teacher Guided Sample On-Policy Distillation.

核心机制：学生 rollout 时，每一步采样前用教师当前 step 的 top-K 候选 mask
学生 logits（强制学生只在教师 top-K 内采样）；教师 rollout 用 ``forced_sample``
保证两侧 KV cache 严格对齐。

子模块：

- :mod:`~relax.algorithms.tgsopd.channel` ── 通信通道抽象 + 消息编解码
- :mod:`~relax.algorithms.tgsopd.coordinator` ── ZMQ ROUTER 协调器（Ray actor）
- :mod:`~relax.algorithms.tgsopd.student_logit_processor` ── 学生侧
  SGLang ``CustomLogitProcessor``（Step 2 提供）
- :mod:`~relax.algorithms.tgsopd.teacher_logit_processor` ── 教师侧
  SGLang ``CustomLogitProcessor``（Step 2 提供）
- :mod:`~relax.algorithms.tgsopd.teacher_rollout_component` ── 教师 Rollout
  Ray Serve deployment（Step 4 提供）

参考设计文档：``/loukang_data/opd/OPD/RELAX_TGSOPD_DESIGN.md``
"""

from relax.algorithms.tgsopd.channel import (  # noqa: F401
    MSG_ABORT,
    MSG_BYE,
    MSG_EOS,
    MSG_FORCED,
    MSG_HELLO,
    MSG_STUDENT_STEP,
    MSG_TEACHER_STEP,
    MSG_TOP_K,
    NO_LAST_TOK,
    StudentChannel,
    TeacherChannel,
    TopKPayload,
)
from relax.algorithms.tgsopd.coordinator import (  # noqa: F401
    TGSOPDCoordinator,
    spawn_coordinator_ray,
)


__all__ = [
    # 通信通道
    "StudentChannel",
    "TeacherChannel",
    "TopKPayload",
    # 协调器
    "TGSOPDCoordinator",
    "spawn_coordinator_ray",
    # 消息常量
    "MSG_HELLO",
    "MSG_BYE",
    "MSG_STUDENT_STEP",
    "MSG_TEACHER_STEP",
    "MSG_TOP_K",
    "MSG_FORCED",
    "MSG_EOS",
    "MSG_ABORT",
    "NO_LAST_TOK",
]
