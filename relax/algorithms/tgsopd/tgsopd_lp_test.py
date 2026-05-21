# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD LogitsProcessor 单元测试（Step 2 验收）。

不依赖真 SGLang server，通过 mock :class:`Req` 和直接调 LP 类，验证：

1. ``TGSOPDStudentLogitProcessor.to_str() / from_str()`` dill 序列化往返
2. ``__call__`` 接口对 logits 做正确的 top-K mask
3. 与真协调器联动：学生 + 教师 LP 在同一进程交替调用 ``__call__``，
   两侧 ZMQ 通道走通，且学生最终采到的 token ∈ 教师 top-K

运行::

    cd /loukang_data/codes/Relax
    /usr/bin/python3 -m relax.algorithms.tgsopd.tgsopd_lp_test
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import List

import torch

from relax.algorithms.tgsopd.coordinator import TGSOPDCoordinator


# ---------------------------------------------------------------------------
# Mock SGLang Req
# ---------------------------------------------------------------------------
@dataclass
class _MockReq:
    """模拟 sglang.srt.managers.schedule_batch.Req，仅暴露 LP 用到的字段。"""

    output_ids: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Test 1: dill 序列化往返
# ---------------------------------------------------------------------------
def test_dill_roundtrip():
    print("\n[test 1] dill 序列化 / 反序列化往返")
    # 注意：from_str 会尝试 import sglang.srt.sampling.custom_logit_processor，
    # 在 SGLang 安装的环境下才能跑（用户的 relax 镜像里有）。
    from relax.algorithms.tgsopd.student_logit_processor import (
        TGSOPDStudentLogitProcessor,
    )
    from relax.algorithms.tgsopd.teacher_logit_processor import (
        TGSOPDTeacherLogitProcessor,
    )
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

    # 学生
    s_str = TGSOPDStudentLogitProcessor.to_str()
    assert isinstance(s_str, str) and len(s_str) > 100
    s_proc = CustomLogitProcessor.from_str(s_str)
    assert isinstance(s_proc, TGSOPDStudentLogitProcessor)
    print(f"  student: to_str len={len(s_str)}, from_str OK")

    # 教师
    t_str = TGSOPDTeacherLogitProcessor.to_str()
    assert isinstance(t_str, str) and len(t_str) > 100
    t_proc = CustomLogitProcessor.from_str(t_str)
    assert isinstance(t_proc, TGSOPDTeacherLogitProcessor)
    print(f"  teacher: to_str len={len(t_str)}, from_str OK")


# ---------------------------------------------------------------------------
# Test 2: end-to-end LP with real coordinator (mock SGLang Req)
# ---------------------------------------------------------------------------
def test_lp_with_real_coord():
    print("\n[test 2] LP + 真协调器：4 个 request、16 steps、双侧 LP 交替调用")

    endpoint = f"ipc://{tempfile.gettempdir()}/tgsopd_lp_test_{os.getpid()}.sock"
    os.environ["TGSOPD_COORD_ENDPOINT"] = endpoint

    coord = TGSOPDCoordinator(endpoint=endpoint, poll_timeout_ms=20, request_timeout_s=30)
    coord.start()
    time.sleep(0.1)

    # 重新 import LP 类（这次 _channel 会用新 endpoint）
    # 因为是类属性 lazy init，需要把上一次 test 的 channel 清掉
    from relax.algorithms.tgsopd.student_logit_processor import (
        TGSOPDStudentLogitProcessor,
    )
    from relax.algorithms.tgsopd.teacher_logit_processor import (
        TGSOPDTeacherLogitProcessor,
    )

    # 清掉之前的 channel（test 之间隔离）
    TGSOPDStudentLogitProcessor._channel = None
    TGSOPDTeacherLogitProcessor._channel = None

    VOCAB = 1000
    K = 4
    N_REQS = 4
    MAX_STEPS = 16

    # 每个 req 各有一个 _MockReq 对象，output_ids 在每步后被推进
    student_reqs = [_MockReq() for _ in range(N_REQS)]
    teacher_reqs = [_MockReq() for _ in range(N_REQS)]

    # 学生 / 教师 LP 共享同一个类，但用不同的实例
    student_lp = TGSOPDStudentLogitProcessor()
    teacher_lp = TGSOPDTeacherLogitProcessor()

    student_tokens: List[List[int]] = [[] for _ in range(N_REQS)]
    teacher_forced: List[List[int]] = [[] for _ in range(N_REQS)]
    teacher_topks: List[List[List[int]]] = [[] for _ in range(N_REQS)]

    # 模拟 SGLang sampler：教师/学生**各跑一个线程**，每步交替触发 LP
    errors: List[BaseException] = []

    def teacher_thread():
        """模拟教师 SGLang sampler 子进程。每步对 (B=N_REQS, V) 的 logits 调一次 LP。"""
        try:
            for step in range(MAX_STEPS + 3):  # 多跑几步，看是否会被 abort
                # mock 教师 logits：基于 step 的固定模式
                # 给每个 req 一个不同的高 top-K：req i 的 top-K id = [step*100 + i*10 + 0..K-1]
                logits = torch.full((N_REQS, VOCAB), -1.0)
                for i in range(N_REQS):
                    for k in range(K):
                        tok = (step * 100 + i * 10 + k) % VOCAB
                        logits[i, tok] = 10.0 - k  # 让 top-K 按 k 顺序排列

                custom_param_list = [
                    {
                        "tgsopd_req_id": f"req_{i}",
                        "tgsopd_top_k": K,
                        "tgsopd_teacher_temperature": 1.0,
                        "eos_token_id": 0,
                        "__req__": teacher_reqs[i],
                    }
                    for i in range(N_REQS)
                ]

                logits_out = teacher_lp(logits, custom_param_list)

                # 模拟 SGLang sampler：sample argmax（因为 teacher 是 forced）
                sampled = logits_out.argmax(dim=-1).tolist()

                # 记录每步的 top-K（在 LP 调用前就能算出来，用于验证学生采的 token 在 top-K 内）
                step_topks = [
                    sorted([(step * 100 + i * 10 + k) % VOCAB for k in range(K)])
                    for i in range(N_REQS)
                ]

                # 区分两种情况：
                # - forced (logits 只有一个 0 + 其他 -inf 但是 0 != EOS=0 的情况) → 真对齐
                # - ABORT (logits 只有 EOS=0 的一行) → 学生已 EOS，本步不算"对齐"
                # 简单判断：如果 forced tok == EOS=0 且该 step 教师 top-K 不含 0，则是 abort
                req_aborted = False
                for i in range(N_REQS):
                    tok = int(sampled[i])
                    # ABORT 时教师的 top-K bias 不应该正好命中 EOS=0
                    is_abort_eos = (tok == 0) and (0 not in step_topks[i])
                    if is_abort_eos:
                        req_aborted = True
                        continue  # 不记录被 abort 的 forced
                    teacher_forced[i].append(tok)
                    teacher_topks[i].append(step_topks[i])
                    teacher_reqs[i].output_ids.append(tok)
                if req_aborted:
                    # 一旦遇到 ABORT，教师可以提前结束（其他 req 也应该差不多在 abort）
                    break
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def student_thread():
        """模拟学生 SGLang sampler 子进程。每步对 (B=N_REQS, V) 的 logits 调一次 LP。"""
        try:
            for step in range(MAX_STEPS):
                # mock 学生 logits：全 0（让 mask 后由我们决定下一个 token）
                logits = torch.zeros((N_REQS, VOCAB))
                # 给某些位置加一点 bias 让 argmax 落在 top-K 内的 "第二个" 而不是第一个
                # 不影响测试，只是验证学生不是简单返回原 logits
                for i in range(N_REQS):
                    logits[i, (step * 100 + i * 10 + 1) % VOCAB] = 0.5  # bias 到 top-K 第二位

                custom_param_list = [
                    {
                        "tgsopd_req_id": f"req_{i}",
                        "eos_token_id": 0,
                        "__req__": student_reqs[i],
                    }
                    for i in range(N_REQS)
                ]

                logits_out = student_lp(logits, custom_param_list)

                # 模拟 SGLang sampler：argmax
                sampled = logits_out.argmax(dim=-1).tolist()

                for i in range(N_REQS):
                    if logits_out[i].max().item() == float("-inf"):
                        break
                    student_tokens[i].append(int(sampled[i]))
                    student_reqs[i].output_ids.append(int(sampled[i]))

            # 通知所有 req EOS
            for i in range(N_REQS):
                if TGSOPDStudentLogitProcessor._channel is not None:
                    TGSOPDStudentLogitProcessor._channel.notify_eos(f"req_{i}")
            time.sleep(0.1)  # 给 coord 时间处理 EOS
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    # 教师线程先起（让它先 connect coord，避免学生第 0 步 timeout）
    t_tch = threading.Thread(target=teacher_thread, daemon=True)
    t_stu = threading.Thread(target=student_thread, daemon=True)
    t_tch.start()
    time.sleep(0.05)
    t_stu.start()

    t_stu.join(timeout=30)
    t_tch.join(timeout=30)
    time.sleep(0.2)

    coord_stats = coord.stats()
    coord.stop()

    # 关闭 channel
    if TGSOPDStudentLogitProcessor._channel is not None:
        TGSOPDStudentLogitProcessor._channel.close()
        TGSOPDStudentLogitProcessor._channel = None
    if TGSOPDTeacherLogitProcessor._channel is not None:
        TGSOPDTeacherLogitProcessor._channel.close()
        TGSOPDTeacherLogitProcessor._channel = None

    # 验收
    failures: List[str] = []

    if errors:
        failures.append(f"threads raised: {errors}")

    expected_paired = N_REQS * MAX_STEPS
    if coord_stats["paired_steps"] != expected_paired:
        failures.append(
            f"paired_steps: expected={expected_paired}, got={coord_stats['paired_steps']}"
        )

    # 两侧 KV cache 对齐：教师 step=k 的 forced == 学生 step=k 采到的 token
    # 注意：教师的最后一步会因为学生 EOS 被 abort，所以只能对齐 MAX_STEPS-1 步
    expected_aligned = MAX_STEPS - 1
    for i in range(N_REQS):
        n = min(len(student_tokens[i]), len(teacher_forced[i]))
        if n < expected_aligned:
            failures.append(
                f"req_{i}: only {n} steps aligned (expected at least {expected_aligned})"
            )
        for k in range(n):
            if student_tokens[i][k] != teacher_forced[i][k]:
                failures.append(
                    f"req_{i} step {k}: student_tok={student_tokens[i][k]} != "
                    f"teacher_forced={teacher_forced[i][k]}"
                )
                break

    # 学生采到的 token 100% ∈ 教师 top-K
    for i in range(N_REQS):
        n = min(len(student_tokens[i]), len(teacher_topks[i]))
        for k in range(n):
            if student_tokens[i][k] not in teacher_topks[i][k]:
                failures.append(
                    f"req_{i} step {k}: student_tok={student_tokens[i][k]} "
                    f"not in teacher_topk={teacher_topks[i][k]}"
                )
                break

    print(f"  coord.stats(): {coord_stats}")
    print(f"  student tokens (req_0, first 5 steps): {student_tokens[0][:5]}")
    print(f"  teacher forced (req_0, first 5 steps): {teacher_forced[0][:5]}")
    print(f"  teacher top-K  (req_0, first 5 steps): {teacher_topks[0][:5]}")

    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return False
    print("  OK: KV cache 严格对齐 + 学生采样 100% 在教师 top-K 内")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("TGSOPD Step 2 LP Smoke Test")
    print("=" * 70)

    all_ok = True

    # Test 1: dill 序列化
    try:
        test_dill_roundtrip()
        print("  PASSED")
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_ok = False

    # Test 2: LP + 真协调器
    try:
        ok = test_lp_with_real_coord()
        all_ok = all_ok and ok
        print("  PASSED" if ok else "  FAILED")
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_ok = False

    print()
    print("=" * 70)
    print("OVERALL PASSED" if all_ok else "OVERALL FAILED")
    print("=" * 70)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
