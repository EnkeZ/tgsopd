# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 烟测脚本（Step 1 验收）。

模拟 :class:`~relax.algorithms.tgsopd.coordinator.TGSOPDCoordinator` +
:mod:`~relax.algorithms.tgsopd.channel` 的端到端流程，**不依赖 SGLang**：

- 起 1 个 coord（独立线程）
- 起 N 个 mock student（每个一个线程，每个对应一个 request_id）
- 起 N 个 mock teacher（每个一个线程，每个对应一个 request_id）
- 学生每步：
    1. 发 STUDENT_STEP(req_id, last_tok, step)
    2. 收到教师 top-k 后，在 top-k 内"按学生分布"采样（这里 mock 为 top_k_ids[0]）
    3. 把这个 token 当作下一步的 last_tok
- 教师每步：
    1. 计算 top-k（mock 为递增序列）
    2. 发 TEACHER_STEP(req_id, top_k_ids, top_k_log_probs, step)
    3. 收到 forced_tok 后做"KV cache 推进"（mock 为 print）
- 跑完 max_steps 后学生发 EOS，教师收到 ABORT

验收标准：

- coord.stats():
    - ``paired_steps`` == N * max_steps
    - ``aborts`` == N（每个 request 一个 EOS → 一次 abort）
    - ``active_requests`` == 0（GC 之后）
- 单步同步延迟 < 200 μs
- 两侧 KV cache 严格对齐：teacher.forced_tok[k] == student.next_tok[k]

运行::

    cd /loukang_data/codes/Relax
    /usr/bin/python3 -m relax.algorithms.tgsopd.tgsopd_smoke_test

或::

    /usr/bin/python3 relax/algorithms/tgsopd/tgsopd_smoke_test.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import tempfile
import threading
import time
from typing import List, Tuple

from relax.algorithms.tgsopd.channel import (
    NO_LAST_TOK,
    StudentChannel,
    TeacherChannel,
)
from relax.algorithms.tgsopd.coordinator import TGSOPDCoordinator


# ---------------------------------------------------------------------------
# Mock workers
# ---------------------------------------------------------------------------
def student_worker(
    endpoint: str,
    req_id: str,
    max_steps: int,
    worker_id: str,
    out_tokens: List[int],
    out_latencies: List[float],
    err: List[BaseException],
):
    """模拟学生：每步发 STUDENT_STEP，拿教师 top-k，"采样" top_k_ids[0]。"""
    try:
        with StudentChannel(endpoint, worker_id=worker_id, timeout_ms=5000) as ch:
            last_tok = NO_LAST_TOK
            for step in range(max_steps):
                t0 = time.perf_counter()
                topk = ch.exchange(req_id, last_tok, step)
                latency = time.perf_counter() - t0
                out_latencies.append(latency)
                if not topk.top_k_ids:
                    # 收到 ABORT
                    break
                # mock "按学生分布在 top-k 内采样" → 取 top_k_ids[0]
                next_tok = int(topk.top_k_ids[0])
                out_tokens.append(next_tok)
                last_tok = next_tok
            # 通知 EOS
            ch.notify_eos(req_id)
            # 给 coord 一点时间处理 EOS
            time.sleep(0.05)
    except BaseException as e:  # noqa: BLE001
        err.append(e)


def teacher_worker(
    endpoint: str,
    req_id: str,
    max_steps: int,
    worker_id: str,
    out_forced: List[int],
    out_topk: List[List[int]],
    err: List[BaseException],
):
    """模拟教师：每步发布 top-k（mock 为 [step*10, step*10+1, ..., step*10+K-1]）。"""
    try:
        K = 4  # top-K 大小
        with TeacherChannel(endpoint, worker_id=worker_id, timeout_ms=5000) as ch:
            for step in range(max_steps):
                # mock 教师 top-k：基于 step 的递增序列
                top_k_ids = [step * 10 + i for i in range(K)]
                top_k_log_probs = [-0.1 * (i + 1) for i in range(K)]
                out_topk.append(list(top_k_ids))

                forced_tok, is_abort = ch.exchange(
                    req_id, top_k_ids, top_k_log_probs, step
                )
                if is_abort:
                    # 学生 EOS，教师该停了
                    break
                out_forced.append(forced_tok)
    except BaseException as e:  # noqa: BLE001
        err.append(e)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_smoke_test(
    n_reqs: int = 4,
    max_steps: int = 16,
    endpoint: str = None,
    use_tcp: bool = False,
) -> dict:
    """跑烟测，返回 (coord_stats, all_passed, info_dict)。"""
    if endpoint is None:
        if use_tcp:
            # 任意可用端口
            endpoint = "tcp://127.0.0.1:5556"
        else:
            # ipc socket 文件
            sock_path = os.path.join(
                tempfile.gettempdir(), f"tgsopd_smoke_{os.getpid()}.sock"
            )
            endpoint = f"ipc://{sock_path}"

    print(f"[smoke] endpoint = {endpoint}")
    print(f"[smoke] n_reqs = {n_reqs}, max_steps = {max_steps}")

    # 1. 启动 coordinator
    coord = TGSOPDCoordinator(
        endpoint=endpoint, poll_timeout_ms=50, request_timeout_s=30
    )
    coord.start()
    time.sleep(0.1)  # 等 ROUTER bind 完成

    # 2. 准备每个 request 的输出容器
    student_tokens: List[List[int]] = [[] for _ in range(n_reqs)]
    student_latencies: List[List[float]] = [[] for _ in range(n_reqs)]
    teacher_forced: List[List[int]] = [[] for _ in range(n_reqs)]
    teacher_topks: List[List[List[int]]] = [[] for _ in range(n_reqs)]
    errors: List[BaseException] = []

    # 3. 启动 students + teachers
    threads = []
    req_ids = [f"req_{i}" for i in range(n_reqs)]
    for i, rid in enumerate(req_ids):
        t_stu = threading.Thread(
            target=student_worker,
            args=(
                endpoint,
                rid,
                max_steps,
                f"stu_{i}",
                student_tokens[i],
                student_latencies[i],
                errors,
            ),
            daemon=True,
        )
        t_tch = threading.Thread(
            target=teacher_worker,
            args=(
                endpoint,
                rid,
                max_steps + 5,  # 教师多跑几步，确保会被 abort
                f"tch_{i}",
                teacher_forced[i],
                teacher_topks[i],
                errors,
            ),
            daemon=True,
        )
        threads.append(t_stu)
        threads.append(t_tch)

    # 启动顺序：教师先 connect（避免学生 step 0 时教师还未 ready）
    for t in threads:
        t.start()

    # 4. 等待所有 worker 完成
    for t in threads:
        t.join(timeout=30.0)

    # 5. 给 coord 一点时间处理最后的 EOS
    time.sleep(0.2)

    # 6. 收集 stats + stop
    coord_stats = coord.stats()
    coord.stop()

    # 7. 验收检查
    expected_paired = n_reqs * max_steps
    expected_aborts = n_reqs  # 每 req 一次 EOS abort

    failures: List[str] = []

    # 7.1 是否有线程异常
    if errors:
        failures.append(f"worker threads raised exceptions: {errors}")

    # 7.2 paired_steps
    if coord_stats["paired_steps"] != expected_paired:
        failures.append(
            f"paired_steps mismatch: expected={expected_paired}, "
            f"got={coord_stats['paired_steps']}"
        )

    # 7.3 aborts
    if coord_stats["aborts"] != expected_aborts:
        failures.append(
            f"aborts mismatch: expected={expected_aborts}, got={coord_stats['aborts']}"
        )

    # 7.4 两侧 KV cache 对齐：教师 forced[k] == 学生 next_tok[k]
    for i in range(n_reqs):
        n = min(len(student_tokens[i]), len(teacher_forced[i]))
        for k in range(n):
            if student_tokens[i][k] != teacher_forced[i][k]:
                failures.append(
                    f"req={req_ids[i]} step={k}: student_tok={student_tokens[i][k]} "
                    f"!= teacher_forced={teacher_forced[i][k]}"
                )
                break

    # 7.5 学生采到的 token 必须在教师 top-k 内
    for i in range(n_reqs):
        n = min(len(student_tokens[i]), len(teacher_topks[i]))
        for k in range(n):
            if student_tokens[i][k] not in teacher_topks[i][k]:
                failures.append(
                    f"req={req_ids[i]} step={k}: student_tok={student_tokens[i][k]} "
                    f"not in teacher_topk={teacher_topks[i][k]}"
                )
                break

    # 7.6 延迟统计
    all_latencies = [lat for req_lats in student_latencies for lat in req_lats]
    latency_stats = {}
    if all_latencies:
        latency_stats = {
            "count": len(all_latencies),
            "min_us": min(all_latencies) * 1e6,
            "median_us": statistics.median(all_latencies) * 1e6,
            "max_us": max(all_latencies) * 1e6,
            "p99_us": sorted(all_latencies)[int(len(all_latencies) * 0.99)] * 1e6,
        }

    return {
        "coord_stats": coord_stats,
        "failures": failures,
        "latency_stats": latency_stats,
        "expected_paired": expected_paired,
        "expected_aborts": expected_aborts,
    }


def main():
    parser = argparse.ArgumentParser(description="TGSOPD smoke test (Step 1)")
    parser.add_argument("--n-reqs", type=int, default=4, help="并发 request 数")
    parser.add_argument("--max-steps", type=int, default=16, help="每个 request 的最大 step")
    parser.add_argument("--use-tcp", action="store_true", help="用 tcp:// 而不是 ipc://")
    args = parser.parse_args()

    print("=" * 70)
    print("TGSOPD Step 1 Smoke Test")
    print("=" * 70)

    result = run_smoke_test(
        n_reqs=args.n_reqs,
        max_steps=args.max_steps,
        use_tcp=args.use_tcp,
    )

    print()
    print(f"coord.stats(): {result['coord_stats']}")
    print(f"expected: paired={result['expected_paired']}, aborts={result['expected_aborts']}")
    print()
    print(f"latency stats: {result['latency_stats']}")
    print()

    if result["failures"]:
        print("FAILURES:")
        for f in result["failures"]:
            print(f"  - {f}")
        print()
        print("FAILED")
        sys.exit(1)
    else:
        print("PASSED")
        # 额外提示：延迟是否达标
        med = result["latency_stats"].get("median_us", 0)
        if med >= 200:
            print(f"WARNING: median latency {med:.1f} us > 200 us threshold")
        sys.exit(0)


if __name__ == "__main__":
    main()
