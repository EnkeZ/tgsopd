#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""独立启动 TGSOPD 协调器（ZMQ ROUTER）。

由用户脚本在训练 / 教师 SGLang server 启动**之前**先跑此进程：

::

    /usr/bin/python3 examples/tgsopd/start_coordinator.py \\
        --endpoint ipc:///tmp/tgsopd_${SLURM_JOB_ID:-local}.sock

或：

::

    /usr/bin/python3 examples/tgsopd/start_coordinator.py \\
        --endpoint tcp://0.0.0.0:5555 \\
        --request-timeout-s 600

进程会前台阻塞，便于查看日志；Ctrl+C 优雅退出。
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time


logging.basicConfig(
    level=os.environ.get("TGSOPD_LOG_LEVEL", "INFO"),
    format="[%(asctime)s %(levelname)s %(name)s] %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="TGSOPD coordinator (standalone)")
    parser.add_argument(
        "--endpoint",
        type=str,
        required=True,
        help="ZMQ ROUTER endpoint，如 ipc:///tmp/tgsopd.sock 或 tcp://0.0.0.0:5555",
    )
    parser.add_argument("--poll-timeout-ms", type=int, default=50)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    args = parser.parse_args()

    from relax.algorithms.tgsopd.coordinator import TGSOPDCoordinator

    coord = TGSOPDCoordinator(
        endpoint=args.endpoint,
        poll_timeout_ms=args.poll_timeout_ms,
        request_timeout_s=args.request_timeout_s,
    )
    coord.start()
    print(f"[start_coordinator] TGSOPD coordinator running at {args.endpoint}")
    print("[start_coordinator] Ctrl+C to stop.")

    stop = {"flag": False}

    def _handle_sig(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    last_stats_print = time.time()
    try:
        while not stop["flag"]:
            time.sleep(0.5)
            now = time.time()
            if now - last_stats_print >= 5.0:
                stats = coord.stats()
                print(
                    f"[start_coordinator] stats: paired_steps={stats['paired_steps']} "
                    f"aborts={stats['aborts']} active_requests={stats['active_requests']} "
                    f"pending_teacher_draft_pulls={stats['pending_teacher_draft_pulls']} "
                    f"pending_student_drafts={stats['pending_student_drafts']} "
                    f"inflight_student_drafts={stats['inflight_student_drafts']} "
                    f"pending_teacher_drafts={stats['pending_teacher_drafts']} "
                    f"pending_draft_order={stats['pending_draft_order']} "
                    f"workers={list(stats['workers'].keys())}"
                )
                last_stats_print = now
    finally:
        print("[start_coordinator] stopping coordinator...")
        coord.stop()
        print("[start_coordinator] final stats:", coord.stats())
        sys.exit(0)


if __name__ == "__main__":
    main()
