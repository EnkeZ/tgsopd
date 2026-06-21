# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path


RELAX_DIR = Path(__file__).resolve().parents[1]
ENTRYPOINT_DIR = RELAX_DIR / "scripts" / "entrypoint"


def test_tgsopd_stale_cleanup_does_not_kill_all_sglang_processes_by_name():
    content = (ENTRYPOINT_DIR / "cleanup_tgsopd_stale.sh").read_text()

    assert "pkill -9 sglang" not in content


def test_tgsopd_teacher_cleanup_targets_teacher_port_and_skips_foreign_processes():
    content = (ENTRYPOINT_DIR / "cleanup_tgsopd_stale.sh").read_text()

    assert 'pkill -9 -f "sglang.launch_server.*${port}"' in content
    assert 'pkill -9 -f "sglang.launch_server.*--port[[:space:]]*${port}"' in content
    assert "跳过非 SGLang 进程" in content
