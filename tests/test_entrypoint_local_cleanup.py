# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path


RELAX_DIR = Path(__file__).resolve().parents[1]
ENTRYPOINT_DIR = RELAX_DIR / "scripts" / "entrypoint"


def test_entrypoint_scripts_do_not_kill_all_python_processes():
    forbidden_patterns = (
        "pkill -9 python",
        "pkill python",
        "killall python",
        "killall -9 python",
    )

    for script_path in ENTRYPOINT_DIR.glob("*.sh"):
        content = script_path.read_text()
        for pattern in forbidden_patterns:
            assert pattern not in content, f"{pattern!r} found in {script_path.relative_to(RELAX_DIR)}"
