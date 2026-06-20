# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path


RUN_SCRIPT = Path(__file__).parents[3] / "examples" / "tgsopd" / "run-qwen3-1p7B-tgsopd-sglang.sh"
SMOKE_PRESET = Path(__file__).parents[3] / "examples" / "tgsopd" / "smoke_preset.sh"


def _legacy_coordinator_branch(text: str) -> str:
    start = text.index('if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_COORDINATOR" ]; then')
    end = text.index("# Step 2: 启动教师 SGLang", start)
    return text[start:end]


def _legacy_teacher_branch(text: str) -> str:
    start = text.index('if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_TEACHER" ]')
    end = text.index("ZMQ draft teacher verifier", start)
    return text[start:end]


def _draft_verify_args_branch(text: str) -> str:
    start = text.index('if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then')
    end = text.index("if [ -z", start)
    return text[start:end]


def test_zmq_draft_teacher_verifier_auto_launch_is_legacy_only():
    text = RUN_SCRIPT.read_text()
    marker = "relax.algorithms.tgsopd.zmq_draft_teacher_verify"
    marker_index = text.index(marker)
    guard_window = text[max(0, marker_index - 500) : marker_index]

    assert '[ "${TGSOPD_MODE}" = "legacy-zmq" ]' in guard_window
    assert '[ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]' in guard_window
    assert '[ -z "${SKIP_AUTO_TEACHER:-}" ]' in guard_window


def test_zmq_draft_teacher_verifier_auto_launch_cleans_stale_verifiers_first():
    text = RUN_SCRIPT.read_text()
    marker = "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.zmq_draft_teacher_verify"
    marker_index = text.index(marker)
    launch_block = text[max(0, marker_index - 900) : marker_index]

    assert "pkill -9 -f 'relax.algorithms.tgsopd.zmq_draft_teacher_verify'" in launch_block
    assert launch_block.index("pkill -9 -f 'relax.algorithms.tgsopd.zmq_draft_teacher_verify'") < marker_index


def test_legacy_zmq_auto_launch_restarts_stale_coordinator():
    text = RUN_SCRIPT.read_text()
    branch = _legacy_coordinator_branch(text)

    assert "TGSOPD coordinator already running" not in branch
    assert '_relax_cleanup_force_free_port "${TGSOPD_COORD_PORT}"' in branch
    assert 'nohup /usr/bin/python3 "${RELAX_DIR}/examples/tgsopd/start_coordinator.py"' in branch


def test_legacy_zmq_coordinator_binds_all_interfaces_and_advertises_reachable_endpoint():
    text = RUN_SCRIPT.read_text()
    setup_start = text.index('TGSOPD_COORD_PORT="${TGSOPD_COORD_PORT:-29555}"')
    setup_end = text.index("TGSOPD_STEP_TIMEOUT_MS=", setup_start)
    setup = text[setup_start:setup_end]
    branch = _legacy_coordinator_branch(text)

    assert 'TGSOPD_COORD_BIND_ENDPOINT="${TGSOPD_COORD_BIND_ENDPOINT:-tcp://0.0.0.0:${TGSOPD_COORD_PORT}}"' in setup
    assert 'TGSOPD_COORD_ADVERTISE_HOST="${TGSOPD_COORD_ADVERTISE_HOST:-${MASTER_ADDR:-127.0.0.1}}"' in setup
    assert (
        'TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:-tcp://${TGSOPD_COORD_ADVERTISE_HOST}:${TGSOPD_COORD_PORT}}"'
        in setup
    )
    assert '--endpoint "${TGSOPD_COORD_BIND_ENDPOINT}"' in branch
    assert '--tgsopd-coord-endpoint "${TGSOPD_COORD_ENDPOINT}"' in text


def test_legacy_zmq_auto_launch_restarts_stale_teacher_server():
    text = RUN_SCRIPT.read_text()
    branch = _legacy_teacher_branch(text)

    assert "teacher SGLang server already running" not in branch
    assert '_relax_cleanup_force_free_teacher_port "${TEACHER_PORT}"' in branch
    assert "nohup /usr/bin/python3 -m sglang.launch_server" in branch


def test_zmq_draft_verify_fails_fast_outside_legacy_zmq_mode():
    text = RUN_SCRIPT.read_text()
    args_marker = 'if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then'
    args_index = text.index(args_marker)
    guard_window = text[max(0, args_index - 700) : args_index]

    assert "TGSOPD_ZMQ_DRAFT_VERIFY=1 requires TGSOPD_MODE=legacy-zmq" in guard_window
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ] && [ "${TGSOPD_MODE}" != "legacy-zmq" ]; then' in guard_window
    assert "exit 1" in guard_window

    text = SMOKE_PRESET.read_text()
    marker = 'elif [ "${_smoke_profile}" = "benchmark" ]; then'
    start = text.index(marker)
    end = text.index("export SWANLAB_RUN_SUFFIX", start)
    benchmark = text[start:end]

    assert "TGSOPD_ZMQ_DRAFT_VERIFY" not in benchmark
    assert "TGSOPD_ZMQ_DRAFT_MODE" not in benchmark
    assert "TGSOPD_ZMQ_DRAFT_LEN" not in benchmark


def test_benchmark_profile_uses_four_gpu_topology_for_legacy_and_outer_http_comparison():
    text = SMOKE_PRESET.read_text()
    marker = 'elif [ "${_smoke_profile}" = "benchmark" ]; then'
    start = text.index(marker)
    end = text.index("export SWANLAB_RUN_SUFFIX", start)
    benchmark = text[start:end]

    assert "export NUM_GPUS=4" in benchmark
    assert "export STUDENT_GPUS=3" in benchmark
    assert "export TEACHER_GPU_ID=3" in benchmark
    assert "export MINI_BATCH_SIZE=6" in benchmark
    assert "export GLOBAL_BATCH_SIZE=6" in benchmark
    assert "export NUM_ROLLOUT=6" in benchmark


def test_legacy_zmq_draft_verify_outer_http_uses_rollout_router_only():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert 'TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"' in branch
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_MODE}" != "outer-http" ]; then' in branch
    assert "is no longer supported; expected outer-http" in branch
    assert (
        'CUSTOM_GENERATE_FUNCTION_PATH="relax.algorithms.tgsopd.zmq_draft_verify_generate.generate_zmq_draft_verify_tgsopd"'
        in branch
    )
    assert "legacy-zmq draft-verify topology" in branch
    assert "outer-http uses rollout SGLang router /generate" in branch
    assert "zmq_draft_" + "student" + "_loop_generate" not in text
    assert "student" + "-loop" not in text


def test_legacy_zmq_draft_verify_defaults_to_consistent_hashing_router_policy():
    text = RUN_SCRIPT.read_text()
    marker = 'SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"'
    start = text.index(marker)
    end = text.index("CUSTOM_GENERATE_ARGS=()", start)
    branch = text[start:end]

    assert marker in branch
    assert '--sglang-router-policy "${SGLANG_ROUTER_POLICY}"' in branch


def test_teacher_sglang_pythonpath_is_isolated_from_ray_runtime():
    text = RUN_SCRIPT.read_text()
    source_marker = 'source "${RELAX_DIR}/scripts/entrypoint/local.sh"'
    source_index = text.index(source_marker)
    pre_source = text[:source_index]

    assert 'TEACHER_SGLANG_PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:-}"' in pre_source
    assert '_relax_filter_pythonpath_entry "/workspace/sglang-tgsopd/python"' in pre_source
    assert '_relax_filter_pythonpath_entry "${TEACHER_SGLANG_PYTHONPATH}"' in pre_source

    teacher_marker = "nohup /usr/bin/python3 -m sglang.launch_server"
    teacher_index = text.index(teacher_marker)
    teacher_launch_env = text[max(0, teacher_index - 500) : teacher_index]
    assert (
        'PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:+${TEACHER_SGLANG_PYTHONPATH}:}${PYTHONPATH:-}"' in teacher_launch_env
    )

    verifier_marker = "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.zmq_draft_teacher_verify"
    verifier_index = text.index(verifier_marker)
    verifier_launch_env = text[max(0, verifier_index - 200) : verifier_index]
    assert "${TEACHER_SGLANG_PYTHONPATH}" not in verifier_launch_env


def test_zmq_draft_teacher_verifier_supports_optional_ids_only_consistency_check():
    text = RUN_SCRIPT.read_text()
    marker = "TGSOPD_ZMQ_DRAFT_IDS_ONLY_CONSISTENCY_CHECK"
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS=()" in text
    assert f'[ "${{{marker}:-0}}" = "1" ]' in text
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--ids-only-consistency-check)" in text
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}" = "1" ]; then' in text
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--disable-ids-only)" in text
    assert '"${TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS[@]}"' in text
