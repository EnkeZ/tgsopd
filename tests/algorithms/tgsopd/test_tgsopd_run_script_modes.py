# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path


RUN_SCRIPT = Path(__file__).parents[3] / "examples" / "tgsopd" / "run-qwen3-1p7B-tgsopd-sglang.sh"
SMOKE_PRESET = Path(__file__).parents[3] / "examples" / "tgsopd" / "smoke_preset.sh"
START_ALL = Path(__file__).parents[3] / "examples" / "tgsopd" / "start_all.sh"
README = Path(__file__).parents[3] / "examples" / "tgsopd" / "README.md"
LOCAL_ENTRYPOINT = Path(__file__).parents[3] / "scripts" / "entrypoint" / "local.sh"


def _legacy_coordinator_branch(text: str) -> str:
    start = text.index('if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_COORDINATOR" ]; then')
    end = text.index("# Step 2: 启动教师 SGLang", start)
    return text[start:end]


def _legacy_teacher_branch(text: str) -> str:
    start = text.index('if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_TEACHER" ]')
    end = text.index("ZMQ draft teacher verifier", start)
    return text[start:end]


def _draft_verify_args_branch(text: str) -> str:
    args_start = text.index("TGSOPD_ARGS=(")
    start = text.index('if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then', args_start)
    end = text.index("# === 复用现有 OPD KL loss 路径 ===", start)
    return text[start:end]


def _shell_function_block(text: str, name: str) -> str:
    start = text.index(f"{name}()")
    next_function = text.find("\nrelax_tgsopd_", start + len(name))
    if next_function == -1:
        return text[start:]
    return text[start:next_function]


def test_runtime_env_forwards_job_level_nccl_overrides():
    text = RUN_SCRIPT.read_text()

    assert "_relax_runtime_env_forward_overrides()" in text
    assert '"NCCL_SHM_DISABLE",' in text
    assert '"NCCL_P2P_DISABLE",' in text
    assert '"NCCL_IB_DISABLE",' in text
    assert "_relax_runtime_env_forward_overrides" in text[text.index(': "${RUNTIME_ENV_JSON:=') :]


def test_run_script_validates_gpu_topology_before_teacher_launch():
    text = RUN_SCRIPT.read_text()
    helper_index = text.index("_relax_tgsopd_validate_gpu_topology()")
    validate_call = "_relax_tgsopd_validate_gpu_topology || exit 1"
    validate_index = text.index(validate_call)
    teacher_launch_index = text.index("nohup /usr/bin/python3 -m relax.algorithms.tgsopd.sglang_teacher_launch")
    validation_block = text[helper_index:validate_index]

    assert helper_index < validate_index < teacher_launch_index
    assert "teacher GPU" in validation_block
    assert "overlaps training GPUs" in validation_block
    assert "TEACHER_TP" in validation_block
    assert "NUM_GPUS" in validation_block
    assert "TRAIN_RESOURCE_JSON" in validation_block



def test_zmq_draft_teacher_verifier_auto_launch_is_gated_to_legacy_draft_verify():
    text = RUN_SCRIPT.read_text()
    marker = "relax.algorithms.tgsopd.zmq_draft_teacher_verify"
    marker_index = text.index(marker)
    guard_window = text[max(0, marker_index - 700) : marker_index]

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


def test_zmq_draft_teacher_verifier_exit_fails_training_launcher_fast():
    text = RUN_SCRIPT.read_text()
    verifier_marker = "ZMQ draft teacher verifier watcher PID"
    verifier_index = text.index(verifier_marker)
    watcher_block = text[text.rindex("while true", 0, verifier_index) : verifier_index + 200]
    sync_submit_start = text.index('if [ "${MODE}" = "sync" ]; then')
    sync_submit_end = text.index('elif [ "${MODE}" = "async" ]; then', sync_submit_start)
    sync_submit_block = text[sync_submit_start:sync_submit_end]

    assert 'ps -p "${TEACHER_DRAFT_VERIFIER_PID}" -o stat=' in watcher_block
    assert "ZMQ draft teacher verifier exited unexpectedly" in watcher_block
    assert 'pid=${TEACHER_DRAFT_VERIFIER_PID}' in watcher_block
    assert 'stat=${verifier_stat:-<gone>}' in watcher_block
    assert 'tail -n 80 "${TEACHER_DRAFT_VERIFIER_LOG}"' in watcher_block
    assert 'kill "${TRAIN_LAUNCH_PID}"' in watcher_block
    assert 'kill "$$"' in watcher_block
    assert '--pull-timeout-ms "${TGSOPD_ZMQ_DRAFT_TEACHER_PULL_TIMEOUT_MS:-5000}"' in text
    assert "--fail-fast-teacher-errors" in text
    assert '} 2>&1 | tee "${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-${TGSOPD_LOG_NAME_TAG}-${now}.log" &' in sync_submit_block
    assert 'TRAIN_LAUNCH_PID=$!' in sync_submit_block
    assert 'wait "${TRAIN_LAUNCH_PID}"' in sync_submit_block


def test_auto_sidecar_cleanup_logs_reason_and_sidecar_pids():
    text = RUN_SCRIPT.read_text()
    cleanup_start = text.index("_relax_tgsopd_cleanup_auto_sidecars()")
    cleanup_end = text.index("# ============================================================================", cleanup_start)
    cleanup_block = text[cleanup_start:cleanup_end]

    assert 'local reason="${1:-trap}"' in cleanup_block
    assert '[TGSOPD][cleanup] reason=${reason}' in cleanup_block
    assert "teacher_watcher" in cleanup_block
    assert '_relax_tgsopd_log_sidecar_state "verifier" "${TEACHER_DRAFT_VERIFIER_PID:-}"' in cleanup_block
    assert '_relax_tgsopd_log_sidecar_state "teacher" "${TEACHER_PID:-}"' in cleanup_block
    assert '[ -n "${TEACHER_WATCHER_PID:-}" ] && kill "${TEACHER_WATCHER_PID}"' in cleanup_block
    assert "kill \"${TEACHER_WATCHER_PID}\"" in cleanup_block
    assert "trap '_relax_tgsopd_cleanup_auto_sidecars EXIT' EXIT" in text
    assert "trap '_relax_tgsopd_cleanup_auto_sidecars TERM; exit 143' TERM" in text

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
    assert "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.sglang_teacher_launch" in branch


def test_teacher_launcher_uses_tgsopd_sglang_wrapper_for_ids_only_patch():
    text = RUN_SCRIPT.read_text()
    branch = _legacy_teacher_branch(text)

    assert "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.sglang_teacher_launch" in branch
    assert "--enable-custom-logit-processor" in branch
    assert "--model-path" in branch


def test_zmq_draft_verify_fails_fast_outside_legacy_zmq_mode():
    text = RUN_SCRIPT.read_text()
    args_marker = 'if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then'
    args_index = text.index(args_marker, text.index("TGSOPD_ARGS=("))
    guard_window = text[max(0, args_index - 700) : args_index]

    assert "TGSOPD_ZMQ_DRAFT_VERIFY=1 requires TGSOPD_MODE=legacy-zmq" in guard_window
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ] && [ "${TGSOPD_MODE}" != "legacy-zmq" ]; then' in guard_window
    assert "exit 1" in guard_window


def test_paired_backend_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()

    assert '[ -n "${TGSOPD_PAIRED_BACKEND_FUNCTION_PATH:-}" ]' in text
    assert 'TGSOPD_ARGS+=(--tgsopd-paired-backend-function-path "${TGSOPD_PAIRED_BACKEND_FUNCTION_PATH}")' in text


def test_zmq_draft_coalescer_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY" in start_all
    assert '[ -n "${TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY:-}" ]' in text
    assert 'TGSOPD_ARGS+=(--tgsopd-zmq-draft-coalesce-lane-key "${TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY}")' in text


def test_zmq_draft_teacher_session_mode_env_is_forwarded_to_verifier():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "teacher session verify:" in start_all
    assert "verifier health log:" in start_all
    assert "export TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE TGSOPD_ZMQ_DRAFT_VERIFIER_HEALTH_LOG_INTERVAL_S" in start_all
    assert '[ -n "${TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE:-}" ]' in text
    assert '--health-log-interval-s "${TGSOPD_ZMQ_DRAFT_VERIFIER_HEALTH_LOG_INTERVAL_S:-30}"' in text
    assert (
        'TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--teacher-session-mode "${TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE}")'
        in text
    )


def test_student_sglang_metrics_env_is_forwarded_to_rollout_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "student SGLang metrics:" in start_all
    assert "export SGLANG_MEM_FRACTION_STATIC SGLANG_ROUTER_POLICY TGSOPD_STUDENT_SGLANG_ENABLE_METRICS" in start_all
    assert 'if [ "${TGSOPD_STUDENT_SGLANG_ENABLE_METRICS:-0}" = "1" ]; then' in text
    assert "SGLANG_ARGS+=(--sglang-enable-metrics)" in text


def test_zmq_draft_prefetch_full_accept_streak_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "prefetch_streak=${TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK:-2}" in start_all
    assert '[ -n "${TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK:-}" ]' in text
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-prefetch-full-accept-streak "${TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK}")'
        in text
    )


def test_tgsopd_defaults_use_tokenizer_compatible_qwen_models():
    run_script = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert 'STUDENT_MODEL="${STUDENT_MODEL:=/hpc_stor01/models/Qwen/Qwen3-1.7B}"' in run_script
    assert 'TEACHER_MODEL="${TEACHER_MODEL:=/hpc_stor01/models/Qwen/Qwen3-4B}"' in run_script
    assert 'STUDENT_MODEL="${STUDENT_MODEL:-/hpc_stor01/models/Qwen/Qwen3-1.7B}"' in start_all
    assert 'TEACHER_MODEL="${TEACHER_MODEL:-/hpc_stor01/models/Qwen/Qwen3-4B}"' in start_all
    for text in (run_script, start_all):
        assert "JustRL-DeepSeek-1.5B" not in text


def test_benchmark_profile_uses_four_gpu_topology_for_legacy_and_outer_http_comparison():
    text = SMOKE_PRESET.read_text()
    marker = 'elif [ "${_smoke_profile}" = "benchmark" ]; then'
    start = text.index(marker)
    end = text.index("export SWANLAB_RUN_SUFFIX", start)
    benchmark = text[start:end]

    assert 'export NUM_GPUS="${NUM_GPUS:-4}"' in benchmark
    assert 'export STUDENT_GPUS="${STUDENT_GPUS:-3}"' in benchmark
    assert 'export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"' in benchmark
    assert 'export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"' in benchmark
    assert "export MINI_BATCH_SIZE=6" in benchmark
    assert "export GLOBAL_BATCH_SIZE=6" in benchmark
    assert "export NUM_ROLLOUT=6" in benchmark
    assert "relax_tgsopd_apply_fast_path_defaults" in benchmark
    assert 'export TGSOPD_ZMQ_DRAFT_VERIFY="${TGSOPD_ZMQ_DRAFT_VERIFY:-1}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_LEN="${TGSOPD_ZMQ_DRAFT_LEN:-32}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY="${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-1}"' in text
    assert 'export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN:-24}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN:-48}"' in text
    assert 'export TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP:-4}"' in text


def test_fast_path_defaults_set_phase_a_accepted_per_call_target_to_24():
    text = SMOKE_PRESET.read_text()
    fast_path_defaults = _shell_function_block(text, "relax_tgsopd_apply_fast_path_defaults")

    assert (
        'export TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL="${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL:-24}"'
    ) in fast_path_defaults


def test_fast_path_defaults_do_not_include_lifecycle_fast_path_defaults():
    text = SMOKE_PRESET.read_text()
    fast_path_defaults = _shell_function_block(text, "relax_tgsopd_apply_fast_path_defaults")

    assert 'export TGSOPD_ZMQ_DRAFT_VERIFY="${TGSOPD_ZMQ_DRAFT_VERIFY:-1}"' in fast_path_defaults
    assert 'export TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"' in fast_path_defaults
    assert 'export TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION="${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}"' in fast_path_defaults
    assert 'export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"' in fast_path_defaults
    assert "TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY" not in fast_path_defaults
    assert "TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY" not in fast_path_defaults
    assert "TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY" not in fast_path_defaults


def test_train_profile_does_not_default_lifecycle_fast_path():
    text = SMOKE_PRESET.read_text()
    train_profile = _shell_function_block(text, "relax_tgsopd_apply_train_profile")

    assert "relax_tgsopd_apply_fast_path_defaults" in train_profile
    assert "relax_tgsopd_apply_lifecycle_fast_path_defaults" not in train_profile


def test_benchmark_profile_explicitly_enables_lifecycle_fast_path():
    text = SMOKE_PRESET.read_text()
    marker = 'elif [ "${_smoke_profile}" = "benchmark" ]; then'
    start = text.index(marker)
    end = text.index("export SWANLAB_RUN_SUFFIX", start)
    benchmark = text[start:end]

    assert "relax_tgsopd_apply_fast_path_defaults" in benchmark
    assert "relax_tgsopd_apply_lifecycle_fast_path_defaults" in benchmark


def test_lifecycle_fast_path_defaults_are_available_for_benchmark():
    text = SMOKE_PRESET.read_text()
    lifecycle_defaults = _shell_function_block(text, "relax_tgsopd_apply_lifecycle_fast_path_defaults")

    assert (
        'export TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY="${TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY:-0}"'
        in lifecycle_defaults
    )
    assert (
        'export TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY="${TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY:-1}"'
        in lifecycle_defaults
    )
    assert (
        'export TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY="${TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY:-0}"'
        in lifecycle_defaults
    )
def test_native_chunk_paired_fast_profile_uses_colocate_four_gpu_topology():
    text = SMOKE_PRESET.read_text()
    marker = 'elif [ "${_smoke_profile}" = "native-chunk-paired-fast" ]; then'
    start = text.index(marker)
    end = text.index("    fi", start)
    native = text[start:end]

    assert 'export NUM_GPUS="${NUM_GPUS:-4}"' in native
    assert 'export STUDENT_GPUS="${STUDENT_GPUS:-3}"' in native
    assert 'export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"' in native
    assert 'export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"' in native
    assert "relax_tgsopd_apply_native_chunk_paired_fast_defaults" in native



def test_warn_partial_smoke_env_rejects_smoke_profile_without_smoke():
    start_all = (Path(__file__).parents[3] / "examples" / "tgsopd" / "start_all.sh").read_text()
    smoke = SMOKE_PRESET.read_text()

    assert "TGSOPD_SMOKE_PROFILE is set" in smoke
    assert "TGSOPD_RUN_PROFILE=benchmark" in smoke
    assert "return 1" in smoke[smoke.index("TGSOPD_SMOKE_PROFILE is set") : smoke.index("local looks_like_smoke")]
    assert "if ! relax_tgsopd_warn_partial_smoke_env; then" in start_all
    assert "exit 1" in start_all[start_all.index("if ! relax_tgsopd_warn_partial_smoke_env; then") :]


def test_run_profile_train_collects_outer_http_fast_path_and_eval_policy():
    smoke = SMOKE_PRESET.read_text()
    start_all = (Path(__file__).parents[3] / "examples" / "tgsopd" / "start_all.sh").read_text()
    run_script = RUN_SCRIPT.read_text()

    assert "relax_tgsopd_apply_run_profile()" in smoke
    assert 'local _run_profile="${TGSOPD_RUN_PROFILE:-train}"' in smoke
    assert 'export TGSOPD_ZMQ_DRAFT_VERIFY="${TGSOPD_ZMQ_DRAFT_VERIFY:-1}"' in smoke
    assert 'export TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"' in smoke
    assert 'export TGSOPD_ZMQ_DRAFT_LEN="${TGSOPD_ZMQ_DRAFT_LEN:-32}"' in smoke
    assert 'export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"' in smoke
    assert 'export SKIP_ALL_EVAL="${SKIP_ALL_EVAL:-1}"' in smoke
    assert "outer-http draft/verify custom generation does not support evaluation" in smoke
    assert "relax_tgsopd_apply_run_profile" in start_all
    assert "relax_tgsopd_apply_run_profile" in run_script
    assert "TGSOPD_RUN_PROFILE" in start_all


def test_train_profile_sets_long_response_performance_defaults_without_new_profiles():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert 'if [ "${TGSOPD_RUN_PROFILE:-train}" = "train" ]; then' in text
    assert 'TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-20000}"' in text
    assert 'TGSOPD_TEACHER_DRAIN_TIMEOUT_S="${TGSOPD_TEACHER_DRAIN_TIMEOUT_S:-180}"' in text
    assert 'OPD_TEACHER_TIMEOUT_S="${OPD_TEACHER_TIMEOUT_S:-900}"' in text
    assert 'OPD_TEACHER_TIMEOUT_S="${OPD_TEACHER_TIMEOUT_S:-300}"' in text
    assert 'MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"' in text
    assert 'LOG_PROBS_MAX_TOKENS_PER_GPU="${LOG_PROBS_MAX_TOKENS_PER_GPU:-32768}"' in text
    assert "large-sync" not in text
    assert "large-sync" not in start_all


def test_train_profile_defaults_to_fastest_tail_aware_colocate_topology():
    text = SMOKE_PRESET.read_text()
    train_profile = _shell_function_block(text, "relax_tgsopd_apply_train_profile")
    fast_path_defaults = _shell_function_block(text, "relax_tgsopd_apply_fast_path_defaults")

    assert 'export NUM_GPUS="${NUM_GPUS:-4}"' in train_profile
    assert 'export STUDENT_GPUS="${STUDENT_GPUS:-3}"' in train_profile
    assert 'export ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"' in train_profile
    assert 'export ROLLOUT_GPUS="${ROLLOUT_GPUS:-${STUDENT_GPUS}}"' in train_profile
    assert 'export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"' in train_profile
    assert 'export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"' in train_profile
    assert 'export TGSOPD_ZMQ_DRAFT_TAIL_AWARE="${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-1}"' in train_profile
    assert 'export MAX_RESP_LENGTH="${MAX_RESP_LENGTH:-2048}"' in train_profile
    assert 'export TGSOPD_ZMQ_DRAFT_TAIL_AWARE="${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0}"' in fast_path_defaults


def test_start_all_documents_formal_train_modes_and_fallback_commands():
    text = START_ALL.read_text()
    combined = text + "\n" + RUN_SCRIPT.read_text()

    assert "正式训练默认 4 卡 colocate" in text
    assert "outer-http draft32 + risk-aware two_speed + tail-aware scheduler" in text
    assert "tail-aware two_speed colocate" in combined
    assert "outer-http draft32（当前性能主线）" not in combined
    assert "TGSOPD_ZMQ_DRAFT_VERIFY=0 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE=0 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32" in text
    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_NO_COLOCATE=1 STUDENT_GPUS=2 ACTOR_GPUS=1 ROLLOUT_GPUS=2" in text
    assert "TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 NUM_ROLLOUT=8" in text
    assert "tail-aware scheduler:    ${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-1}" in text


def test_readme_documents_formal_train_modes_and_native_chunk_opt_in():
    text = README.read_text()

    assert "默认正式训练" in text
    assert "tail-aware two_speed colocate（当前最快正式训练主线）" in text
    assert "outer-http draft/verify（risk/tail-aware two_speed 的底层 fast path）" in text
    assert "outer-http draft32（当前性能主线）" not in text
    assert "训练 GPU 0..2，teacher GPU 3" in text
    assert "最近正式训练速度对比" in text
    assert "约 967s" in text
    assert "约 871–879s" in text
    assert "约 9%" in text
    assert "TGSOPD_ZMQ_DRAFT_VERIFY=0 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32" in text
    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE=0 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 bash examples/tgsopd/start_all.sh" in text
    assert "TGSOPD_NO_COLOCATE=1 STUDENT_GPUS=2 ACTOR_GPUS=1 ROLLOUT_GPUS=2" in text
    assert "TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 NUM_ROLLOUT=8" in text
    assert "native chunk paired" in text
    assert "不是默认正式训练" in text


def test_perf_args_are_env_configurable_for_long_response_training():
    text = RUN_SCRIPT.read_text()

    assert '--max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"' in text
    assert 'if [ "${TGSOPD_USE_DYNAMIC_BATCH_SIZE}" = "1" ]; then' in text
    assert 'PERF_ARGS+=(--use-dynamic-batch-size)' in text
    assert 'PERF_ARGS+=(--log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU}")' in text
    assert '--opd-teacher-timeout-s "${OPD_TEACHER_TIMEOUT_S}"' in text
    assert "--max-tokens-per-gpu 9216" not in text


def test_sync_resource_overrides_and_noncolocate_expand_actor_rollout_gpus():
    text = RUN_SCRIPT.read_text()

    assert 'STUDENT_GPUS="${STUDENT_GPUS:-3}"' in text
    assert 'ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"' in text
    assert 'ROLLOUT_GPUS="${ROLLOUT_GPUS:-${STUDENT_GPUS}}"' in text
    assert 'TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"' in text
    assert 'if [ -n "${TRAIN_RESOURCE_JSON:-}" ]; then' in text
    assert '_RESOURCE="${TRAIN_RESOURCE_JSON}"' in text
    assert 'elif [ "${TGSOPD_NO_COLOCATE:-0}" = "1" ]; then' in text
    assert '_RESOURCE="{\\"actor\\": [1, ${ACTOR_GPUS}], \\"rollout\\": [1, ${ROLLOUT_GPUS}]}"' in text
    assert '_RESOURCE="{\\"actor\\": [1, ${STUDENT_GPUS}], \\"rollout\\": [1, ${STUDENT_GPUS}]}"' in text


def test_async_resource_and_on_policy_defaults_are_env_configurable():
    text = RUN_SCRIPT.read_text()

    assert 'ASYNC_RESOURCE_JSON="${ASYNC_RESOURCE_JSON:-' in text
    assert 'MAX_STALENESS="${MAX_STALENESS:-0}"' in text
    assert 'NUM_ITERS_PER_TRAIN_UPDATE="${NUM_ITERS_PER_TRAIN_UPDATE:-1}"' in text
    assert 'REF_ACTOR_CONFIG_JSON="${REF_ACTOR_CONFIG_JSON:-' in text
    assert '--resource "${ASYNC_RESOURCE_JSON}"' in text
    assert '--max-staleness "${MAX_STALENESS}"' in text
    assert '--num-iters-per-train-update "${NUM_ITERS_PER_TRAIN_UPDATE}"' in text
    assert '--ref-actor-config "${REF_ACTOR_CONFIG_JSON}"' in text
    assert "--max-staleness 2" not in text
    assert "--num-iters-per-train-update 8" not in text


def test_balance_data_is_not_forced_in_async_mode():
    text = RUN_SCRIPT.read_text()
    rollout_start = text.index("ROLLOUT_ARGS=(")
    rollout_end = text.index(")", rollout_start)
    rollout_array = text[rollout_start:rollout_end]

    assert "--balance-data" not in rollout_array
    assert 'if [ "${MODE:-sync}" != "async" ] || [ "${TGSOPD_ALLOW_ASYNC_BALANCE_DATA:-0}" = "1" ]; then' in text
    assert "ROLLOUT_ARGS+=(--balance-data)" in text


def test_start_all_uses_profile_scoped_default_log_dir():
    text = START_ALL.read_text()

    assert 'TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-${MODEL_DIR}/logs/tgsopd/${TGSOPD_RUN_PROFILE}}"' in text
    assert 'SWANLAB_LOGDIR="${SWANLAB_LOGDIR:-${TGSOPD_LOG_DIR}/swanlab}"' in text
    assert "日志文件 tag:" in text
    assert "日志文件名包含 profile/resp/mode tag" in text
    assert "export TEACHER_HOST TEACHER_PORT TEACHER_TP TEACHER_GPU_ID TEACHER_MEM_FRACTION_STATIC TGSOPD_COORD_ENDPOINT TGSOPD_LOG_DIR TGSOPD_LOG_NAME_TAG" in text


def test_run_script_uses_profile_scoped_default_log_dir_after_profile_resolution():
    text = RUN_SCRIPT.read_text()

    profile_index = text.index("relax_tgsopd_apply_run_profile")
    log_dir_index = text.index('TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-/root/logs/tgsopd/${TGSOPD_RUN_PROFILE}}"')

    assert profile_index < log_dir_index
    assert 'mkdir -p "${TGSOPD_LOG_DIR}"' in text[log_dir_index : log_dir_index + 600]
    assert 'export TGSOPD_LOG_DIR' in text[log_dir_index : log_dir_index + 600]
    assert '_TGSOPD_DEFAULT_LOG_TAG="${TGSOPD_RUN_PROFILE}-resp${MAX_RESP_LENGTH:-unknown}-risk${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-default}"' in text
    assert '_TGSOPD_DEFAULT_LOG_TAG="${TGSOPD_RUN_PROFILE}-resp${MAX_RESP_LENGTH:-unknown}-strict"' in text
    assert 'qwen3-1p7B-tgsopd-${TGSOPD_LOG_NAME_TAG}-${now}.log' in text
    assert 'tgsopd_coord_${TGSOPD_LOG_NAME_TAG}_${now}.log' in text
    assert 'tgsopd_teacher_${TGSOPD_LOG_NAME_TAG}_${now}.log' in text
    assert 'tgsopd_zmq_draft_teacher_${TGSOPD_LOG_NAME_TAG}_${now}.log' in text


def test_start_all_prints_and_exports_long_response_training_controls():
    text = START_ALL.read_text()

    assert "train mode:" in text
    assert "rollout/student GPU:" in text
    assert "training GPU budget:" in text
    assert "teacher GPU:" in text
    assert "actor/rollout GPUs:" in text
    assert "max-tokens-per-gpu:" in text
    assert "logprobs-max-tokens:" in text
    assert "opd_teacher=" in text
    assert "coalescing:" in text
    assert "manual opt-in only" in text
    assert "export TGSOPD_STEP_TIMEOUT_MS TGSOPD_TEACHER_DRAIN_TIMEOUT_S OPD_TEACHER_TIMEOUT_S" in text
    assert "export MODE TGSOPD_NO_COLOCATE" in text
    assert "export ACTOR_GPUS ROLLOUT_GPUS TRAIN_RESOURCE_JSON ASYNC_RESOURCE_JSON" in text
    assert "export MICRO_BATCH_SIZE TGSOPD_USE_DYNAMIC_BATCH_SIZE MAX_TOKENS_PER_GPU LOG_PROBS_MAX_TOKENS_PER_GPU" in text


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


def test_zmq_draft_direct_worker_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert 'if [ "${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}" = "1" ]; then' in branch
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-direct-worker)" in branch


def test_zmq_draft_stateful_session_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert 'if [ "${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" = "1" ]; then' in branch
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-stateful-session)" in branch


def test_paired_scheduler_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()

    assert 'if [ "${TGSOPD_PAIRED_SCHEDULER:-0}" = "1" ]; then' in text
    assert "TGSOPD_ARGS+=(--tgsopd-paired-scheduler)" in text


def test_native_chunk_paired_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()

    assert 'if [ "${TGSOPD_NATIVE_CHUNK_PAIRED:-0}" = "1" ]; then' in text
    assert "TGSOPD_ARGS+=(--tgsopd-native-chunk-paired)" in text
    assert '[ -n "${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION:-}" ]' in text
    assert (
        'TGSOPD_ARGS+=(--tgsopd-native-chunk-student-session "${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION}")'
        in text
    )
    assert '[ -n "${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK:-}" ]' in text
    assert (
        'TGSOPD_ARGS+=(--tgsopd-native-chunk-session-fallback "${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK}")'
        in text
    )
    assert 'if [ "${TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT:-0}" = "1" ]; then' in text
    assert "TGSOPD_ARGS+=(--tgsopd-native-chunk-reset-on-reject)" in text


def test_zmq_draft_one_step_prefetch_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert 'if [ "${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}" = "1" ]; then' in branch
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-one-step-prefetch)" in branch


def test_start_all_exports_stateful_session_env_and_prints_sanity_line():
    text = START_ALL.read_text()

    assert "stateful_session=${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" in text
    assert (
        "export TGSOPD_ZMQ_DRAFT_DIRECT_WORKER TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION "
        "TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY"
    ) in text


def test_start_all_exports_and_prints_native_chunk_paired_controls():
    text = START_ALL.read_text()

    assert "native chunk paired:" in text
    assert "paired=${TGSOPD_NATIVE_CHUNK_PAIRED:-0}" in text
    assert "student_session=${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION:-off}" in text
    assert "fallback=${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK:-stateless}" in text
    assert "reset_on_reject=${TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT:-0}" in text
    assert (
        "export TGSOPD_NATIVE_CHUNK_PAIRED TGSOPD_NATIVE_CHUNK_STUDENT_SESSION "
        "TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT"
    ) in text


def test_smoke_preset_does_not_default_enable_native_chunk_paired():
    text = SMOKE_PRESET.read_text()
    fast_path_defaults = _shell_function_block(text, "relax_tgsopd_apply_fast_path_defaults")
    benchmark_marker = 'elif [ "${_smoke_profile}" = "benchmark" ]; then'
    benchmark_start = text.index(benchmark_marker)
    benchmark_end = text.index('elif [ "${_smoke_profile}" = "native-chunk-paired-fast" ]; then', benchmark_start)
    benchmark = text[benchmark_start:benchmark_end]

    assert "TGSOPD_NATIVE_CHUNK_PAIRED" not in fast_path_defaults
    assert "TGSOPD_NATIVE_CHUNK_PAIRED" not in benchmark


def test_native_chunk_paired_fast_profile_is_explicit_opt_in():
    text = SMOKE_PRESET.read_text()
    defaults = _shell_function_block(text, "relax_tgsopd_apply_native_chunk_paired_fast_defaults")
    preset = _shell_function_block(text, "relax_tgsopd_apply_smoke_preset")

    assert 'elif [ "${_smoke_profile}" = "native-chunk-paired-fast" ]; then' in preset
    assert "relax_tgsopd_apply_fast_path_defaults" in preset
    assert "relax_tgsopd_apply_lifecycle_fast_path_defaults" in preset
    assert "relax_tgsopd_apply_native_chunk_paired_fast_defaults" in preset
    assert preset.index("relax_tgsopd_apply_fast_path_defaults") < preset.index(
        "relax_tgsopd_apply_native_chunk_paired_fast_defaults"
    )
    assert 'export TGSOPD_NATIVE_CHUNK_PAIRED="${TGSOPD_NATIVE_CHUNK_PAIRED:-1}"' in defaults
    assert (
        'export TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE="${TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE:-sglang-native}"'
        in defaults
    )
    assert 'export TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY="${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}"' in defaults
    assert (
        'export TGSOPD_NATIVE_CHUNK_STUDENT_SESSION="${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION:-off}"' in defaults
    )
    assert (
        'export TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK="${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK:-stateless}"'
        in defaults
    )
    assert 'export TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT="${TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT:-1}"' in defaults


def test_native_chunk_paired_fast_profile_is_documented():
    start_all = START_ALL.read_text()
    readme = (Path(__file__).parents[3] / "examples" / "tgsopd" / "README.md").read_text()

    assert "TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast" in start_all
    assert "TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast" in readme
    assert "teacher session + ids-only" in readme
    assert "student session 默认关闭" in readme
    assert "TEACHER_SGLANG_PYTHONPATH" in readme


def test_smoke_profile_applies_zmq_draft_fast_path_defaults():
    text = SMOKE_PRESET.read_text()
    block = _shell_function_block(text, "relax_tgsopd_apply_smoke_preset")

    assert "relax_tgsopd_apply_fast_path_defaults" in block
    assert block.index("relax_tgsopd_apply_fast_path_defaults") < block.index("# 核心拓扑")


def test_zmq_draft_accepted_per_call_policy_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert (
        '[ -n "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-adaptive-policy "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY}")'
        in branch
    )
    assert (
        '[ -n "${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-target-accepted-per-call "${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL}")'
        in branch
    )
    assert (
        '[ -n "${TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-latency-backoff-ms "${TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS}")'
        in branch
    )


def test_zmq_draft_latency_aware_policy_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert (
        '[ -n "${TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-target-latency-ms "${TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS}")'
        in branch
    )


def test_start_all_exports_and_prints_latency_aware_chunk_controls():
    text = START_ALL.read_text()

    assert "adaptive chunk:" in text
    assert "target_latency_ms=${TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS:-off}" in text
    assert (
        "export TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL "
        "TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS"
    ) in text


def test_sglang_cache_write_patch_env_is_exported_to_ray_workers():
    start_all = START_ALL.read_text()
    local_entrypoint = LOCAL_ENTRYPOINT.read_text()

    assert "export TGSOPD_PATCH_SGLANG_CACHE_WRITE" in start_all
    assert '\\"TGSOPD_PATCH_SGLANG_CACHE_WRITE\\": \\"${TGSOPD_PATCH_SGLANG_CACHE_WRITE:-0}\\"' in local_entrypoint


def test_fast_path_defaults_do_not_default_latency_aware_policy():
    text = SMOKE_PRESET.read_text()
    fast_path_defaults = _shell_function_block(text, "relax_tgsopd_apply_fast_path_defaults")

    assert 'export TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-accepted_per_call}"' in fast_path_defaults
    assert "latency_aware" not in fast_path_defaults


def test_teacher_sglang_pythonpath_is_isolated_from_ray_runtime():
    text = RUN_SCRIPT.read_text()
    source_marker = 'source "${RELAX_DIR}/scripts/entrypoint/local.sh"'
    source_index = text.index(source_marker)
    pre_source = text[:source_index]

    assert 'TEACHER_SGLANG_PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:-}"' in pre_source
    assert '_relax_filter_pythonpath_entry "/workspace/sglang-tgsopd/python"' in pre_source
    assert '_relax_filter_pythonpath_entry "${TEACHER_SGLANG_PYTHONPATH}"' in pre_source

    teacher_marker = "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.sglang_teacher_launch"
    teacher_index = text.index(teacher_marker)
    teacher_launch_env = text[max(0, teacher_index - 500) : teacher_index]
    assert (
        'PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:+${TEACHER_SGLANG_PYTHONPATH}:}${PYTHONPATH:-}"' in teacher_launch_env
    )

    verifier_marker = "nohup /usr/bin/python3 -m relax.algorithms.tgsopd.zmq_draft_teacher_verify"
    verifier_index = text.index(verifier_marker)
    verifier_launch_env = text[max(0, verifier_index - 200) : verifier_index]
    assert "${TEACHER_SGLANG_PYTHONPATH}" not in verifier_launch_env


def test_student_sglang_pythonpath_is_restored_after_entrypoint_rewrites_pythonpath():
    text = RUN_SCRIPT.read_text()

    assert 'STUDENT_SGLANG_PYTHONPATH="${STUDENT_SGLANG_PYTHONPATH:-${SGLANG_TGSOPD_PY:-}}"' in text
    assert 'export PYTHONPATH="${STUDENT_SGLANG_PYTHONPATH}:${PYTHONPATH:-}"' in text
    assert "_relax_runtime_env_set_pythonpath" in text

    source_marker = 'source "${RELAX_DIR}/scripts/entrypoint/local.sh"'
    source_index = text.index(source_marker)
    restore_index = text.index('export PYTHONPATH="${STUDENT_SGLANG_PYTHONPATH}:${PYTHONPATH:-}"', source_index)
    runtime_update_index = text.index("_relax_runtime_env_set_pythonpath", restore_index)
    runtime_marker = ': "${RUNTIME_ENV_JSON:='
    runtime_index = text.index(runtime_marker)

    assert source_index < restore_index < runtime_update_index < runtime_index


def test_zmq_draft_teacher_verifier_supports_optional_ids_only_consistency_check():
    text = RUN_SCRIPT.read_text()
    marker = "TGSOPD_ZMQ_DRAFT_IDS_ONLY_CONSISTENCY_CHECK"
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS=()" in text
    assert f'[ "${{{marker}:-0}}" = "1" ]' in text
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--ids-only-consistency-check)" in text
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}" = "1" ]; then' in text
    assert "TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--disable-ids-only)" in text
    assert '"${TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS[@]}"' in text


def test_run_script_registers_exit_cleanup_for_auto_launched_sidecars():
    text = RUN_SCRIPT.read_text()
    cleanup_start = text.index("_relax_tgsopd_cleanup_auto_sidecars()")
    launch_start = text.index("# Step 1: 启动 TGSOPD 协调器")
    cleanup_block = text[cleanup_start:launch_start]

    assert cleanup_start < launch_start
    assert "trap '_relax_tgsopd_cleanup_auto_sidecars EXIT' EXIT" in cleanup_block
    assert "trap '_relax_tgsopd_cleanup_auto_sidecars INT; exit 130' INT" in cleanup_block
    assert "trap '_relax_tgsopd_cleanup_auto_sidecars TERM; exit 143' TERM" in cleanup_block
    assert 'kill "${TEACHER_DRAFT_VERIFIER_PID}"' in cleanup_block
    assert 'kill "${TEACHER_PID}"' in cleanup_block
    assert 'kill "${COORD_PID}"' in cleanup_block
    assert '_relax_cleanup_force_free_teacher_port "${TEACHER_PORT}"' in cleanup_block
    assert '[ -n "${KEEP_EXTERNAL_PROCESSES:-}" ] && return 0' in cleanup_block


def test_zmq_draft_risk_scheduler_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "risk_scheduler=${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-two_speed}" in start_all
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-scheduler "${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-two_speed}")'
        in text
    )
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-low-conf-threshold "${TGSOPD_ZMQ_DRAFT_RISK_LOW_CONF_THRESHOLD}")'
        in text
    )
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-red-cap "${TGSOPD_ZMQ_DRAFT_RISK_RED_CAP}")'
        in text
    )


def test_zmq_draft_tail_aware_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert 'if [ "${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0}" = "1" ]; then' in branch
    assert "--tgsopd-zmq-draft-tail-aware-scheduler" in branch
    assert "--tgsopd-zmq-draft-tail-watch-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48}"' in branch
    assert "--tgsopd-zmq-draft-tail-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64}"' in branch
    assert "--tgsopd-zmq-draft-tail-severe-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80}"' in branch
    assert "--tgsopd-zmq-draft-tail-small-prefetch" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12}"' in branch
    assert "--tgsopd-zmq-draft-tail-medium-prefetch" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32}"' in branch
    assert "--tgsopd-zmq-draft-tail-fast-draft" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}"' in branch


def test_tail_aware_benchmark_can_enable_teacher_ids_only():
    text = RUN_SCRIPT.read_text()
    branch = _draft_verify_args_branch(text)

    assert "TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY" in text
    assert "--tgsopd-zmq-draft-tail-aware-scheduler" in branch
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}" = "1" ]; then' in text
    assert "--disable-ids-only" in text


def test_start_all_exports_and_prints_tail_aware_controls():
    script = START_ALL.read_text()

    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE" in script
    assert "tail-aware scheduler" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT" in script
    assert "export TGSOPD_ZMQ_DRAFT_TAIL_AWARE" in script


def test_zmq_draft_risk_attribution_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "risk_attribution=${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-1}" in start_all
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-1}" = "1" ]; then' in text
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-attribution)" in text
