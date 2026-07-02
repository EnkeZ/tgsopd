#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# TGSOPD 极速冒烟预设。由 start_all.sh 与 run-qwen3-1p7B-tgsopd-sglang.sh 共同 source。
#
# SMOKE=1 时 **强制** GPU/batch/eval 拓扑；下列变量可在命令行覆盖（无需 SMOKE_ALLOW_OVERRIDE）：
#   SGLANG_ATTENTION_BACKEND=fa3|triton|flashinfer
#   MAX_RESP_LENGTH / NUM_ROLLOUT

# shellcheck disable=SC2034
relax_tgsopd_apply_fast_path_defaults() {
    export TGSOPD_MODE="${TGSOPD_MODE:-legacy-zmq}"
    export TGSOPD_ZMQ_DRAFT_VERIFY="${TGSOPD_ZMQ_DRAFT_VERIFY:-1}"
    if [ "${TGSOPD_ZMQ_DRAFT_VERIFY}" = "1" ]; then
        export TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"
        export TGSOPD_ZMQ_DRAFT_LEN="${TGSOPD_ZMQ_DRAFT_LEN:-32}"
        export TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN:-24}"
        export TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN:-48}"
        export TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP:-4}"
        export TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY="${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-accepted_per_call}"
        export TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL="${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL:-24}"
        export TGSOPD_ZMQ_DRAFT_DIRECT_WORKER="${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-1}"
        export TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION="${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}"
        export TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH="${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}"
        export TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION="${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-1}"
        export TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER="${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-two_speed}"
        export TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY="${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-1}"
        export TGSOPD_ZMQ_DRAFT_TAIL_AWARE="${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0}"
        export TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48}"
        export TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64}"
        export TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80}"
        export TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH="${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12}"
        export TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH="${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32}"
        export TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT="${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}"
        export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"
    fi
    # outer-http draft/verify custom generation does not support evaluation yet: eval samples lack the
    # training rollout metadata / teacher-verifier sidecar contract used by draft chunk verification.
    export SKIP_ALL_EVAL="${SKIP_ALL_EVAL:-1}"
    export SKIP_EVAL_BEFORE_TRAIN="${SKIP_EVAL_BEFORE_TRAIN:-1}"
}

relax_tgsopd_apply_lifecycle_fast_path_defaults() {
    export TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY="${TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY:-0}"
    export TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY="${TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY:-1}"
    export TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY="${TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY:-0}"
}

relax_tgsopd_apply_native_chunk_paired_fast_defaults() {
    export TGSOPD_NATIVE_CHUNK_PAIRED="${TGSOPD_NATIVE_CHUNK_PAIRED:-1}"
    export TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE="${TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE:-sglang-native}"
    export TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY="${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}"
    export TGSOPD_NATIVE_CHUNK_STUDENT_SESSION="${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION:-off}"
    export TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK="${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK:-stateless}"
    export TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT="${TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT:-1}"
}

relax_tgsopd_apply_backend_defaults() {
    export SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-triton}"
    if [ "${SGLANG_ATTENTION_BACKEND}" = "flashinfer" ]; then
        export SGLANG_IS_FLASHINFER_AVAILABLE="${SGLANG_IS_FLASHINFER_AVAILABLE:-true}"
        export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-0}"
    else
        export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-0}"
    fi
}

relax_tgsopd_apply_train_profile() {
    relax_tgsopd_apply_fast_path_defaults
    relax_tgsopd_apply_backend_defaults
    export SMOKE=0
    export NUM_GPUS="${NUM_GPUS:-4}"
    # 正式训练默认 4 卡 colocate：actor/student/rollout 共用 3 张训练卡，teacher 独占 GPU 3。
    export STUDENT_GPUS="${STUDENT_GPUS:-3}"
    export ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"
    export ROLLOUT_GPUS="${ROLLOUT_GPUS:-${STUDENT_GPUS}}"
    export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"
    export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"
    export TGSOPD_ZMQ_DRAFT_TAIL_AWARE="${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-1}"
    export MAX_RESP_LENGTH="${MAX_RESP_LENGTH:-2048}"
    export MAX_VAL_RESP_LENGTH="${MAX_VAL_RESP_LENGTH:-31744}"
    export MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-64}"
    export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-4}"
    export NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
    export SWANLAB_RUN_SUFFIX="${SWANLAB_RUN_SUFFIX:-train}"
}

relax_tgsopd_apply_run_profile() {
    local _run_profile="${TGSOPD_RUN_PROFILE:-train}"
    if [ -z "${TGSOPD_RUN_PROFILE:-}" ] && [ "${SMOKE:-0}" = "1" ]; then
        if [ "${TGSOPD_SMOKE_PROFILE:-fast}" = "benchmark" ]; then
            _run_profile="benchmark"
        else
            _run_profile="smoke"
        fi
    fi

    export TGSOPD_RUN_PROFILE="${_run_profile}"
    case "${_run_profile}" in
        smoke)
            export SMOKE=1
            export TGSOPD_SMOKE_PROFILE="${TGSOPD_SMOKE_PROFILE:-fast}"
            relax_tgsopd_apply_smoke_preset
            ;;
        benchmark)
            export SMOKE=1
            export TGSOPD_SMOKE_PROFILE="${TGSOPD_SMOKE_PROFILE:-benchmark}"
            relax_tgsopd_apply_smoke_preset
            ;;
        train|formal)
            relax_tgsopd_apply_train_profile
            ;;
        *)
            echo "ERROR: invalid TGSOPD_RUN_PROFILE=${_run_profile}; expected smoke, benchmark, or train"
            return 1
            ;;
    esac
}

relax_tgsopd_apply_smoke_preset() {
    # 在强制写入前捕获 CLI 覆盖（必须在 start_all 正式默认值之前调用，或 run 脚本超参默认值之前）
    local _cli_backend="${SGLANG_ATTENTION_BACKEND:-}"
    local _cli_max_resp="${MAX_RESP_LENGTH:-}"
    local _cli_num_rollout="${NUM_ROLLOUT:-}"
    local _smoke_profile="${TGSOPD_SMOKE_PROFILE:-fast}"

    export SMOKE=1
    export SKIP_ALL_EVAL=1
    export SKIP_EVAL_BEFORE_TRAIN=1

    # Smoke/benchmark profiles exercise the legacy-zmq outer-http fast path by default.
    # Apply before topology forcing so CLI/env overrides for fast-path flags (for example
    # TGSOPD_ZMQ_DRAFT_VERIFY=0 or TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1) are preserved.
    relax_tgsopd_apply_fast_path_defaults

    # 核心拓扑（CLI/env 可覆盖）
    export NUM_GPUS="${NUM_GPUS:-2}"
    export STUDENT_GPUS="${STUDENT_GPUS:-1}"
    export TEACHER_GPU_ID="${TEACHER_GPU_ID:-1}"
    export MINI_BATCH_SIZE=1
    export GLOBAL_BATCH_SIZE=1
    export N_SAMPLES_PER_PROMPT=1
    export MAX_RESP_LENGTH=64
    export NUM_ROLLOUT=1
    if [ "${_smoke_profile}" = "concurrency" ]; then
        export MINI_BATCH_SIZE=4
        export GLOBAL_BATCH_SIZE=4
        export N_SAMPLES_PER_PROMPT=1
        export MAX_RESP_LENGTH=128
        export NUM_ROLLOUT=4
    elif [ "${_smoke_profile}" = "benchmark" ]; then
        export NUM_GPUS="${NUM_GPUS:-4}"
        export STUDENT_GPUS="${STUDENT_GPUS:-3}"
        export ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"
        export ROLLOUT_GPUS="${ROLLOUT_GPUS:-${STUDENT_GPUS}}"
        export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"
        export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"
        export MINI_BATCH_SIZE=6
        export GLOBAL_BATCH_SIZE=6
        export N_SAMPLES_PER_PROMPT=1
        export MAX_RESP_LENGTH=256
        export NUM_ROLLOUT=6
        export TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-10000}"
        relax_tgsopd_apply_fast_path_defaults
        relax_tgsopd_apply_lifecycle_fast_path_defaults
    elif [ "${_smoke_profile}" = "native-chunk-paired-fast" ]; then
        export NUM_GPUS="${NUM_GPUS:-4}"
        export STUDENT_GPUS="${STUDENT_GPUS:-3}"
        export ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"
        export ROLLOUT_GPUS="${ROLLOUT_GPUS:-${STUDENT_GPUS}}"
        export TEACHER_GPU_ID="${TEACHER_GPU_ID:-3}"
        export TGSOPD_NO_COLOCATE="${TGSOPD_NO_COLOCATE:-0}"
        export MINI_BATCH_SIZE=6
        export GLOBAL_BATCH_SIZE=6
        export N_SAMPLES_PER_PROMPT=1
        export MAX_RESP_LENGTH=256
        export NUM_ROLLOUT=6
        export TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-10000}"
        relax_tgsopd_apply_fast_path_defaults
        relax_tgsopd_apply_lifecycle_fast_path_defaults
        relax_tgsopd_apply_native_chunk_paired_fast_defaults
    fi
    export SWANLAB_RUN_SUFFIX="${SWANLAB_RUN_SUFFIX:-smoke}"
    export TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-3000}"

    # 可选 CLI 覆盖（不影响 GPU/batch 拓扑）
    case "${_cli_backend}" in
        triton|fa3|flashinfer)
            export SGLANG_ATTENTION_BACKEND="${_cli_backend}"
            ;;
        "")
            export SGLANG_ATTENTION_BACKEND=triton
            ;;
        *)
            echo "WARNING: [SMOKE] 未知 SGLANG_ATTENTION_BACKEND=${_cli_backend}，回退 triton"
            export SGLANG_ATTENTION_BACKEND=triton
            ;;
    esac

    relax_tgsopd_apply_backend_defaults

    if [ -n "${_cli_max_resp}" ]; then
        export MAX_RESP_LENGTH="${_cli_max_resp}"
    fi
    if [ -n "${_cli_num_rollout}" ]; then
        export NUM_ROLLOUT="${_cli_num_rollout}"
    fi
}

relax_tgsopd_validate_mode() {
    export TGSOPD_MODE="${TGSOPD_MODE:-legacy-zmq}"
    case "${TGSOPD_MODE}" in
        legacy-zmq)
            ;;
        *)
            echo "ERROR: invalid TGSOPD_MODE=${TGSOPD_MODE}; expected legacy-zmq"
            return 1
            ;;
    esac
}

relax_tgsopd_smoke_validate() {
    [ "${SMOKE:-0}" = "1" ] || return 0
    relax_tgsopd_validate_mode || return 1

    local train_iters
    train_iters=$(( NUM_ROLLOUT * MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT / GLOBAL_BATCH_SIZE ))
    echo "[TGSOPD][SMOKE] profile=${TGSOPD_SMOKE_PROFILE:-fast} student_gpus=${STUDENT_GPUS} rbs=${MINI_BATCH_SIZE} gbs=${GLOBAL_BATCH_SIZE} num_rollout=${NUM_ROLLOUT} max_resp=${MAX_RESP_LENGTH} backend=${SGLANG_ATTENTION_BACKEND} train_iters=${train_iters}"

    if [ "${STUDENT_GPUS}" -lt "1" ]; then
        echo "ERROR: [SMOKE] GPU 未对齐（期望 student>=1）。"
        echo "       请使用: SMOKE=1 bash examples/tgsopd/start_all.sh"
        echo "       勿只 export 部分变量；勿混用正式训练默认值。"
        return 1
    fi
    if [ "${MINI_BATCH_SIZE}" != "${GLOBAL_BATCH_SIZE}" ]; then
        echo "ERROR: [SMOKE] batch 未对齐（期望 rbs=gbs，当前 rbs=${MINI_BATCH_SIZE} gbs=${GLOBAL_BATCH_SIZE}）。"
        return 1
    fi
    if [ "${train_iters}" -lt 1 ]; then
        echo "ERROR: [SMOKE] train_iters=${train_iters} < 1（num_rollout×rbs×ns//gbs 须 ≥ 1）"
        return 1
    fi
    case "${SGLANG_ATTENTION_BACKEND}" in
        triton|fa3|flashinfer) ;;
        *)
            echo "ERROR: [SMOKE] 无效 SGLANG_ATTENTION_BACKEND=${SGLANG_ATTENTION_BACKEND}"
            return 1
            ;;
    esac
    return 0
}

# 检测「像冒烟但没开 SMOKE=1」的手动 env，避免误跑 eval / 3 卡正式配置
relax_tgsopd_warn_partial_smoke_env() {
    [ "${SMOKE:-0}" = "1" ] && return 0

    if [ -n "${TGSOPD_SMOKE_PROFILE:-}" ]; then
        echo "ERROR: TGSOPD_SMOKE_PROFILE is set (${TGSOPD_SMOKE_PROFILE}) but SMOKE=1 is missing."
        echo "       TGSOPD_SMOKE_PROFILE only takes effect under SMOKE=1; otherwise eval may run and draft/verify will fail."
        echo "       Use: TGSOPD_RUN_PROFILE=benchmark NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh"
        echo "       Or:  TGSOPD_RUN_PROFILE=benchmark TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast bash examples/tgsopd/start_all.sh"
        return 1
    fi

    local looks_like_smoke=0
    if [ "${NUM_ROLLOUT:-}" = "1" ] && [ "${MAX_RESP_LENGTH:-2048}" -le 128 ]; then
        looks_like_smoke=1
    fi
    if [ "${MINI_BATCH_SIZE:-64}" -le 3 ] && [ "${N_SAMPLES_PER_PROMPT:-4}" = "1" ]; then
        looks_like_smoke=1
    fi

    if [ "${looks_like_smoke}" -eq 1 ]; then
        echo "⚠ 检测到部分冒烟参数（如 NUM_ROLLOUT=1 / MAX_RESP_LENGTH≤128），但未设置 SMOKE=1。"
        echo "  当前 STUDENT_GPUS=${STUDENT_GPUS:-?} MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-?} 可能仍是正式训练默认值。"
        echo "  请改用: SMOKE=1 bash examples/tgsopd/start_all.sh"
        echo "  或: SMOKE=1 SGLANG_ATTENTION_BACKEND=fa3 bash examples/tgsopd/start_all.sh"
    fi
}
