#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# TGSOPD (Teacher Guided Sample On-Policy Distillation) Example
# Qwen3-1.7B + Qwen3-4B (teacher) with step-level top-K masking.
#
# 超参数对齐 /loukang_data/opd/OPD/on_policy_distillation.sh（verl OPD 原始脚本）
#
# 关键差异（与普通 OPD 对比）：
#   - 学生 rollout 在每个 decode step 被教师 top-K mask（而非事后 KL 拉扯）
#   - 教师 + 学生通过 ZMQ 协调器做 step-level token 同步
#   - 教师独立 SGLang server（TP=1）

set -ex
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "[$now] starting TGSOPD example..."

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_DIR="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
export RELAX="${RELAX:-${RELAX_DIR}}"
WORKING_DIR="${WORKING_DIR:-${RELAX_DIR}}"
cd "${RELAX_DIR}"

TEACHER_SGLANG_PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:-}"
if [ -n "${TEACHER_SGLANG_PYTHONPATH}" ] && [ ! -d "${TEACHER_SGLANG_PYTHONPATH}" ]; then
    TEACHER_SGLANG_PYTHONPATH=""
fi

STUDENT_SGLANG_PYTHONPATH="${STUDENT_SGLANG_PYTHONPATH:-${SGLANG_TGSOPD_PY:-}}"
if [ -n "${STUDENT_SGLANG_PYTHONPATH}" ] && [ ! -d "${STUDENT_SGLANG_PYTHONPATH}" ]; then
    STUDENT_SGLANG_PYTHONPATH=""
fi

_relax_filter_pythonpath_entry() {
    local drop="$1"
    local result=""
    local part
    [ -z "${drop}" ] && return 0
    [ -z "${PYTHONPATH:-}" ] && return 0
    IFS=':' read -ra _relax_pythonpath_parts <<< "${PYTHONPATH}"
    for part in "${_relax_pythonpath_parts[@]}"; do
        [ -z "${part}" ] && continue
        [ "${part}" = "${drop}" ] && continue
        result="${result:+${result}:}${part}"
    done
    export PYTHONPATH="${result}"
}

_relax_runtime_env_set_pythonpath() {
    RUNTIME_ENV_JSON="$(RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON}" PYTHONPATH="${PYTHONPATH:-}" python3 - <<'PY'
import json
import os

runtime_env = json.loads(os.environ["RUNTIME_ENV_JSON"])
runtime_env.setdefault("env_vars", {})["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")
print(json.dumps(runtime_env, separators=(",", ":")))
PY
)"
    export RUNTIME_ENV_JSON
}

if [ -n "${TEACHER_SGLANG_PYTHONPATH}" ]; then
    _relax_filter_pythonpath_entry "${TEACHER_SGLANG_PYTHONPATH}"
fi
_relax_filter_pythonpath_entry "/workspace/sglang-tgsopd/python"

# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/detect_nic.sh"
_relax_ensure_socket_ifname
echo "[TGSOPD] GLOO/TP socket ifname: ${GLOO_SOCKET_IFNAME}"

# 日志目录：容器内 /root/logs/tgsopd 对应宿主机 /mnt/sda/ubuntu/zek/logs/tgsopd
TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-/root/logs/tgsopd}"
mkdir -p "${TGSOPD_LOG_DIR}"
export TGSOPD_LOG_DIR
echo "[TGSOPD] log dir: ${TGSOPD_LOG_DIR}"

# 统一 profile 须在读取超参默认值之前强制应用（run 脚本也可被直接调用）
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/smoke_preset.sh"
if ! relax_tgsopd_apply_run_profile; then
    exit 1
fi
if ! relax_tgsopd_warn_partial_smoke_env; then
    exit 1
fi
TGSOPD_MODE="${TGSOPD_MODE:-legacy-zmq}"
if ! relax_tgsopd_validate_mode; then
    exit 1
fi

# Auto-source local environment when not launched via an external entrypoint.
#
# ⚠️ scripts/entrypoint/local.sh 在 source 时会 pkill -9 sglang/ray/python 然后重启 ray。
# 如果你已经在外部启了协调器/教师 SGLang，会被这套 cleanup 杀掉、ray 也会被重启。
#
# 工作流：
#   - 默认（推荐）：什么都不设，协调器 + 教师 SGLang 会在 source local.sh 之后由本脚本
#     自动后台启动（不会被误杀）。
#   - 调试：手动外部启协调器/教师/ray，跑训练时设 KEEP_EXTERNAL_PROCESSES=1
#     SKIP_AUTO_COORDINATOR=1 SKIP_AUTO_TEACHER=1。
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ] && [ -z "${KEEP_EXTERNAL_PROCESSES:-}" ]; then
    if [ -f "${RELAX_DIR}/scripts/entrypoint/local.sh" ]; then
        source "${RELAX_DIR}/scripts/entrypoint/local.sh"
    fi
elif [ -n "${KEEP_EXTERNAL_PROCESSES:-}" ]; then
    echo "[TGSOPD] KEEP_EXTERNAL_PROCESSES=1: 跳过 local.sh cleanup + ray start"
    echo "[TGSOPD] 请确认你已经手动 'ray start --head' 启动 Ray 集群"
    export PYTHONUNBUFFERED=1
    export RELAX="${RELAX:-${RELAX_DIR}}"
    # shellcheck source=/dev/null
    source "${RELAX_DIR}/scripts/entrypoint/prepare_megatron_unified.sh"
    export MEGATRON="${MEGATRON:-${MODEL_DIR:-/workspace}/Megatron-LM-unified}"
    relax_prepare_megatron_unified "${MEGATRON}" || exit 1
    export PYTHONPATH="$(relax_megatron_pythonpath "${RELAX}" "${MEGATRON}")"
    export MODEL_CONFIG_DIR="${RELAX_DIR}/scripts/models"
    export RELAX_ENTRYPOINT_MODE="external"
fi

if [ -n "${STUDENT_SGLANG_PYTHONPATH}" ]; then
    _relax_filter_pythonpath_entry "${STUDENT_SGLANG_PYTHONPATH}"
    export PYTHONPATH="${STUDENT_SGLANG_PYTHONPATH}:${PYTHONPATH:-}"
    if [ -n "${RUNTIME_ENV_JSON:-}" ]; then
        _relax_runtime_env_set_pythonpath
    fi
fi

: "${RUNTIME_ENV_JSON:={\"env_vars\": {\"FLASHINFER_DISABLE_VERSION_CHECK\": \"${FLASHINFER_DISABLE_VERSION_CHECK:-0}\"}}}"

# 复用 TGSOPD 清理 helper（协调器 / 教师端口释放、启动前校验）
# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/cleanup_tgsopd_stale.sh"

MODEL_CONFIG_FILE="${MODEL_CONFIG_FILE:-${MODEL_CONFIG_DIR:-${RELAX_DIR}/scripts/models}/qwen3-1.7B.sh}"
if [ -f "${MODEL_CONFIG_FILE}" ]; then
    # shellcheck source=/dev/null
    source "${MODEL_CONFIG_FILE}"
else
    echo "ERROR: MODEL_CONFIG_FILE not found: ${MODEL_CONFIG_FILE}"
    exit 1
fi

PROJECT_NAME="${PROJECT_NAME:=Relax/dev/tgsopd}"

# ============================================================================
# 模型 / 数据路径（默认 /root，可由 start_all.sh 通过环境变量覆盖）
# ============================================================================
MODEL_DIR="${MODEL_DIR:=/root}"
STUDENT_MODEL="${STUDENT_MODEL:=/hpc_stor01/models/Qwen/Qwen3-1.7B}"
TEACHER_MODEL="${TEACHER_MODEL:=/hpc_stor01/models/Qwen/Qwen3-4B}"
PROMPT_SET="${PROMPT_SET:=${MODEL_DIR}/dapo-math-17k/dapo-math-17k.jsonl}"
EVAL_PROMPT_SET="${EVAL_PROMPT_SET:=${MODEL_DIR}/aime-2024/aime-2024.jsonl}"

# ============================================================================
# 超参数（对齐 on_policy_distillation.sh）
# ============================================================================
if [ "${SMOKE:-0}" = "1" ]; then
    # local.sh / model config 之后再次强制冒烟拓扑（避免中间步骤污染 env）
    relax_tgsopd_apply_run_profile
fi
MAX_VAL_RESP_LENGTH="${MAX_VAL_RESP_LENGTH:-31744}"
# Megatron 要求 global_batch_size % (micro_batch_size * dp_size) == 0
# 否则每卡样本数不是 n_samples_per_prompt 的整数倍（例如 64/3 → batch_size=255 报错）。
_RAW_MINI_BATCH="${MINI_BATCH_SIZE}"
MINI_BATCH_SIZE=$(( (_RAW_MINI_BATCH / STUDENT_GPUS) * STUDENT_GPUS ))
if [ "${MINI_BATCH_SIZE}" -lt "${STUDENT_GPUS}" ]; then
    MINI_BATCH_SIZE="${STUDENT_GPUS}"
fi
if [ "${MINI_BATCH_SIZE}" -ne "${_RAW_MINI_BATCH}" ]; then
    echo "[TGSOPD] rollout-batch-size ${_RAW_MINI_BATCH} 不能被 STUDENT_GPUS=${STUDENT_GPUS} 整除，调整为 ${MINI_BATCH_SIZE}（每轮 $((MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT)) 条样本）"
fi
export MINI_BATCH_SIZE
_RAW_GLOBAL_BATCH="${GLOBAL_BATCH_SIZE:-$((MINI_BATCH_SIZE * 2))}"
GLOBAL_BATCH_SIZE=$(( (_RAW_GLOBAL_BATCH / STUDENT_GPUS) * STUDENT_GPUS ))
if [ "${GLOBAL_BATCH_SIZE}" -lt "${STUDENT_GPUS}" ]; then
    GLOBAL_BATCH_SIZE="${STUDENT_GPUS}"
fi
if [ "${GLOBAL_BATCH_SIZE}" -ne "${_RAW_GLOBAL_BATCH}" ]; then
    echo "[TGSOPD] global-batch-size ${_RAW_GLOBAL_BATCH} 不能被 STUDENT_GPUS=${STUDENT_GPUS} 整除，调整为 ${GLOBAL_BATCH_SIZE}"
fi
export GLOBAL_BATCH_SIZE
TEMPERATURE="${TEMPERATURE:-1.0}"
TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-1.0}"
LOG_PROB_TOP_K="${LOG_PROB_TOP_K:-16}"       # 对齐 OPD 默认 16
LR="${LR:-1e-6}"                              # 对齐 OPD lr=1e-6
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"

case "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" in
    0|1) ;;
    *)
        echo "ERROR: TGSOPD_ZMQ_DRAFT_VERIFY must be 0 or 1, got ${TGSOPD_ZMQ_DRAFT_VERIFY}" >&2
        exit 1
        ;;
esac

if [ "${SMOKE:-0}" = "1" ]; then
    relax_tgsopd_smoke_validate || exit 1
fi

# 评估
TEST_FREQ="${TEST_FREQ:-50}"                  # 对齐 OPD test_freq=50
EVAL_N_SAMPLES="${EVAL_N_SAMPLES:-16}"        # 对齐 val_kwargs.n=16
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.7}"   # 对齐 val_kwargs.temperature=0.7
EVAL_TOP_P="${EVAL_TOP_P:-0.95}"              # 对齐 val_kwargs.top_p=0.95
SKIP_EVAL_BEFORE_TRAIN="${SKIP_EVAL_BEFORE_TRAIN:-1}"  # 1=跳过训练前 AIME eval

# ==========================================================================
# Auto-launched sidecar cleanup
# ==========================================================================
_relax_tgsopd_cleanup_auto_sidecars() {
    [ -n "${KEEP_EXTERNAL_PROCESSES:-}" ] && return 0

    [ -n "${TEACHER_DRAFT_VERIFIER_PID:-}" ] && kill "${TEACHER_DRAFT_VERIFIER_PID}" 2>/dev/null || true
    [ -n "${TEACHER_PID:-}" ] && kill "${TEACHER_PID}" 2>/dev/null || true
    [ -n "${COORD_PID:-}" ] && kill "${COORD_PID}" 2>/dev/null || true
    if [ -n "${TEACHER_PORT:-}" ]; then
        _relax_cleanup_force_free_teacher_port "${TEACHER_PORT}" 2>/dev/null || true
    fi
}
trap _relax_tgsopd_cleanup_auto_sidecars EXIT INT TERM

# ============================================================================
# Step 1: 启动 TGSOPD 协调器（默认自动后台启动）
# ============================================================================
TGSOPD_COORD_PORT="${TGSOPD_COORD_PORT:-29555}"
TGSOPD_COORD_BIND_ENDPOINT="${TGSOPD_COORD_BIND_ENDPOINT:-tcp://0.0.0.0:${TGSOPD_COORD_PORT}}"
TGSOPD_COORD_ADVERTISE_HOST="${TGSOPD_COORD_ADVERTISE_HOST:-${MASTER_ADDR:-127.0.0.1}}"
TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:-tcp://${TGSOPD_COORD_ADVERTISE_HOST}:${TGSOPD_COORD_PORT}}"
export TGSOPD_COORD_PORT TGSOPD_COORD_BIND_ENDPOINT TGSOPD_COORD_ADVERTISE_HOST TGSOPD_COORD_ENDPOINT
TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-5000}"
export TGSOPD_STEP_TIMEOUT_MS
COORD_LOG="${TGSOPD_LOG_DIR}/tgsopd_coord_${now}.log"

if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_COORDINATOR" ]; then
    if nc -z 127.0.0.1 "${TGSOPD_COORD_PORT}" 2>/dev/null; then
        echo "[auto-launch] 协调器端口 ${TGSOPD_COORD_PORT} 被占用，尝试释放..."
        _relax_cleanup_force_free_port "${TGSOPD_COORD_PORT}"
        if ! _relax_cleanup_wait_port_free 127.0.0.1 "${TGSOPD_COORD_PORT}" 15; then
            echo "ERROR: 协调器端口 127.0.0.1:${TGSOPD_COORD_PORT} 仍被占用，无法启动"
            exit 1
        fi
    fi
    echo "[auto-launch] TGSOPD coordinator bind=${TGSOPD_COORD_BIND_ENDPOINT} advertise=${TGSOPD_COORD_ENDPOINT} (background)"
    nohup /usr/bin/python3 "${RELAX_DIR}/examples/tgsopd/start_coordinator.py" \
        --endpoint "${TGSOPD_COORD_BIND_ENDPOINT}" \
        > "${COORD_LOG}" 2>&1 &
    COORD_PID=$!
    echo "[auto-launch] coordinator PID=${COORD_PID}, log=${COORD_LOG}"
    sleep 2
    if ! nc -z 127.0.0.1 "${TGSOPD_COORD_PORT}" 2>/dev/null; then
        echo "ERROR: 协调器启动失败，端口 ${TGSOPD_COORD_PORT} 未监听"
        tail -n 30 "${COORD_LOG}" 2>/dev/null || true
        exit 1
    fi
    if ! pgrep -f "start_coordinator.py.*${TGSOPD_COORD_BIND_ENDPOINT}" > /dev/null; then
        echo "ERROR: 协调器进程已退出"
        tail -n 30 "${COORD_LOG}" 2>/dev/null || true
        exit 1
    fi
    echo "[auto-launch] coordinator is listening on ${TGSOPD_COORD_ENDPOINT}"
fi

# ============================================================================
# Step 2: 启动教师 SGLang server（独立进程，TP=1）
# ============================================================================
TEACHER_HOST="${TEACHER_HOST:-127.0.0.1}"
TEACHER_PORT="${TEACHER_PORT:-30010}"
TEACHER_TP="${TEACHER_TP:-1}"
# 教师默认独占最后一张 GPU（3 卡学生时 → GPU 3），避免与学生 rollout 抢 GPU 0
TEACHER_GPU_ID="${TEACHER_GPU_ID:-${STUDENT_GPUS}}"
TEACHER_MEM_FRACTION_STATIC="${TEACHER_MEM_FRACTION_STATIC:-0.75}"
TEACHER_LOG="${TGSOPD_LOG_DIR}/tgsopd_teacher_${now}.log"
TEACHER_DRAFT_VERIFIER_LOG="${TGSOPD_LOG_DIR}/tgsopd_zmq_draft_teacher_${now}.log"

# SGLang attention 后端：triton（默认，Ampere 稳）| fa3 | flashinfer（需 flashinfer≥0.6.4）
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-triton}"
case "${SGLANG_ATTENTION_BACKEND}" in
    triton|fa3|flashinfer) ;;
    *)
        echo "ERROR: SGLANG_ATTENTION_BACKEND 只能是 triton、fa3 或 flashinfer，当前: ${SGLANG_ATTENTION_BACKEND}"
        exit 1
        ;;
esac
TEACHER_SGLANG_EXTRA_ARGS=(--attention-backend "${SGLANG_ATTENTION_BACKEND}")
# 非 flashinfer 时采样用 pytorch，避免 flashinfer 版本检查 / 依赖冲突
if [ "${SGLANG_ATTENTION_BACKEND}" != "flashinfer" ]; then
    TEACHER_SGLANG_EXTRA_ARGS+=(--sampling-backend pytorch)
fi

if [ "${TGSOPD_MODE}" = "legacy-zmq" ] && [ -z "$SKIP_AUTO_TEACHER" ]; then
    if nc -z "${TEACHER_HOST}" "${TEACHER_PORT}" 2>/dev/null; then
        echo "[auto-launch] teacher port ${TEACHER_HOST}:${TEACHER_PORT} is occupied, restarting teacher SGLang..."
        _relax_cleanup_force_free_teacher_port "${TEACHER_PORT}"
        if ! _relax_cleanup_wait_port_free "${TEACHER_HOST}" "${TEACHER_PORT}" 30; then
            echo "ERROR: 教师端口 ${TEACHER_HOST}:${TEACHER_PORT} 仍被占用，无法启动"
            exit 1
        fi
    fi
    echo "[auto-launch] teacher SGLang server at ${TEACHER_HOST}:${TEACHER_PORT} (tp=${TEACHER_TP}, gpu=${TEACHER_GPU_ID}, mem=${TEACHER_MEM_FRACTION_STATIC}, attention=${SGLANG_ATTENTION_BACKEND})"
    # 关键 env：让教师 SGLang 子进程内的 LP 知道协调器 endpoint + role；CUDA_VISIBLE_DEVICES 绑定独占 GPU
    TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT}" \
    TGSOPD_ROLE=teacher \
    TGSOPD_STEP_TIMEOUT_MS="${TGSOPD_STEP_TIMEOUT_MS:-5000}" \
    CUDA_VISIBLE_DEVICES="${TEACHER_GPU_ID}" \
    PYTHONPATH="${TEACHER_SGLANG_PYTHONPATH:+${TEACHER_SGLANG_PYTHONPATH}:}${PYTHONPATH:-}" \
    nohup /usr/bin/python3 -m sglang.launch_server \
        --model-path "${TEACHER_MODEL}" \
        --enable-custom-logit-processor \
        --tp-size "${TEACHER_TP}" \
        --port "${TEACHER_PORT}" \
        --mem-fraction-static "${TEACHER_MEM_FRACTION_STATIC}" \
        "${TEACHER_SGLANG_EXTRA_ARGS[@]}" \
        > "${TEACHER_LOG}" 2>&1 &
    TEACHER_PID=$!
    echo "[auto-launch] teacher PID=${TEACHER_PID}, log=${TEACHER_LOG}"

    echo "[auto-launch] waiting for teacher server healthy..."
    TEACHER_HEALTHY=0
    for i in {1..60}; do
        if curl -s "http://${TEACHER_HOST}:${TEACHER_PORT}/health_generate" >/dev/null 2>&1; then
            echo "[auto-launch] teacher server is healthy."
            TEACHER_HEALTHY=1
            break
        fi
        if ! kill -0 "${TEACHER_PID}" 2>/dev/null; then
            echo "ERROR: 教师 SGLang 进程已退出（可能显存不足 OOM）"
            tail -n 40 "${TEACHER_LOG}" 2>/dev/null || true
            exit 1
        fi
        sleep 5
    done
    if [ "${TEACHER_HEALTHY}" -ne 1 ]; then
        echo "ERROR: 教师 SGLang 在 300 秒内未就绪，请检查 ${TEACHER_LOG}"
        tail -n 40 "${TEACHER_LOG}" 2>/dev/null || true
        exit 1
    fi
fi

if [ "${TGSOPD_MODE}" = "legacy-zmq" ] \
    && [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ] \
    && [ -z "${SKIP_AUTO_TEACHER:-}" ]; then
    TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS=()
    if [ "${TGSOPD_ZMQ_DRAFT_IDS_ONLY_CONSISTENCY_CHECK:-0}" = "1" ]; then
        TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--ids-only-consistency-check)
    fi
    if [ "${TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY:-0}" = "1" ]; then
        TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS+=(--disable-ids-only)
    fi
    pkill -9 -f 'relax.algorithms.tgsopd.zmq_draft_teacher_verify' 2>/dev/null || true
    echo "[auto-launch] ZMQ draft teacher verifier at ${TGSOPD_COORD_ENDPOINT} using http://${TEACHER_HOST}:${TEACHER_PORT}"
    PYTHONPATH="${RELAX_DIR}:${PYTHONPATH:-}" \
    nohup /usr/bin/python3 -m relax.algorithms.tgsopd.zmq_draft_teacher_verify \
        --coord-endpoint "${TGSOPD_COORD_ENDPOINT}" \
        --teacher-url "http://${TEACHER_HOST}:${TEACHER_PORT}" \
        --top-k "${LOG_PROB_TOP_K}" \
        --timeout-ms "${TGSOPD_STEP_TIMEOUT_MS:-5000}" \
        --concurrency "${TGSOPD_ZMQ_DRAFT_TEACHER_CONCURRENCY:-2}" \
        "${TGSOPD_ZMQ_DRAFT_TEACHER_EXTRA_ARGS[@]}" \
        > "${TEACHER_DRAFT_VERIFIER_LOG}" 2>&1 &
    TEACHER_DRAFT_VERIFIER_PID=$!
    echo "[auto-launch] ZMQ draft teacher verifier PID=${TEACHER_DRAFT_VERIFIER_PID}, log=${TEACHER_DRAFT_VERIFIER_LOG}"
fi
# ============================================================================
# Step 3: 学生 Rollout / 训练参数（对齐 OPD verl 脚本）
# ============================================================================
CKPT_ARGS=(
    --hf-checkpoint "${STUDENT_MODEL}"
    --ref-load "${STUDENT_MODEL}"
    --megatron-to-hf-mode bridge
)

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rollout-shuffle

    --rm-type dapo
    --reward-key score

    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${MINI_BATCH_SIZE}"            # 对齐 MINI_BATCH_SIZE=64
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"     # 对齐 N_RESPONSES=4
    --rollout-max-response-len "${MAX_RESP_LENGTH}"       # 对齐 MAX_RESP_LENGTH=7168
    --rollout-temperature "${TEMPERATURE}"               # 对齐 TEMPERATURE=1.0

    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --balance-data
    --use-fault-tolerance
)

# === TGSOPD 关键参数 ===
TGSOPD_ARGS=(
    --use-tgsopd
    --tgsopd-mode "${TGSOPD_MODE}"
    --tgsopd-top-k "${LOG_PROB_TOP_K}"                    # 对齐 LOG_PROB_TOP_K=16
    --tgsopd-teacher-temperature "${TEACHER_TEMPERATURE}"  # 对齐 TEACHER_TEMPERATURE=1.0
    --tgsopd-coord-endpoint "${TGSOPD_COORD_ENDPOINT}"
    --tgsopd-teacher-router-url "http://${TEACHER_HOST}:${TEACHER_PORT}"
    --tgsopd-teacher-load "${TEACHER_MODEL}"
    --tgsopd-step-timeout-ms "${TGSOPD_STEP_TIMEOUT_MS:-5000}"
    --tgsopd-teacher-drain-timeout-s "${TGSOPD_TEACHER_DRAIN_TIMEOUT_S:-60}"
)

if [ "${TGSOPD_PAIRED_SCHEDULER:-0}" = "1" ]; then
    TGSOPD_ARGS+=(--tgsopd-paired-scheduler)
fi
if [ -n "${TGSOPD_PAIRED_BACKEND_FUNCTION_PATH:-}" ]; then
    TGSOPD_ARGS+=(--tgsopd-paired-backend-function-path "${TGSOPD_PAIRED_BACKEND_FUNCTION_PATH}")
fi
if [ -n "${TGSOPD_PAIRED_STUDENT_WORKER_URL:-}" ]; then
    TGSOPD_ARGS+=(--tgsopd-paired-student-worker-url "${TGSOPD_PAIRED_STUDENT_WORKER_URL}")
fi

if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ] && [ "${TGSOPD_MODE}" != "legacy-zmq" ]; then
    echo "[TGSOPD][ERROR] TGSOPD_ZMQ_DRAFT_VERIFY=1 requires TGSOPD_MODE=legacy-zmq; got TGSOPD_MODE=${TGSOPD_MODE}" >&2
    exit 1
fi

if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then
    TGSOPD_ZMQ_DRAFT_MODE="${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}"
    if [ "${TGSOPD_ZMQ_DRAFT_MODE}" != "outer-http" ]; then
        echo "[TGSOPD][ERROR] TGSOPD_ZMQ_DRAFT_MODE=${TGSOPD_ZMQ_DRAFT_MODE} is no longer supported; expected outer-http" >&2
        exit 1
    fi
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-verify)
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-mode "${TGSOPD_ZMQ_DRAFT_MODE}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-len "${TGSOPD_ZMQ_DRAFT_LEN:-32}")
    [ -n "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-adaptive-min-len "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN}")
    [ -n "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-adaptive-max-len "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN}")
    [ -n "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-adaptive-step "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP}")
    [ -n "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-adaptive-policy "${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY}")
    [ -n "${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-target-accepted-per-call "${TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL}")
    [ -n "${TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-latency-backoff-ms "${TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS}")
    if [ "${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}" = "1" ]; then
        TGSOPD_ARGS+=(--tgsopd-zmq-draft-direct-worker)
    fi
    if [ "${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" = "1" ]; then
        TGSOPD_ARGS+=(--tgsopd-zmq-draft-stateful-session)
    fi
    if [ "${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}" = "1" ]; then
        TGSOPD_ARGS+=(--tgsopd-zmq-draft-one-step-prefetch)
    fi
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-teacher-url "http://${TEACHER_HOST}:${TEACHER_PORT}")
    CUSTOM_GENERATE_FUNCTION_PATH="relax.algorithms.tgsopd.zmq_draft_verify_generate.generate_zmq_draft_verify_tgsopd"
    echo "[TGSOPD] legacy-zmq draft-verify topology: outer-http uses rollout SGLang router /generate + teacher verifier"
fi

# === 复用现有 OPD KL loss 路径 ===
# fanout 后的教师 logprob 被写到 sample.teacher_log_probs，
# 由 apply_opd_kl_to_advantages 直接计算 OPD KL，作为 reward 注入 advantage。
OPD_KL_COEF="${OPD_KL_COEF:-1.0}"
OPD_REUSE_ARGS=(
    --use-opd
    --opd-type sglang
    --opd-kl-coef "${OPD_KL_COEF}"
    --opd-log-prob-top-k "${LOG_PROB_TOP_K}"              # 对齐 LOG_PROB_TOP_K=16
    --rm-url "http://${TEACHER_HOST}:${TEACHER_PORT}/generate"
)

EVAL_ARGS=()
if [ "${SMOKE:-0}" = "1" ] || [ "${SKIP_ALL_EVAL:-0}" = "1" ]; then
    # 冒烟 / 调试：不传 eval 数据集与 eval-interval，彻底跳过训练前 AIME 与训练中 eval
    EVAL_ARGS=(--skip-eval-before-train)
    echo "[TGSOPD] SMOKE/SKIP_ALL_EVAL: skip all eval (no eval-prompt-data, no eval-interval)"
else
    EVAL_ARGS=(
        --eval-interval "${TEST_FREQ}"                # 对齐 test_freq=50
        --eval-prompt-data aime "${EVAL_PROMPT_SET}"
        --n-samples-per-eval-prompt "${EVAL_N_SAMPLES}"   # 对齐 val_kwargs.n=16
        --eval-max-response-len "${MAX_VAL_RESP_LENGTH}"  # 对齐 MAX_VAL_RESP_LENGTH=31744
        --eval-top-p "${EVAL_TOP_P}"                      # 对齐 val_kwargs.top_p=0.95
    )
    # 训练前 eval：默认开启（对齐 OPD val_before_train=True）；SKIP_EVAL_BEFORE_TRAIN=1 跳过
    if [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
        EVAL_ARGS+=(--skip-eval-before-train)
    fi
    echo "[TGSOPD] skip-eval-before-train=${SKIP_EVAL_BEFORE_TRAIN} (1=跳过训练前 AIME eval)"
fi

PERF_ARGS=(
    --tensor-model-parallel-size 1                        # 对齐 PARALLEL_SIZE=1
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1

    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1

    --use-dynamic-batch-size
    --max-tokens-per-gpu 9216
)

# === GRPO loss 配置（对齐 OPD: USE_KL=False，但保留 KL 通路系数=0）===
GRPO_ARGS=(
    --advantage-estimator grpo
    --use-kl-loss
    --kl-loss-coef 0.0
    --kl-loss-type low_var_kl
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR}"                                          # 对齐 OPD lr=1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
)

SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.8}"
SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-consistent_hashing}"
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
    --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND}"
    --sglang-router-policy "${SGLANG_ROUTER_POLICY}"
)
if [ "${SGLANG_ATTENTION_BACKEND}" != "flashinfer" ]; then
    SGLANG_ARGS+=(--sglang-sampling-backend pytorch)
fi

CUSTOM_GENERATE_ARGS=()
if [ -n "${CUSTOM_GENERATE_FUNCTION_PATH:-}" ]; then
    CUSTOM_GENERATE_ARGS+=(--custom-generate-function-path "${CUSTOM_GENERATE_FUNCTION_PATH}")
fi

# Ray Serve 默认 8000；宿主机 Jitsi 等常占用该端口，可通过 SERVE_PORT 覆盖
SERVE_PORT="${SERVE_PORT:-18080}"
echo "[TGSOPD] Ray Serve port: ${SERVE_PORT}"

# SwanLab / TensorBoard 实验名：师生模型名 + 关键超参，不含时间戳
_sanitize_run_tag() {
    echo "$1" | tr ' /' '__' | sed 's/[^a-zA-Z0-9._-]/-/g' | sed 's/--*/-/g'
}
_model_short_name() {
    _sanitize_run_tag "$(basename "$1")"
}
_build_experiment_name() {
    local stu_tag tch_tag data_tag name
    stu_tag="$(_model_short_name "${STUDENT_MODEL}")"
    tch_tag="$(_model_short_name "${TEACHER_MODEL}")"
    data_tag="$(_model_short_name "${PROMPT_SET}")"
    data_tag="${data_tag%.jsonl}"
    name="stu-${stu_tag}_tch-${tch_tag}_data-${data_tag}"
    name="${name}_k${LOG_PROB_TOP_K}_lr${LR}_rbs${MINI_BATCH_SIZE}_ns${N_SAMPLES_PER_PROMPT}"
    name="${name}_gbs${GLOBAL_BATCH_SIZE}_resp${MAX_RESP_LENGTH}_T${TEMPERATURE}_tt${TEACHER_TEMPERATURE}"
    name="${name}_opd${OPD_KL_COEF:-1.0}_sg${STUDENT_GPUS:-3}"
    if [ -n "${SWANLAB_RUN_SUFFIX:-}" ]; then
        name="${name}_${SWANLAB_RUN_SUFFIX}"
    fi
    echo "${name}"
}
_build_swanlab_description() {
    local stu_tag tch_tag data_tag
    stu_tag="$(_model_short_name "${STUDENT_MODEL}")"
    tch_tag="$(_model_short_name "${TEACHER_MODEL}")"
    data_tag="$(_model_short_name "${PROMPT_SET}")"
    data_tag="${data_tag%.jsonl}"
    cat <<EOF
TGSOPD+OPD | student=${stu_tag} | teacher=${tch_tag} | data=${data_tag} | k=${LOG_PROB_TOP_K} | lr=${LR} | rbs=${MINI_BATCH_SIZE} | ns=${N_SAMPLES_PER_PROMPT} | gbs=${GLOBAL_BATCH_SIZE} | max_resp=${MAX_RESP_LENGTH} | T=${TEMPERATURE} | tch_T=${TEACHER_TEMPERATURE} | opd_kl=${OPD_KL_COEF:-1.0} | student_gpus=${STUDENT_GPUS:-3} | eval_n=${EVAL_N_SAMPLES} | num_rollout=${NUM_ROLLOUT}
EOF
}
EXPERIMENT_NAME="${SWANLAB_EXPERIMENT_NAME:-$(_build_experiment_name)}"
SWANLAB_DESCRIPTION="${SWANLAB_DESCRIPTION:-$(_build_swanlab_description)}"
echo "[TGSOPD] SwanLab experiment: ${EXPERIMENT_NAME}"
echo "[TGSOPD] SwanLab description: ${SWANLAB_DESCRIPTION}"

WANDB_ARGS=(
    --use-clearml
    --use-metrics-service
    --serve-port "${SERVE_PORT}"
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXPERIMENT_NAME}"
)

# === SwanLab 上报（对齐 verl OPD trainer.logger=['console','swanlab']）===
# 启用方式：export USE_SWANLAB=1 + SWANLAB_API_KEY=<key>（也可命令行覆盖）
# 关闭：默认 USE_SWANLAB 未设置 → SWANLAB_ARGS 为空，不影响 wandb / tensorboard。
SWANLAB_LOGDIR="${SWANLAB_LOGDIR:-${TGSOPD_LOG_DIR}/swanlab}"
_swanlab_sync_fallback() {
    if [ "${USE_SWANLAB:-0}" != "1" ] || [ "${SWANLAB_MODE:-cloud}" != "cloud" ]; then
        return 0
    fi
    local swanlog_root="${SWANLAB_LOGDIR}/swanlog"
    if [ ! -d "${swanlog_root}" ]; then
        return 0
    fi
    if ! python3 -c "import swanlab" 2>/dev/null; then
        echo "[TGSOPD] SwanLab sync fallback skipped: swanlab not installed"
        return 0
    fi
    local latest_run=""
    latest_run="$(find "${swanlog_root}" -maxdepth 1 -type d -name 'run-*' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
    if [ -z "${latest_run}" ]; then
        return 0
    fi
    echo "[TGSOPD] SwanLab sync fallback: ${latest_run}"
    python3 -m swanlab sync "${latest_run}" || echo "[TGSOPD] ⚠ SwanLab sync fallback failed (check network / SWANLAB_API_KEY)"
}
SWANLAB_ARGS=()
if [ "${USE_SWANLAB:-0}" = "1" ]; then
    SWANLAB_ARGS=(
        --use-swanlab
        --swanlab-project "${SWANLAB_PROJECT:-${PROJECT_NAME}}"
        --swanlab-experiment-name "${SWANLAB_EXPERIMENT_NAME:-${EXPERIMENT_NAME}}"
        --swanlab-mode "${SWANLAB_MODE:-cloud}"
    )
    [ -n "${SWANLAB_API_KEY:-}" ] && SWANLAB_ARGS+=(--swanlab-api-key "${SWANLAB_API_KEY}")
    [ -n "${SWANLAB_WORKSPACE:-}" ] && SWANLAB_ARGS+=(--swanlab-workspace "${SWANLAB_WORKSPACE}")
    SWANLAB_ARGS+=(--swanlab-logdir "${SWANLAB_LOGDIR}")
    [ -n "${SWANLAB_DESCRIPTION:-}" ] && SWANLAB_ARGS+=(--swanlab-description "${SWANLAB_DESCRIPTION}")
    mkdir -p "${SWANLAB_LOGDIR}"
fi

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

# ============================================================================
# Step 4: 启动 Relax 训练（对齐 OPD trainer.n_gpus_per_node=4 + colocate）
# ============================================================================
echo "[$(date)] starting Relax training (use-tgsopd=True)..."

MODE=${MODE:-"sync"}
# 对齐 OPD trainer.n_gpus_per_node=4：actor + rollout colocate 在 4 张卡上
# 剩下的 GPU 给教师 SGLang server（1.5B 教师 TP=1 用 1 张卡）
STUDENT_GPUS="${STUDENT_GPUS:-3}"
	ACTOR_GPUS="${ACTOR_GPUS:-${STUDENT_GPUS}}"

if [ "${MODE}" = "sync" ]; then
	if [ "${TGSOPD_NO_COLOCATE:-0}" = "1" ]; then
		_COLO_FLAG=""
		_RESOURCE='{"actor": [1, ${ACTOR_GPUS}], "rollout": [1, ${STUDENT_GPUS}]}'
	else
		_COLO_FLAG="--colocate"
		_RESOURCE='{"actor": [1, ${STUDENT_GPUS}], "rollout": [1, ${STUDENT_GPUS}]}'
	fi
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOB_ADDRESS:-http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT:-8265}}" \
        --working-dir "${WORKING_DIR}" \
        --runtime-env-json="${RUNTIME_ENV_JSON}" \
        -- python3 -m relax.entrypoints.train \
        --resource "${_RESOURCE}" \
        --max-staleness 0 \
        --num-data-storage-units 1 \
        ${_COLO_FLAG} \
        "${MODEL_ARGS[@]}" \
        "${CKPT_ARGS[@]}" \
        "${ROLLOUT_ARGS[@]}" \
        "${TGSOPD_ARGS[@]}" \
        "${OPD_REUSE_ARGS[@]}" \
        "${OPTIMIZER_ARGS[@]}" \
        "${GRPO_ARGS[@]}" \
        "${WANDB_ARGS[@]}" \
        "${SWANLAB_ARGS[@]}" \
        "${PERF_ARGS[@]}" \
        "${EVAL_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${CUSTOM_GENERATE_ARGS[@]}" \
        "${MISC_ARGS[@]}" \
        2>&1 | tee "${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-${now}.log"
elif [ "${MODE}" = "async" ]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOB_ADDRESS:-http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT:-8265}}" \
        --working-dir "${WORKING_DIR}" \
        --runtime-env-json="${RUNTIME_ENV_JSON}" \
        -- python3 -m relax.entrypoints.train \
        --resource '{"actor": [1, 2], "rollout": [1, 4], "reference": [1, 1], "actor_fwd": [1, 1], "advantages": [1, 0]}' \
        --max-staleness 2 \
        --num-data-storage-units 1 \
        --num-iters-per-train-update 8 \
        --ref-actor-config '{"tensor_model_parallel_size": 1, "max_tokens_per_gpu": 16384, "sequence_parallel": false, "only_load_weight": true}' \
        --fully-async \
        "${MODEL_ARGS[@]}" \
        "${CKPT_ARGS[@]}" \
        "${ROLLOUT_ARGS[@]}" \
        "${TGSOPD_ARGS[@]}" \
        "${OPD_REUSE_ARGS[@]}" \
        "${OPTIMIZER_ARGS[@]}" \
        "${GRPO_ARGS[@]}" \
        "${WANDB_ARGS[@]}" \
        "${SWANLAB_ARGS[@]}" \
        "${PERF_ARGS[@]}" \
        "${EVAL_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${CUSTOM_GENERATE_ARGS[@]}" \
        "${MISC_ARGS[@]}" \
        2>&1 | tee "${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-async-${now}.log"
else
    echo "Unknown MODE: ${MODE}. Use 'sync' or 'async'."
    exit 1
fi

_swanlab_sync_fallback
