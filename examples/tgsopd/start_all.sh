#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# TGSOPD 一键启动入口（超参数对齐 /loukang_data/opd/OPD/on_policy_distillation.sh）。
#
# 默认配置：
#   学生：Qwen3-1.7B
#   教师：Qwen3-4B（TEACHER_TP=1）
#   数据：dapo-math-17k.jsonl
#
# 在容器内直接执行即可。正式训练默认 4 卡 colocate：actor/student/rollout 共用 3 张训练卡，teacher 独占 GPU 3。
# 默认 fast path：outer-http draft32 + risk-aware two_speed + tail-aware scheduler。
#   cd /workspace/Relax && bash examples/tgsopd/start_all.sh
#
# 首次使用 SwanLab 请先设置 API Key（勿提交到 git）：
#   export SWANLAB_API_KEY=你的密钥
#   或写入 examples/tgsopd/secrets.env（已被 .gitignore 忽略）
#
# TGSOPD_RUN_PROFILE 一键切换（默认 train，所以正式训练不用额外设置）：
#   bash examples/tgsopd/start_all.sh                               # 默认最快正式训练：tail-aware two_speed colocate
#   TGSOPD_RUN_PROFILE=smoke bash examples/tgsopd/start_all.sh      # 极速冒烟（1+1 卡、triton、跳过 eval）
#   TGSOPD_RUN_PROFILE=benchmark NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh  # 四卡 8-step benchmark
#   TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh  # benchmark tail-aware 对照
#   TGSOPD_RUN_PROFILE=benchmark TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast bash examples/tgsopd/start_all.sh  # native chunk paired fast preset（显式 opt-in）
#
# 覆盖单项配置示例：
#   SGLANG_ATTENTION_BACKEND=flashinfer bash examples/tgsopd/start_all.sh
#   TGSOPD_RUN_PROFILE=smoke MAX_RESP_LENGTH=128 bash examples/tgsopd/start_all.sh
#   TGSOPD_ZMQ_DRAFT_VERIFY=0 bash examples/tgsopd/start_all.sh  # strict per-token baseline
#   TGSOPD_ZMQ_DRAFT_TAIL_AWARE=0 bash examples/tgsopd/start_all.sh  # risk-aware two_speed（关闭 tail-aware）
#   TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32 bash examples/tgsopd/start_all.sh  # fixed draft32 对照
#   TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 bash examples/tgsopd/start_all.sh  # tail-aware two_speed（显式写法，等价默认）
#
# 正式训练长 response 常用覆盖（不新增 profile，仍使用 TGSOPD_RUN_PROFILE=train）：
#   MAX_TOKENS_PER_GPU=16384 LOG_PROBS_MAX_TOKENS_PER_GPU=32768 bash examples/tgsopd/start_all.sh
#   TGSOPD_NO_COLOCATE=1 STUDENT_GPUS=2 ACTOR_GPUS=1 ROLLOUT_GPUS=2 bash examples/tgsopd/start_all.sh  # 回退 no-colocate
#   MODE=async ASYNC_RESOURCE_JSON='{"actor":[1,2],"rollout":[1,1],"reference":[1,0],"actor_fwd":[1,0],"advantages":[1,0]}' bash examples/tgsopd/start_all.sh
#
# 调试模式（外部启协调器/教师 server）见 README.md "调试模式"。

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_DIR="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/detect_nic.sh"
_relax_ensure_socket_ifname

# 可选本地密钥（SWANLAB_API_KEY 等），不提交 git
if [ -f "${SCRIPT_DIR}/secrets.env" ]; then
    # shellcheck source=/dev/null
    source "${SCRIPT_DIR}/secrets.env"
fi

# ============================================================================
# Ray 端口（须在清理之前设置；host 网络下宿主机 Redis 常占 6379）
# ============================================================================
# GCS 端口：ray start --port
RELAX_RAY_REDIS_PORT="${RELAX_RAY_REDIS_PORT:-6380}"
# Dashboard / ray job submit 端口
RELAX_RAY_DASHBOARD_PORT="${RELAX_RAY_DASHBOARD_PORT:-8265}"
# Ray client 端口
RELAX_RAY_CLIENT_PORT="${RELAX_RAY_CLIENT_PORT:-10001}"
RELAX_RAY_PORTS="${RELAX_RAY_PORTS:-${RELAX_RAY_REDIS_PORT} ${RELAX_RAY_DASHBOARD_PORT} ${RELAX_RAY_CLIENT_PORT}}"
# ray job list / ray status 默认连 Dashboard（勿用 6379/6380 GCS 端口）
RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT}}"
RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS:-${RAY_ADDRESS}}"
export RELAX_RAY_REDIS_PORT RELAX_RAY_DASHBOARD_PORT RELAX_RAY_CLIENT_PORT
export RELAX_RAY_PORTS RAY_ADDRESS RAY_JOB_ADDRESS

# TGSOPD 协调器（默认 tcp：Ray worker 与主进程共享 ipc:///tmp 易失效）
TGSOPD_COORD_PORT="${TGSOPD_COORD_PORT:-29555}"
TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:-tcp://127.0.0.1:${TGSOPD_COORD_PORT}}"
export TGSOPD_COORD_PORT TGSOPD_COORD_ENDPOINT

# 统一 profile 须先应用拓扑/fast-path 预设。
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/smoke_preset.sh"
if ! relax_tgsopd_apply_run_profile; then
    exit 1
fi
if ! relax_tgsopd_validate_mode; then
    exit 1
fi
if ! relax_tgsopd_warn_partial_smoke_env; then
    exit 1
fi

# ============================================================================
# 启动前清理上一轮残留（Ray job / Serve / 协调器 / SGLang）
# ============================================================================
# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/cleanup_tgsopd_stale.sh"

# 默认 29555（避开 VS Code/Cursor extensionHost 常占用的 19555）
if ! relax_resolve_tgsopd_coord_port "${TGSOPD_COORD_PORT}" 30; then
    echo "❌ 找不到可用协调器端口，请 export TGSOPD_COORD_PORT=29655 后重试"
    exit 1
fi

if [ "${SKIP_TGSOPD_CLEANUP:-0}" != "1" ] && [ -z "${KEEP_EXTERNAL_PROCESSES:-}" ]; then
    if ! relax_cleanup_tgsopd_stale; then
        echo "❌ 启动前清理未完成。常见原因：协调器端口被占用 / 旧 Ray 未停干净。"
        echo "   可尝试：export TGSOPD_COORD_PORT=29655 && bash examples/tgsopd/start_all.sh"
        exit 1
    fi
    export RELAX_FORCE_FRESH_RAY=1
else
    echo "跳过 TGSOPD 启动前清理 (SKIP_TGSOPD_CLEANUP=${SKIP_TGSOPD_CLEANUP:-0}, KEEP_EXTERNAL_PROCESSES=${KEEP_EXTERNAL_PROCESSES:-})"
    echo "⚠ 若上一轮训练仍在跑，新 job 会与旧 Serve/Actor 冲突并导致 ray.kill 报错"
fi

# ============================================================================
# 默认路径 / GPU / 日志 / 后端
# ============================================================================
MODEL_DIR="${MODEL_DIR:-/workspace}"

if [ "${SMOKE:-0}" = "1" ]; then
    echo "[SMOKE] 启用极速冒烟模式（强制小拓扑、跳过 eval；backend 默认 triton，可 CLI 覆盖）"
fi
# 对齐 OPD: ACTOR_MODEL_PATH=model/Qwen3-1.7B
STUDENT_MODEL="${STUDENT_MODEL:-/hpc_stor01/models/Qwen/Qwen3-1.7B}"
# 对齐 OPD: REWARD_MODEL_PATH=model/Qwen3-4B
TEACHER_MODEL="${TEACHER_MODEL:-/hpc_stor01/models/Qwen/Qwen3-4B}"
# 训练 / 评估数据
PROMPT_SET="${PROMPT_SET:-${MODEL_DIR}/dapo-math-17k/dapo-math-17k.jsonl}"
EVAL_PROMPT_SET="${EVAL_PROMPT_SET:-${MODEL_DIR}/aime-2024/aime-2024.jsonl}"

# 教师 SGLang server（TP=1）
TEACHER_HOST="${TEACHER_HOST:-127.0.0.1}"
TEACHER_PORT="${TEACHER_PORT:-30010}"
TEACHER_TP="${TEACHER_TP:-1}"
# 教师独占 GPU：正式训练默认 GPU 3（2 卡 rollout/student + 1 卡 actor + 1 卡 teacher）
TEACHER_GPU_ID="${TEACHER_GPU_ID:-${STUDENT_GPUS}}"
# 教师独占整卡时可设高一些；若与学生共卡请调低（如 0.45）
TEACHER_MEM_FRACTION_STATIC="${TEACHER_MEM_FRACTION_STATIC:-0.75}"
# 日志目录（容器 /root = 宿主机 /mnt/sda/ubuntu/zek）；默认按 run profile 分目录，便于区分 train/smoke/benchmark。
TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-${MODEL_DIR}/logs/tgsopd/${TGSOPD_RUN_PROFILE}}"
# SwanLab 本地日志（持久化，便于 finish 失败时 swanlab sync 兜底）
SWANLAB_LOGDIR="${SWANLAB_LOGDIR:-${TGSOPD_LOG_DIR}/swanlab}"
# Megatron-LM：自动合并 /root（bridge+core）与 /workspace（training/tokenizer）
MEGATRON="${MEGATRON:-${MODEL_DIR}/Megatron-LM-unified}"
# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/prepare_megatron_unified.sh"
if ! relax_prepare_megatron_unified "${MEGATRON}"; then
    echo "✗ 无法准备 Megatron-LM-unified，请检查 /root/Megatron-LM 与 ${MODEL_DIR}/Megatron-LM"
    exit 1
fi
# Ray Serve 端口（Metrics Service）；避开宿主机 Jitsi 占用的 8000
SERVE_PORT="${SERVE_PORT:-18080}"
# 实验 / 指标项目名（SwanLab 项目名不允许 `/`，用 `-` 代替）
PROJECT_NAME="${PROJECT_NAME:-Relax-dev-tgsopd}"

# ============================================================================
# SwanLab 上报（默认启用；关闭：USE_SWANLAB=0 bash examples/tgsopd/start_all.sh）
# ============================================================================
USE_SWANLAB="${USE_SWANLAB:-1}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-${PROJECT_NAME}}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

# ============================================================================
# Sanity check
# ============================================================================
echo "================================================================"
if [ "${SMOKE:-0}" = "1" ]; then
    echo "TGSOPD 一键启动（SMOKE 极速冒烟）"
else
    echo "TGSOPD 一键启动（超参数对齐 OPD verl）"
fi
echo "================================================================"
echo "  run profile:             ${TGSOPD_RUN_PROFILE}"
echo "  学生模型 (student):      ${STUDENT_MODEL}"
echo "  教师模型 (teacher):      ${TEACHER_MODEL}"
echo "  训练数据 (prompt-data):  ${PROMPT_SET}"
echo "  评估数据 (eval-data):    ${EVAL_PROMPT_SET}"
echo "  教师 SGLang server:      ${TEACHER_HOST}:${TEACHER_PORT} (tp=${TEACHER_TP}, gpu=${TEACHER_GPU_ID}, mem=${TEACHER_MEM_FRACTION_STATIC})"
echo "  协调器 endpoint:         ${TGSOPD_COORD_ENDPOINT}"
echo "  日志目录 (log-dir):      ${TGSOPD_LOG_DIR}"
echo "  日志文件 tag:            ${TGSOPD_LOG_NAME_TAG:-profile/resp/risk 自动生成}"
echo "  Megatron-LM (megatron):  ${MEGATRON}"
echo "  GPU 总数 (num-gpus):     ${NUM_GPUS}"
_TRAIN_GPU_BUDGET="${STUDENT_GPUS}"
if [ "${TGSOPD_NO_COLOCATE:-0}" = "1" ]; then
    _TRAIN_GPU_BUDGET=$(( ${ACTOR_GPUS:-1} + ${ROLLOUT_GPUS:-${STUDENT_GPUS}} ))
fi
echo "  rollout/student GPU:     ${STUDENT_GPUS}"
echo "  training GPU budget:     ${_TRAIN_GPU_BUDGET} ($([ "${TGSOPD_NO_COLOCATE:-0}" = "1" ] && echo 'no-colocate actor+rollout' || echo 'colocate actor/student'))"
echo "  teacher GPU:             ${TEACHER_GPU_ID} (tp=${TEACHER_TP})"
_GBS_RAW="${GLOBAL_BATCH_SIZE:-$(( ${MINI_BATCH_SIZE:-64} * 2 ))}"
_GBS_ALIGNED=$(( (_GBS_RAW / STUDENT_GPUS) * STUDENT_GPUS ))
_MINI_ALIGNED=$(( (MINI_BATCH_SIZE / STUDENT_GPUS) * STUDENT_GPUS ))
if [ "${_MINI_ALIGNED}" -lt "${STUDENT_GPUS}" ]; then
    _MINI_ALIGNED="${STUDENT_GPUS}"
fi
echo "  rollout-batch-size:      ${MINI_BATCH_SIZE} → ${_MINI_ALIGNED}（${STUDENT_GPUS} 卡 DP 对齐）"
echo "  global-batch-size:       ${_GBS_ALIGNED}（按 STUDENT_GPUS=${STUDENT_GPUS} 对齐）"
_EFF_NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
_EFF_N_SAMPLES="${N_SAMPLES_PER_PROMPT:-4}"
_EFF_MAX_RESP="${MAX_RESP_LENGTH:-2048}"
echo "  num-rollout:             ${_EFF_NUM_ROLLOUT}"
echo "  n-samples-per-prompt:    ${_EFF_N_SAMPLES}"
echo "  max-response-len:        ${_EFF_MAX_RESP}"
_TRAIN_ITERS=$(( _EFF_NUM_ROLLOUT * _MINI_ALIGNED * _EFF_N_SAMPLES / _GBS_ALIGNED ))
echo "  train_iters (预估):      ${_TRAIN_ITERS}（须 ≥ 1，否则 Actor lr_decay_steps 报错）"
if [ "${_TRAIN_ITERS}" -lt 1 ]; then
    echo "  ⚠ train_iters=0：请增大 NUM_ROLLOUT 或减小 GLOBAL_BATCH_SIZE（SMOKE=1 已自动对齐）"
fi
if [ "${SMOKE:-0}" = "1" ]; then
    _EVAL_BEFORE_TRAIN_MSG="跳过（SMOKE）"
elif [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
    _EVAL_BEFORE_TRAIN_MSG="跳过"
else
    _EVAL_BEFORE_TRAIN_MSG="启用（较慢，可 SKIP_EVAL_BEFORE_TRAIN=1 跳过）"
fi
echo "  训练前 eval (AIME):      ${_EVAL_BEFORE_TRAIN_MSG}"
if [ "${SMOKE:-0}" = "1" ] || [ "${SKIP_ALL_EVAL:-0}" = "1" ]; then
    echo "  训练中 eval:           跳过（outer-http draft/verify 当前不支持 eval custom generation）"
fi
echo "  启动前清理:            $([ "${SKIP_TGSOPD_CLEANUP:-0}" = "1" ] || [ -n "${KEEP_EXTERNAL_PROCESSES:-}" ] && echo '跳过' || echo '启用（默认）')"
echo "  SGLang attention:        ${SGLANG_ATTENTION_BACKEND}"
echo "  student SGLang metrics:  ${TGSOPD_STUDENT_SGLANG_ENABLE_METRICS:-0}"
if [ "${TGSOPD_ZMQ_DRAFT_VERIFY:-0}" = "1" ]; then
    echo "  ZMQ draft fast path:     verify=1, mode=${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}, direct_worker=${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}, stateful_session=${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}, adaptive=${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-off}, prefetch=${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}, prefetch_streak=${TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK:-2}, risk_attribution=${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-1}, risk_scheduler=${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-two_speed}"
    echo "  tail-aware scheduler:    ${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-1} watch=${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48} tail=${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64} severe=${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80} small=${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12} medium=${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32} fast=${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}"
    echo "  teacher session verify:  ${TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE:-off}"
    echo "  verifier health log:     ${TGSOPD_ZMQ_DRAFT_VERIFIER_HEALTH_LOG_INTERVAL_S:-30}s"
    echo "  adaptive chunk:          policy=${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-profile-default}, target_latency_ms=${TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS:-off}"
else
    echo "  ZMQ strict per-token:    verify=0, lp_max_block_ms=${TGSOPD_LEGACY_LP_MAX_BLOCK_MS:-unset}"
fi
echo "  native chunk paired:     paired=${TGSOPD_NATIVE_CHUNK_PAIRED:-0}, student_session=${TGSOPD_NATIVE_CHUNK_STUDENT_SESSION:-off}, fallback=${TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK:-stateless}, reset_on_reject=${TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT:-0}"
echo "  train mode:              ${MODE:-sync}"
echo "  colocate:                $([ "${TGSOPD_NO_COLOCATE:-0}" = "1" ] && echo 'no' || echo 'yes')"
echo "  actor/rollout GPUs:      actor=${ACTOR_GPUS:-${STUDENT_GPUS}}, rollout=${ROLLOUT_GPUS:-${STUDENT_GPUS}}"
echo "  max-tokens-per-gpu:      ${MAX_TOKENS_PER_GPU:-profile-default}"
echo "  logprobs-max-tokens:     ${LOG_PROBS_MAX_TOKENS_PER_GPU:-profile-default}"
echo "  micro-batch-size:        ${MICRO_BATCH_SIZE:-profile-default}"
echo "  dynamic batch:           ${TGSOPD_USE_DYNAMIC_BATCH_SIZE:-profile-default}"
echo "  timeouts:                step=${TGSOPD_STEP_TIMEOUT_MS:-profile-default}ms, teacher_drain=${TGSOPD_TEACHER_DRAIN_TIMEOUT_S:-profile-default}s, opd_teacher=${OPD_TEACHER_TIMEOUT_S:-profile-default}s"
echo "  coalescing:              student=${TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT:-0} (manual opt-in only)"
echo "  Ray GCS 端口:            ${RELAX_RAY_REDIS_PORT}（GCS，训练 job 内 ray.init 会连此端口）"
echo "  Ray Dashboard 端口:      ${RELAX_RAY_DASHBOARD_PORT}（ray job submit / list 用 http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT}）"
echo "  注意: 6379 若仍有旧 Ray 未清，job 会误连旧集群；启动前清理会自动处理"
echo "  Ray Serve 端口:          ${SERVE_PORT}"
echo "  通信网卡 (gloo/tp):      ${GLOO_SOCKET_IFNAME}"
echo "  指标项目 (project):      ${PROJECT_NAME}"
if [ "${USE_SWANLAB}" = "1" ]; then
    echo "  SwanLab:                 启用 (project=${SWANLAB_PROJECT}, mode=${SWANLAB_MODE})"
    echo "  SwanLab 实验名:          由关键超参自动生成（可用 SWANLAB_EXPERIMENT_NAME 覆盖）"
    if python3 -c "import swanlab" 2>/dev/null; then
        _SWANLAB_VER="$(python3 -c "import swanlab; print(getattr(swanlab, '__version__', 'unknown'))" 2>/dev/null || true)"
        echo "  ✓ SwanLab 已安装 (python3, v${_SWANLAB_VER:-?})"
    else
        echo "  ⚠ python3 无法 import swanlab；Ray job 启动时会通过 runtime pip 安装"
    fi
    if [ -z "${SWANLAB_API_KEY:-}" ]; then
        echo "  ⚠ SWANLAB_API_KEY 未设置，请在环境变量或 ${SCRIPT_DIR}/secrets.env 中配置"
    fi
    echo "  SwanLab 本地目录:        ${SWANLAB_LOGDIR}"
else
    echo "  SwanLab:                 关闭"
fi
echo "----------------------------------------------------------------"

missing=0
if [ ! -d "${STUDENT_MODEL}" ]; then
    echo "✗ STUDENT_MODEL 不存在: ${STUDENT_MODEL}"
    missing=1
else
    echo "✓ STUDENT_MODEL OK"
fi
if [ ! -d "${TEACHER_MODEL}" ]; then
    echo "✗ TEACHER_MODEL 不存在: ${TEACHER_MODEL}"
    missing=1
else
    echo "✓ TEACHER_MODEL OK"
fi
if [ ! -f "${PROMPT_SET}" ]; then
    echo "✗ PROMPT_SET 不存在: ${PROMPT_SET}"
    missing=1
else
    echo "✓ PROMPT_SET OK"
fi
if [ ! -f "${EVAL_PROMPT_SET}" ]; then
    echo "⚠ EVAL_PROMPT_SET 不存在: ${EVAL_PROMPT_SET}（仅警告，训练可继续，eval 会失败）"
fi

if [ ! -d "${MEGATRON}/megatron/training" ]; then
    echo "✗ MEGATRON 不存在或结构不对: ${MEGATRON}"
    echo "  需要包含 megatron/training/ 目录（Megatron-LM 完整源码）"
    missing=1
elif [ ! -d "${MEGATRON}/megatron/training/tokenizer" ]; then
    echo "✗ MEGATRON 缺少 megatron/training/tokenizer/: ${MEGATRON}"
    missing=1
elif [ ! -d "${MEGATRON}/megatron/bridge" ]; then
    echo "✗ MEGATRON 缺少 megatron/bridge/: ${MEGATRON}"
    echo "  bridge 模式 (--megatron-to-hf-mode bridge) 需要此目录"
    missing=1
else
    echo "✓ MEGATRON OK (bridge + training/tokenizer)"
fi

if [ "${missing}" -eq 1 ]; then
    echo "----------------------------------------------------------------"
    echo "❌ 部分必要文件缺失。请用环境变量覆盖默认路径，例如："
    echo "   STUDENT_MODEL=/path/to/student \\"
    echo "   TEACHER_MODEL=/path/to/teacher \\"
    echo "   PROMPT_SET=/path/to/data.jsonl \\"
    echo "       bash examples/tgsopd/start_all.sh"
    exit 1
fi

echo "----------------------------------------------------------------"
echo "✓ Sanity check 通过，开始启动..."
echo ""
mkdir -p "${TGSOPD_LOG_DIR}"
if [ "${USE_SWANLAB}" = "1" ]; then
    mkdir -p "${SWANLAB_LOGDIR}"
fi
echo "后台日志位置（启动后约 5 秒可 tail -f 看）："
echo "  日志文件名包含 profile/resp/mode tag，便于区分 smoke/benchmark/train 与关键配置。"
echo "  tail -f ${TGSOPD_LOG_DIR}/tgsopd_coord_*.log     # 协调器"
echo "  tail -f ${TGSOPD_LOG_DIR}/tgsopd_teacher_*.log   # 教师 SGLang"
echo "  tail -f ${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-*.log # 训练主日志"
echo "================================================================"

# ============================================================================
# 调用主训练脚本（透传所有环境变量）
# ============================================================================
export MODEL_DIR STUDENT_MODEL TEACHER_MODEL PROMPT_SET EVAL_PROMPT_SET
export RELAX_STUDENT_MODEL="${STUDENT_MODEL}" RELAX_TEACHER_MODEL="${TEACHER_MODEL}"
export TEACHER_HOST TEACHER_PORT TEACHER_TP TEACHER_GPU_ID TEACHER_MEM_FRACTION_STATIC TGSOPD_COORD_ENDPOINT TGSOPD_LOG_DIR TGSOPD_LOG_NAME_TAG
export MEGATRON SGLANG_ATTENTION_BACKEND NUM_GPUS STUDENT_GPUS SERVE_PORT PROJECT_NAME
export MINI_BATCH_SIZE GLOBAL_BATCH_SIZE N_SAMPLES_PER_PROMPT MAX_RESP_LENGTH NUM_ROLLOUT
export SKIP_ALL_EVAL SKIP_EVAL_BEFORE_TRAIN SKIP_TGSOPD_CLEANUP RELAX_FORCE_FRESH_RAY SMOKE TGSOPD_RUN_PROFILE
export RELAX_RAY_REDIS_PORT RELAX_RAY_DASHBOARD_PORT RELAX_RAY_CLIENT_PORT RELAX_RAY_PORTS
export RAY_ADDRESS RAY_JOB_ADDRESS TGSOPD_COORD_PORT TGSOPD_COORD_ENDPOINT
export GLOO_SOCKET_IFNAME TP_SOCKET_IFNAME
export USE_SWANLAB SWANLAB_API_KEY SWANLAB_PROJECT SWANLAB_EXPERIMENT_NAME SWANLAB_RUN_SUFFIX
export SWANLAB_MODE SWANLAB_WORKSPACE SWANLAB_LOGDIR SWANLAB_DESCRIPTION
export TGSOPD_STEP_TIMEOUT_MS TGSOPD_TEACHER_DRAIN_TIMEOUT_S OPD_TEACHER_TIMEOUT_S TGSOPD_LEGACY_LP_MAX_BLOCK_MS
export MODE TGSOPD_NO_COLOCATE
export ACTOR_GPUS ROLLOUT_GPUS TRAIN_RESOURCE_JSON ASYNC_RESOURCE_JSON
export MAX_STALENESS NUM_ITERS_PER_TRAIN_UPDATE REF_ACTOR_CONFIG_JSON
export MICRO_BATCH_SIZE TGSOPD_USE_DYNAMIC_BATCH_SIZE MAX_TOKENS_PER_GPU LOG_PROBS_MAX_TOKENS_PER_GPU
export SGLANG_MEM_FRACTION_STATIC SGLANG_ROUTER_POLICY TGSOPD_STUDENT_SGLANG_ENABLE_METRICS
export TGSOPD_ZMQ_DRAFT_VERIFY TGSOPD_ZMQ_DRAFT_MODE TGSOPD_ZMQ_DRAFT_LEN TGSOPD_ZMQ_DRAFT_TEACHER_CONCURRENCY
export TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP
export TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY TGSOPD_ZMQ_DRAFT_TARGET_ACCEPTED_PER_CALL TGSOPD_ZMQ_DRAFT_LATENCY_BACKOFF_MS TGSOPD_ZMQ_DRAFT_TARGET_LATENCY_MS
export TGSOPD_ZMQ_DRAFT_DIRECT_WORKER TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY
export TGSOPD_ZMQ_DRAFT_TEACHER_SESSION_MODE TGSOPD_ZMQ_DRAFT_VERIFIER_HEALTH_LOG_INTERVAL_S
export TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER TGSOPD_ZMQ_DRAFT_RISK_LOW_CONF_THRESHOLD
export TGSOPD_ZMQ_DRAFT_RISK_TAIL_TOKENS TGSOPD_ZMQ_DRAFT_RISK_RED_CAP TGSOPD_ZMQ_DRAFT_RISK_YELLOW_CAP
export TGSOPD_ZMQ_DRAFT_TAIL_AWARE TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS
export TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH
export TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT
export TGSOPD_NATIVE_CHUNK_PAIRED TGSOPD_NATIVE_CHUNK_STUDENT_SESSION TGSOPD_NATIVE_CHUNK_SESSION_FALLBACK TGSOPD_NATIVE_CHUNK_RESET_ON_REJECT
export TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT TGSOPD_ZMQ_DRAFT_COALESCE_MODE TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY
export TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS TGSOPD_ZMQ_DRAFT_COALESCE_MAX_INFLIGHT
export TGSOPD_PATCH_SGLANG_CACHE_WRITE

echo "================================================================"

exec bash "${SCRIPT_DIR}/run-qwen3-1p7B-tgsopd-sglang.sh"
