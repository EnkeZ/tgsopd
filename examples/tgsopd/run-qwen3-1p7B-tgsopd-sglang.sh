#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# TGSOPD (Teacher Guided Sample On-Policy Distillation) Example
# Qwen3-1.7B-Base + JustRL-DeepSeek-1.5B (teacher) with step-level top-K masking.
#
# 超参数对齐 /loukang_data/opd/OPD/on_policy_distillation.sh（verl OPD 原始脚本）
#
# 关键差异（与普通 OPD 对比）：
#   - 学生 rollout 在每个 decode step 被教师 top-K mask（而非事后 KL 拉扯）
#   - 教师 + 学生通过 ZMQ 协调器做 step-level token 同步
#   - 教师独立 SGLang server（TP=1，因为是 1.5B 小模型）

set -ex
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "[$now] starting TGSOPD example..."

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_DIR="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/detect_nic.sh"
_relax_ensure_socket_ifname
echo "[TGSOPD] GLOO/TP socket ifname: ${GLOO_SOCKET_IFNAME}"

# 日志目录：容器内 /root/logs/tgsopd 对应宿主机 /mnt/sda/ubuntu/zek/logs/tgsopd
TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-/root/logs/tgsopd}"
mkdir -p "${TGSOPD_LOG_DIR}"
export TGSOPD_LOG_DIR
echo "[TGSOPD] log dir: ${TGSOPD_LOG_DIR}"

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
STUDENT_MODEL="${STUDENT_MODEL:=${MODEL_DIR}/Qwen3-1.7B-Base}"
TEACHER_MODEL="${TEACHER_MODEL:=${MODEL_DIR}/JustRL-DeepSeek-1.5B}"
PROMPT_SET="${PROMPT_SET:=${MODEL_DIR}/dapo-math-17k/dapo-math-17k.jsonl}"
EVAL_PROMPT_SET="${EVAL_PROMPT_SET:=${MODEL_DIR}/aime-2024/aime-2024.jsonl}"

# ============================================================================
# 超参数（对齐 on_policy_distillation.sh）
# ============================================================================
# 对齐 OPD 的 MAX_RESP_LENGTH=7168 / MAX_VAL_RESP_LENGTH=31744 / MINI_BATCH_SIZE=64 等
MAX_RESP_LENGTH="${MAX_RESP_LENGTH:-7168}"
MAX_VAL_RESP_LENGTH="${MAX_VAL_RESP_LENGTH:-31744}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-64}"     # rollout-batch-size
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-4}"  # 对齐 N_RESPONSES=4
# Megatron 要求 global_batch_size % (micro_batch_size * dp_size) == 0
# OPD 原版 4 卡时 global=128 可行；3 卡学生时需向下对齐到 dp 的倍数（128→126）
STUDENT_GPUS="${STUDENT_GPUS:-3}"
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

# 评估
TEST_FREQ="${TEST_FREQ:-50}"                  # 对齐 OPD test_freq=50
EVAL_N_SAMPLES="${EVAL_N_SAMPLES:-16}"        # 对齐 val_kwargs.n=16
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.7}"   # 对齐 val_kwargs.temperature=0.7
EVAL_TOP_P="${EVAL_TOP_P:-0.95}"              # 对齐 val_kwargs.top_p=0.95
SKIP_EVAL_BEFORE_TRAIN="${SKIP_EVAL_BEFORE_TRAIN:-0}"  # OPD val_before_train=True

# ============================================================================
# Step 1: 启动 TGSOPD 协调器（默认自动后台启动）
# ============================================================================
TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:=ipc:///tmp/tgsopd_${SLURM_JOB_ID:-local_$$}.sock}"

if [ -z "$SKIP_AUTO_COORDINATOR" ] && ! pgrep -f "start_coordinator.py.*${TGSOPD_COORD_ENDPOINT}" > /dev/null; then
    echo "[auto-launch] TGSOPD coordinator at ${TGSOPD_COORD_ENDPOINT} (background)"
    nohup /usr/bin/python3 "${RELAX_DIR}/examples/tgsopd/start_coordinator.py" \
        --endpoint "${TGSOPD_COORD_ENDPOINT}" \
        > "${TGSOPD_LOG_DIR}/tgsopd_coord_${now}.log" 2>&1 &
    COORD_PID=$!
    echo "[auto-launch] coordinator PID=${COORD_PID}, log=${TGSOPD_LOG_DIR}/tgsopd_coord_${now}.log"
    sleep 2
fi

# ============================================================================
# Step 2: 启动教师 SGLang server（独立进程，1.5B 小模型，TP=1）
# ============================================================================
TEACHER_HOST="${TEACHER_HOST:-127.0.0.1}"
TEACHER_PORT="${TEACHER_PORT:-30010}"
TEACHER_TP="${TEACHER_TP:-1}"   # 对齐：1.5B 不需要 TP=2

# SGLang attention 后端：flashinfer（默认，需 flashinfer 版本匹配）| triton（不依赖 flashinfer）
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-flashinfer}"
case "${SGLANG_ATTENTION_BACKEND}" in
    flashinfer|triton) ;;
    *)
        echo "ERROR: SGLANG_ATTENTION_BACKEND 只能是 flashinfer 或 triton，当前: ${SGLANG_ATTENTION_BACKEND}"
        exit 1
        ;;
esac
TEACHER_SGLANG_EXTRA_ARGS=(--attention-backend "${SGLANG_ATTENTION_BACKEND}")
# triton attention 时，采样层也改用 pytorch，避免仍触发 flashinfer 版本检查
if [ "${SGLANG_ATTENTION_BACKEND}" = "triton" ]; then
    TEACHER_SGLANG_EXTRA_ARGS+=(--sampling-backend pytorch)
fi

if [ -z "$SKIP_AUTO_TEACHER" ] && ! nc -z "${TEACHER_HOST}" "${TEACHER_PORT}" 2>/dev/null; then
    echo "[auto-launch] teacher SGLang server at ${TEACHER_HOST}:${TEACHER_PORT} (tp=${TEACHER_TP}, attention=${SGLANG_ATTENTION_BACKEND}, background)"
    # 关键 env：让教师 SGLang 子进程内的 LP 知道协调器 endpoint + role
    TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT}" \
    TGSOPD_ROLE=teacher \
    nohup /usr/bin/python3 -m sglang.launch_server \
        --model-path "${TEACHER_MODEL}" \
        --enable-custom-logit-processor \
        --tp-size "${TEACHER_TP}" \
        --port "${TEACHER_PORT}" \
        --mem-fraction-static 0.6 \
        "${TEACHER_SGLANG_EXTRA_ARGS[@]}" \
        > "${TGSOPD_LOG_DIR}/tgsopd_teacher_${now}.log" 2>&1 &
    TEACHER_PID=$!
    echo "[auto-launch] teacher PID=${TEACHER_PID}, log=${TGSOPD_LOG_DIR}/tgsopd_teacher_${now}.log"

    echo "[auto-launch] waiting for teacher server healthy..."
    for i in {1..60}; do
        if curl -s "http://${TEACHER_HOST}:${TEACHER_PORT}/health_generate" >/dev/null 2>&1; then
            echo "[auto-launch] teacher server is healthy."
            break
        fi
        sleep 5
    done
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
    --tgsopd-top-k "${LOG_PROB_TOP_K}"                    # 对齐 LOG_PROB_TOP_K=16
    --tgsopd-teacher-temperature "${TEACHER_TEMPERATURE}"  # 对齐 TEACHER_TEMPERATURE=1.0
    --tgsopd-coord-endpoint "${TGSOPD_COORD_ENDPOINT}"
    --tgsopd-teacher-router-url "http://${TEACHER_HOST}:${TEACHER_PORT}"
    --tgsopd-step-timeout-ms 30000
)

# === 复用现有 OPD KL loss 路径 ===
# fanout 后的教师 logprob 被写到 sample.teacher_log_probs，
# 由 apply_opd_kl_to_advantages 直接计算 OPD KL，作为 reward 注入 advantage。
OPD_REUSE_ARGS=(
    --use-opd
    --opd-type sglang
    --opd-kl-coef 1.0
    --opd-log-prob-top-k "${LOG_PROB_TOP_K}"              # 对齐 LOG_PROB_TOP_K=16
    --rm-url "http://${TEACHER_HOST}:${TEACHER_PORT}/generate"
)

EVAL_ARGS=(
    --eval-interval "${TEST_FREQ}"                        # 对齐 test_freq=50
    --eval-prompt-data aime "${EVAL_PROMPT_SET}"
    --n-samples-per-eval-prompt "${EVAL_N_SAMPLES}"       # 对齐 val_kwargs.n=16
    --eval-max-response-len "${MAX_VAL_RESP_LENGTH}"      # 对齐 MAX_VAL_RESP_LENGTH=31744
    --eval-top-p "${EVAL_TOP_P}"                          # 对齐 val_kwargs.top_p=0.95
)
# 对齐 OPD val_before_train=True：默认**不**跳过启动前的 eval
if [ "${SKIP_EVAL_BEFORE_TRAIN}" = "1" ]; then
    EVAL_ARGS+=(--skip-eval-before-train)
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

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static 0.8
    --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND}"
)
if [ "${SGLANG_ATTENTION_BACKEND}" = "triton" ]; then
    SGLANG_ARGS+=(--sglang-sampling-backend pytorch)
fi

EXPERIMENT_NAME="qwen3-1p7B-tgsopd-${now}"
# Ray Serve 默认 8000；宿主机 Jitsi 等常占用该端口，可通过 SERVE_PORT 覆盖
SERVE_PORT="${SERVE_PORT:-18080}"
echo "[TGSOPD] Ray Serve port: ${SERVE_PORT}"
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
    [ -n "${SWANLAB_LOGDIR:-}" ] && SWANLAB_ARGS+=(--swanlab-logdir "${SWANLAB_LOGDIR}")
    [ -n "${SWANLAB_DESCRIPTION:-}" ] && SWANLAB_ARGS+=(--swanlab-description "${SWANLAB_DESCRIPTION}")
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

if [ "${MODE}" = "sync" ]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
        -- python3 relax/entrypoints/train.py \
        --resource "{\"actor\": [1, ${STUDENT_GPUS}], \"rollout\": [1, ${STUDENT_GPUS}]}" \
        --max-staleness 0 \
        --num-data-storage-units 1 \
        --colocate \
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
        "${MISC_ARGS[@]}" \
        2>&1 | tee "${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-${now}.log"
elif [ "${MODE}" = "async" ]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
        -- python3 relax/entrypoints/train.py \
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
        "${MISC_ARGS[@]}" \
        2>&1 | tee "${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-async-${now}.log"
else
    echo "Unknown MODE: ${MODE}. Use 'sync' or 'async'."
    exit 1
fi
