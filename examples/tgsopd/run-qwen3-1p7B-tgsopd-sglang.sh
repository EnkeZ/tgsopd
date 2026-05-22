#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# TGSOPD (Teacher Guided Sample On-Policy Distillation) Example
# Qwen3-1.7B-SFT distilled from Qwen3-4B with step-level teacher-top-K masking.
#
# 与普通 OPD-sglang 模式（事后教师打分）的关键差异：
#   - 学生 rollout 在**每个 decode step**被教师 top-K mask（不再是事后 KL 拉扯）
#   - 教师 + 学生通过 ZMQ ROUTER 协调器做 step-level token 同步
#   - 配套 mode-covering forward KL 训练目标，从源头消除 on-policy 分布偏置过拟合

set -ex
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "[$now] starting TGSOPD example..."

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_DIR="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# Auto-source local environment when not launched via an external entrypoint.
#
# ⚠️ 重要：scripts/entrypoint/local.sh 在 source 时会 `pkill -9 sglang/ray/python`
# 然后 `ray start --head` 重启 ray。如果你**已经**在 Terminal 1 启了协调器、
# Terminal 2 启了教师 SGLang server，会被这套 cleanup 杀掉、ray 也会被重启。
#
# 两种工作流：
#   - 推荐：单脚本启动（什么都不设），协调器 + 教师 SGLang 会在 source local.sh
#     **之后**由本脚本自动后台启动（不会被误杀）。
#   - 调试：手动外部启协调器/教师/ray，跑训练时设 KEEP_EXTERNAL_PROCESSES=1
#     SKIP_AUTO_COORDINATOR=1 SKIP_AUTO_TEACHER=1，跳过 cleanup + 自动启动。
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ] && [ -z "${KEEP_EXTERNAL_PROCESSES:-}" ]; then
    if [ -f "${RELAX_DIR}/scripts/entrypoint/local.sh" ]; then
        source "${RELAX_DIR}/scripts/entrypoint/local.sh"
    fi
elif [ -n "${KEEP_EXTERNAL_PROCESSES:-}" ]; then
    echo "[TGSOPD] KEEP_EXTERNAL_PROCESSES=1: 跳过 local.sh cleanup + ray start"
    echo "[TGSOPD] 请确认你已经手动 'ray start --head' 启动 Ray 集群"
    # 仍需设置 RELAX 路径相关环境变量（local.sh 里也会做这些）
    export PYTHONUNBUFFERED=1
    export RELAX="${RELAX:-${RELAX_DIR}}"
    export MEGATRON="${MEGATRON:-/root/Megatron-LM/}"
    export PYTHONPATH="${RELAX}:${MEGATRON}:${RELAX}:${PYTHONPATH:-}"
    export MODEL_CONFIG_DIR="${RELAX_DIR}/scripts/models"
    export RELAX_ENTRYPOINT_MODE="external"
fi
[ -f "${MODEL_CONFIG_DIR:-${RELAX_DIR}/scripts/configs}/qwen3-4B.sh" ] && \
    source "${MODEL_CONFIG_DIR:-${RELAX_DIR}/scripts/configs}/qwen3-4B.sh"

PROJECT_NAME="${PROJECT_NAME:=Relax/dev/tgsopd}"
EXP_DIR="${MODEL_DIR:=${SCRIPT_DIR}/../../../exps}"
NUM_ROLLOUT="${NUM_ROLLOUT:=200}"

# ============================================================================
# Step 0: TGSOPD 协调器配置
# ============================================================================
# 协调器在另一个进程跑（用 examples/tgsopd/start_coordinator.py 启）。
# 这里只配置共享 endpoint。
TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:=ipc:///tmp/tgsopd_${SLURM_JOB_ID:-local_$$}.sock}"

# ============================================================================
# Step 1: 启动 TGSOPD 协调器（默认自动后台启动）
# ============================================================================
# 默认行为：本脚本自动后台 fork 协调器，日志写到 /tmp/tgsopd_coord_*.log。
# 如果你想手动外部启（看实时日志方便调试），见 README "调试模式" 一节，
# 并设置 SKIP_AUTO_COORDINATOR=1 跳过这里。
if [ -z "$SKIP_AUTO_COORDINATOR" ] && ! pgrep -f "start_coordinator.py.*${TGSOPD_COORD_ENDPOINT}" > /dev/null; then
    echo "[auto-launch] TGSOPD coordinator at ${TGSOPD_COORD_ENDPOINT} (background)"
    nohup /usr/bin/python3 "${RELAX_DIR}/examples/tgsopd/start_coordinator.py" \
        --endpoint "${TGSOPD_COORD_ENDPOINT}" \
        > "/tmp/tgsopd_coord_${now}.log" 2>&1 &
    COORD_PID=$!
    echo "[auto-launch] coordinator PID=${COORD_PID}, log=/tmp/tgsopd_coord_${now}.log"
    sleep 2
fi

# ============================================================================
# Step 2: 启动教师 SGLang server（独立进程，加 --enable-custom-logit-processor）
# ============================================================================
TEACHER_MODEL="${TEACHER_MODEL:=${EXP_DIR}/Qwen3-4B}"
TEACHER_HOST="${TEACHER_HOST:-127.0.0.1}"
TEACHER_PORT="${TEACHER_PORT:-30010}"
TEACHER_TP="${TEACHER_TP:-2}"

if [ -z "$SKIP_AUTO_TEACHER" ] && ! nc -z "${TEACHER_HOST}" "${TEACHER_PORT}" 2>/dev/null; then
    echo "[auto-launch] teacher SGLang server at ${TEACHER_HOST}:${TEACHER_PORT} (background)"
    # 关键 env：让教师 SGLang 子进程内的 LP 知道协调器 endpoint + role
    TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT}" \
    TGSOPD_ROLE=teacher \
    nohup /usr/bin/python3 -m sglang.launch_server \
        --model-path "${TEACHER_MODEL}" \
        --enable-custom-logit-processor \
        --tp-size "${TEACHER_TP}" \
        --port "${TEACHER_PORT}" \
        --mem-fraction-static 0.6 \
        > "/tmp/tgsopd_teacher_${now}.log" 2>&1 &
    TEACHER_PID=$!
    echo "[auto-launch] teacher PID=${TEACHER_PID}, log=/tmp/tgsopd_teacher_${now}.log"

    # 等教师 server ready（健康检查）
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
# Step 3: 学生 Rollout / 训练参数
# ============================================================================
# 学生 SGLang server 由 Relax 自己启（rollout pool），通过 sglang_engine.py 的
# TGSOPD hook 自动加 --enable-custom-logit-processor flag + 注入 env。

CKPT_ARGS=(
    --hf-checkpoint "${EXP_DIR}/Qwen3-1.7B-SFT"
    --ref-load "${EXP_DIR}/Qwen3-1.7B-SFT"
    --megatron-to-hf-mode bridge
)

PROMPT_SET="${EXP_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rollout-shuffle

    --rm-type dapo
    --reward-key score

    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size 32
    --n-samples-per-prompt 4
    --rollout-max-response-len 7168
    --rollout-temperature 1.0

    --global-batch-size 128
    --balance-data
    --use-fault-tolerance
)

# === TGSOPD 关键参数 ===
TGSOPD_ARGS=(
    --use-tgsopd
    --tgsopd-top-k 32
    --tgsopd-teacher-temperature 1.0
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
    --opd-log-prob-top-k 32                                  # 与 --tgsopd-top-k 对齐
    --rm-url "http://${TEACHER_HOST}:${TEACHER_PORT}/generate"  # 教师 server URL（OPD 也用同一个）
)

EVAL_ARGS=(
    --skip-eval-before-train
    --eval-interval 20
    --eval-prompt-data aime "${EXP_DIR}/aime-2024/aime-2024.jsonl"
    --n-samples-per-eval-prompt 8
    --eval-max-response-len 16384
    --eval-top-p 0.7
)

PERF_ARGS=(
    --tensor-model-parallel-size 2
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
    --lr 5e-7
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static 0.8
)

WANDB_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "qwen3-1.7B-tgsopd-${now}"
)

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

# ============================================================================
# Step 4: 启动 Relax 训练
# ============================================================================
echo "[$(date)] starting Relax training (use-tgsopd=True)..."

MODE=${MODE:-"sync"}

if [ "${MODE}" = "sync" ]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
        -- python3 relax/entrypoints/train.py \
        --resource '{"actor": [1, 8], "rollout": [1, 8]}' \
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
        "${PERF_ARGS[@]}" \
        "${EVAL_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${MISC_ARGS[@]}" \
        2>&1 | tee "qwen3-1.7B-tgsopd-${now}.log"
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
        "${PERF_ARGS[@]}" \
        "${EVAL_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${MISC_ARGS[@]}" \
        2>&1 | tee "qwen3-1.7B-tgsopd-async-${now}.log"
else
    echo "Unknown MODE: ${MODE}. Use 'sync' or 'async'."
    exit 1
fi
