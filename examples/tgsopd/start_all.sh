#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# TGSOPD 一键启动入口（超参数对齐 /loukang_data/opd/OPD/on_policy_distillation.sh）。
#
# 默认配置：
#   学生：Qwen3-1.7B-Base
#   教师：JustRL-DeepSeek-1.5B（1.5B 小模型，TEACHER_TP=1）
#   数据：dapo-math-17k.jsonl
#
# 在容器内直接执行即可（默认 4 卡：3 卡学生 + 1 卡教师）：
#   cd /workspace/Relax && bash examples/tgsopd/start_all.sh
#
# 首次使用 SwanLab 请先设置 API Key（勿提交到 git）：
#   export SWANLAB_API_KEY=你的密钥
#   或写入 examples/tgsopd/secrets.env（已被 .gitignore 忽略）
#
# 覆盖单项配置示例：
#   STUDENT_GPUS=2 SGLANG_ATTENTION_BACKEND=flashinfer bash examples/tgsopd/start_all.sh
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
# 默认路径 / GPU / 日志 / 后端（可被环境变量覆盖）
# ============================================================================
MODEL_DIR="${MODEL_DIR:-/workspace}"
# Ray 集群 GPU 数（local.sh 启动 ray 时使用）
NUM_GPUS="${NUM_GPUS:-4}"
# 学生 actor+rollout 占用 GPU 数（剩余给教师 SGLang）
STUDENT_GPUS="${STUDENT_GPUS:-3}"
# 对齐 OPD: ACTOR_MODEL_PATH=model/Qwen3-1.7B-Base
STUDENT_MODEL="${STUDENT_MODEL:-${MODEL_DIR}/Qwen3-1.7B-Base}"
# 对齐 OPD: REWARD_MODEL_PATH=model/JustRL-DeepSeek-1.5B
TEACHER_MODEL="${TEACHER_MODEL:-${MODEL_DIR}/JustRL-DeepSeek-1.5B}"
# 训练 / 评估数据
PROMPT_SET="${PROMPT_SET:-${MODEL_DIR}/dapo-math-17k/dapo-math-17k.jsonl}"
EVAL_PROMPT_SET="${EVAL_PROMPT_SET:-${MODEL_DIR}/aime-2024/aime-2024.jsonl}"

# 教师 SGLang server（小教师 1.5B，TP=1 足矣）
TEACHER_HOST="${TEACHER_HOST:-127.0.0.1}"
TEACHER_PORT="${TEACHER_PORT:-30010}"
TEACHER_TP="${TEACHER_TP:-1}"
TGSOPD_COORD_ENDPOINT="${TGSOPD_COORD_ENDPOINT:-ipc:///tmp/tgsopd_${SLURM_JOB_ID:-local_$$}.sock}"
# 日志目录（容器 /root = 宿主机 /mnt/sda/ubuntu/zek）
TGSOPD_LOG_DIR="${TGSOPD_LOG_DIR:-${MODEL_DIR}/logs/tgsopd}"
# Megatron-LM：自动合并 /root（bridge+core）与 /workspace（training/tokenizer）
MEGATRON="${MEGATRON:-${MODEL_DIR}/Megatron-LM-unified}"
# shellcheck source=/dev/null
source "${RELAX_DIR}/scripts/entrypoint/prepare_megatron_unified.sh"
if ! relax_prepare_megatron_unified "${MEGATRON}"; then
    echo "✗ 无法准备 Megatron-LM-unified，请检查 /root/Megatron-LM 与 ${MODEL_DIR}/Megatron-LM"
    exit 1
fi
# SGLang attention 后端：flashinfer | triton（透传到 run-qwen3-1p7B-tgsopd-sglang.sh）
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-triton}"
# Ray Serve 端口（Metrics Service）；避开宿主机 Jitsi 占用的 8000
SERVE_PORT="${SERVE_PORT:-18080}"
# 实验 / 指标项目名
PROJECT_NAME="${PROJECT_NAME:-Relax/dev/tgsopd}"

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
echo "TGSOPD 一键启动（超参数对齐 OPD verl）"
echo "================================================================"
echo "  学生模型 (student):      ${STUDENT_MODEL}"
echo "  教师模型 (teacher):      ${TEACHER_MODEL}"
echo "  训练数据 (prompt-data):  ${PROMPT_SET}"
echo "  评估数据 (eval-data):    ${EVAL_PROMPT_SET}"
echo "  教师 SGLang server:      ${TEACHER_HOST}:${TEACHER_PORT} (tp=${TEACHER_TP})"
echo "  协调器 endpoint:         ${TGSOPD_COORD_ENDPOINT}"
echo "  日志目录 (log-dir):      ${TGSOPD_LOG_DIR}"
echo "  Megatron-LM (megatron):  ${MEGATRON}"
echo "  GPU 总数 (num-gpus):     ${NUM_GPUS}"
echo "  学生 GPU (student):      ${STUDENT_GPUS}（教师约 $((NUM_GPUS - STUDENT_GPUS)) 卡）"
_GBS_RAW="${GLOBAL_BATCH_SIZE:-$(( ${MINI_BATCH_SIZE:-64} * 2 ))}"
_GBS_ALIGNED=$(( (_GBS_RAW / STUDENT_GPUS) * STUDENT_GPUS ))
echo "  global-batch-size:       ${_GBS_ALIGNED}（3 卡时由 128 自动对齐为 126）"
echo "  SGLang attention:        ${SGLANG_ATTENTION_BACKEND}"
echo "  Ray Serve 端口:          ${SERVE_PORT}"
echo "  通信网卡 (gloo/tp):      ${GLOO_SOCKET_IFNAME}"
echo "  指标项目 (project):      ${PROJECT_NAME}"
if [ "${USE_SWANLAB}" = "1" ]; then
    echo "  SwanLab:                 启用 (project=${SWANLAB_PROJECT}, mode=${SWANLAB_MODE})"
    if [ -z "${SWANLAB_API_KEY:-}" ]; then
        echo "  ⚠ SWANLAB_API_KEY 未设置，请在环境变量或 ${SCRIPT_DIR}/secrets.env 中配置"
    fi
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

# 检查端口是否已被占用（避免重启教师 server 失败）
if nc -z "${TEACHER_HOST}" "${TEACHER_PORT}" 2>/dev/null; then
    echo "⚠ TEACHER_PORT ${TEACHER_PORT} 已被占用（可能上次教师 server 还在跑）"
    echo "  若想清理：  pkill -9 -f 'sglang.launch_server.*${TEACHER_PORT}'"
fi

# 检查协调器进程
if pgrep -f "start_coordinator.py.*${TGSOPD_COORD_ENDPOINT}" > /dev/null 2>&1; then
    echo "⚠ 协调器进程已在跑 (endpoint=${TGSOPD_COORD_ENDPOINT})"
    echo "  若想清理：  pkill -9 -f 'start_coordinator.py.*${TGSOPD_COORD_ENDPOINT}'"
fi

echo "----------------------------------------------------------------"
echo "✓ Sanity check 通过，开始启动..."
echo ""
mkdir -p "${TGSOPD_LOG_DIR}"
echo "后台日志位置（启动后约 5 秒可 tail -f 看）："
echo "  tail -f ${TGSOPD_LOG_DIR}/tgsopd_coord_*.log     # 协调器"
echo "  tail -f ${TGSOPD_LOG_DIR}/tgsopd_teacher_*.log   # 教师 SGLang"
echo "  tail -f ${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-*.log # 训练主日志"
echo "================================================================"

# ============================================================================
# 调用主训练脚本（透传所有环境变量）
# ============================================================================
export MODEL_DIR STUDENT_MODEL TEACHER_MODEL PROMPT_SET EVAL_PROMPT_SET
export TEACHER_HOST TEACHER_PORT TEACHER_TP TGSOPD_COORD_ENDPOINT TGSOPD_LOG_DIR
export MEGATRON SGLANG_ATTENTION_BACKEND NUM_GPUS STUDENT_GPUS SERVE_PORT PROJECT_NAME
export GLOO_SOCKET_IFNAME TP_SOCKET_IFNAME
export USE_SWANLAB SWANLAB_API_KEY SWANLAB_PROJECT SWANLAB_EXPERIMENT_NAME
export SWANLAB_MODE SWANLAB_WORKSPACE SWANLAB_LOGDIR SWANLAB_DESCRIPTION

echo "================================================================"

exec bash "${SCRIPT_DIR}/run-qwen3-1p7B-tgsopd-sglang.sh"
