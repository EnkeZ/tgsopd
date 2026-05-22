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
# 直接 `bash examples/tgsopd/start_all.sh` 即可。
#
# 如果需要自定义路径：
#   MODEL_DIR=/your/model/dir \
#   STUDENT_MODEL=/your/student \
#   TEACHER_MODEL=/your/teacher \
#   PROMPT_SET=/your/data.jsonl \
#       bash examples/tgsopd/start_all.sh
#
# 调试模式（外部启协调器/教师 server）见 README.md "调试模式"。

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_DIR="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# ============================================================================
# 默认路径配置（对齐 OPD 脚本；可被环境变量覆盖）
# ============================================================================
MODEL_DIR="${MODEL_DIR:-/root}"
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
echo "后台日志位置（启动后约 5 秒可 tail -f 看）："
echo "  tail -f /tmp/tgsopd_coord_*.log     # 协调器"
echo "  tail -f /tmp/tgsopd_teacher_*.log   # 教师 SGLang"
echo "================================================================"

# ============================================================================
# 调用主训练脚本（透传所有环境变量）
# ============================================================================
export MODEL_DIR STUDENT_MODEL TEACHER_MODEL PROMPT_SET EVAL_PROMPT_SET
export TEACHER_HOST TEACHER_PORT TEACHER_TP TGSOPD_COORD_ENDPOINT

# 透传 SwanLab 相关环境变量到主训练脚本（对齐 verl OPD swanlab 上报）
# 启用方式: USE_SWANLAB=1 SWANLAB_API_KEY=xxx bash examples/tgsopd/start_all.sh
export USE_SWANLAB SWANLAB_API_KEY SWANLAB_PROJECT SWANLAB_EXPERIMENT_NAME
export SWANLAB_MODE SWANLAB_WORKSPACE SWANLAB_LOGDIR SWANLAB_DESCRIPTION

if [ "${USE_SWANLAB:-0}" = "1" ]; then
    echo "  SwanLab:                启用 (project=${SWANLAB_PROJECT:-${PROJECT_NAME:-Relax/dev/tgsopd}}, mode=${SWANLAB_MODE:-cloud})"
fi
echo "================================================================"

exec bash "${SCRIPT_DIR}/run-qwen3-1p7B-tgsopd-sglang.sh"
