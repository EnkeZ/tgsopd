#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Default environment configuration for local single-node development.
# This script handles process cleanup, environment setup, and Ray cluster startup.
# It is designed to be *sourced* by run-*.sh scripts when no external entrypoint
# (spmd-multinode.sh or ray-job.sh) has been used.
#
# When an existing Ray cluster is detected (RAY_ADDRESS set and `ray status` OK),
# this script delegates to `ray-job.sh` (source mode) instead of starting a new
# local Ray head node.
#
# Usage (from a run script):
#   source scripts/entrypoint/local.sh
#
# Environment variables:
#   NUM_GPUS               - Number of GPUs to use (optional, auto-detect from CUDA_VISIBLE_DEVICES)
#   CUDA_VISIBLE_DEVICES   - Comma-separated GPU IDs (e.g., "0,1,2,3" → 4 GPUs)
#   MASTER_ADDR            - Head node IP address (default: 127.0.0.1)
#   MEGATRON               - Path to Megatron-LM (default: /root/Megatron-LM/)
#   RELAX                  - Path to Relax project (default: ../../)
#   SKIP_RAY_PORT_CLEANUP  - Set to 1 to skip Ray port detection/cleanup
#   RELAX_RAY_PORTS        - Space-separated Ray ports (default: 6379 8265 10001)

# Guard: skip if already sourced by another entrypoint
if [ -n "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    return 0 2>/dev/null || exit 0
fi

_LOCAL_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

# ── delegate to ray-job.sh when inside an existing Ray cluster ─────────────
# When RAY_ADDRESS is set AND `ray status` succeeds, we're already part of an
# externally-managed Ray cluster. Skip local Ray startup / process cleanup and
# fall through to ray-job.sh (source mode) for env setup.
if [ -n "${RAY_ADDRESS:-}" ] && timeout 5 ray status >/dev/null 2>&1; then
    echo "=== Detected existing Ray cluster (RAY_ADDRESS=$RAY_ADDRESS); delegating to ray-job.sh ==="
    # shellcheck source=./ray-job.sh
    source "${_LOCAL_SH_DIR}/ray-job.sh"
    return 0 2>/dev/null || exit 0
fi

set -eo pipefail

# ── Ray port cleanup helpers ────────────────────────────────────────────────
# Relax 默认 Ray 端口；host 网络容器会与宿主机共享，残留进程会导致 ray start 失败。
# 跳过清理：export SKIP_RAY_PORT_CLEANUP=1
RELAX_RAY_PORTS="${RELAX_RAY_PORTS:-6379 8265 10001}"

_relax_pids_on_port() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -tlnp 2>/dev/null | grep -E ":${port}[[:space:]]" \
            | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | sort -u
    elif command -v lsof >/dev/null 2>&1; then
        lsof -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null | sort -u
    fi
}

_relax_list_occupied_ray_ports() {
    local port occupied=()
    for port in ${RELAX_RAY_PORTS}; do
        if [ -n "$(_relax_pids_on_port "${port}")" ]; then
            occupied+=("${port}")
        fi
    done
    echo "${occupied[*]}"
}

_relax_kill_pids() {
    local pid
    for pid in "$@"; do
        [ -n "${pid}" ] || continue
        kill -9 "${pid}" 2>/dev/null || true
    done
}

_relax_cleanup_ray_ports() {
    local port pids occupied
    occupied=$(_relax_list_occupied_ray_ports)
    if [ -z "${occupied}" ]; then
        echo "=== Ray ports free (${RELAX_RAY_PORTS}) ==="
        return 0
    fi

    echo "=== Occupied Ray ports detected: ${occupied} ==="
    for port in ${occupied}; do
        pids=$(_relax_pids_on_port "${port}")
        if [ -n "${pids}" ]; then
            echo "  port ${port}: killing PID(s) ${pids}"
            # shellcheck disable=SC2086
            _relax_kill_pids ${pids}
        fi
    done

    # 兜底：按进程名清理 Ray 组件（ray stop 有时找不到“活跃”进程但端口仍被占）
    pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
    pkill -9 -f 'ray/core/src/ray/raylet/raylet' 2>/dev/null || true
    pkill -9 -f 'ray/dashboard/dashboard.py' 2>/dev/null || true
    pkill -9 -f 'ray/scripts/scripts.py' 2>/dev/null || true
    sleep 2

    occupied=$(_relax_list_occupied_ray_ports)
    if [ -n "${occupied}" ]; then
        echo "WARNING: Ray ports still occupied after cleanup: ${occupied}"
        echo "  Check manually: ss -tlnp | grep -E '6379|8265|10001'"
        return 1
    fi
    echo "=== Ray ports cleaned (${RELAX_RAY_PORTS}) ==="
}

# ── process cleanup ─────────────────────────────────────────────────────────
echo "=== Cleaning up stale processes ==="
pkill -9 sglang 2>/dev/null || true
sleep 3
ray stop --force 2>/dev/null || true
pkill -9 -f '[r]ay/' 2>/dev/null || true
pkill -9 gcs_server 2>/dev/null || true
pkill -9 raylet 2>/dev/null || true
sleep 2
rm -rf /tmp/ray 2>/dev/null || true

if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
    _relax_cleanup_ray_ports || true
fi

pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true
sleep 3
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true

if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
    _relax_cleanup_ray_ports || true
fi

set -x

# ── environment setup ───────────────────────────────────────────────────────
unset MASTER_ADDR 2>/dev/null || true
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RELAX=${RELAX:-${_LOCAL_SH_DIR}/../../}
# shellcheck source=/dev/null
source "${_LOCAL_SH_DIR}/prepare_megatron_unified.sh"
if [ -z "${MEGATRON:-}" ]; then
    export MEGATRON="${MODEL_DIR:-/workspace}/Megatron-LM-unified"
fi
if [ ! -d "${MEGATRON}/megatron/training/tokenizer" ] || [ ! -d "${MEGATRON}/megatron/bridge" ]; then
    relax_prepare_megatron_unified "${MEGATRON}" || {
        export MEGATRON=${MEGATRON:-/root/Megatron-LM/}
        if [ ! -d "${MEGATRON}/megatron/training" ] && [ -d "/workspace/Megatron-LM/megatron/training" ]; then
            export MEGATRON=/workspace/Megatron-LM
        fi
    }
fi
export PYTHONPATH="$(relax_megatron_pythonpath "${RELAX}" "${MEGATRON}")"
export MODEL_CONFIG_DIR="${_LOCAL_SH_DIR}/../models"

# ── NVLink detection ────────────────────────────────────────────────────────
# grep 无匹配时 exit=1；local.sh 开了 pipefail，必须容错否则无 NVLink 机器会直接退出。
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l | tr -d ' ' || true)
NVLINK_COUNT=${NVLINK_COUNT:-0}
if [ "$NVLINK_COUNT" -gt 0 ]; then
    export HAS_NVLINK=1
else
    export HAS_NVLINK=0
fi
if [ -n "$NCCL_NVLS_ENABLE" ] && [ "$NCCL_NVLS_ENABLE" -eq 0 ]; then
    export HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# ── GPU count detection ───────────────────────────────────────────────────────
# Priority: NUM_GPUS env > CUDA_VISIBLE_DEVICES > default 8
if [ -z "${NUM_GPUS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        # Count GPUs from CUDA_VISIBLE_DEVICES (comma-separated)
        NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c '[0-9]')
    else
        NUM_GPUS=8
    fi
fi

# ── Ray cluster startup (single node) ──────────────────────────────────────
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
echo "Starting Ray head node: MASTER_ADDR=$MASTER_ADDR, NUM_GPUS=$NUM_GPUS"

if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
    if ! _relax_cleanup_ray_ports; then
        echo "ERROR: Cannot start Ray because default ports are still in use."
        echo "  Manual cleanup on host/container:"
        echo "    ray stop --force"
        echo "    ss -tlnp | grep -E '6379|8265|10001'"
        echo "    kill -9 <pid>   # for each PID listed above"
        echo "    rm -rf /tmp/ray"
        return 1 2>/dev/null || exit 1
    fi
fi

ray start --head \
    --node-ip-address "${MASTER_ADDR}" \
    --num-gpus "${NUM_GPUS}" \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

# ── set entrypoint mode ────────────────────────────────────────────────────
export RELAX_ENTRYPOINT_MODE="local"

# Runtime env for single-node (empty, env inherited from Ray cluster)
export RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"relax.utils.logging_utils.install_asyncio_noise_filter\",
\"env_vars\": {
   \"PYTHONUNBUFFERED\": \"1\",
   \"PYTHONPATH\": \"${PYTHONPATH}\",
   \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
   \"RAY_OVERRIDE_JOB_RUNTIME_ENV\": \"1\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"GLOO_SOCKET_IFNAME\": \"${GLOO_SOCKET_IFNAME:-eno1}\",
   \"TP_SOCKET_IFNAME\": \"${TP_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME:-eno1}}\",
   \"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK\": \"${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}\",
   \"NVSHMEM_DISABLE_NCCL\": \"${NVSHMEM_DISABLE_NCCL:-1}\",
   \"SGLANG_HEALTH_CHECK_TIMEOUT\": \"${SGLANG_HEALTH_CHECK_TIMEOUT:-180}\",
   \"NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME\": \"${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${NCCL_SOCKET_IFNAME}}\",
   \"INDEXER_ROPE_NEOX_STYLE\": \"${INDEXER_ROPE_NEOX_STYLE:-0}\"
}
}"

echo "=== Local environment ready ==="
