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
#   RELAX_RAY_REDIS_PORT   - Ray GCS/redis port if 6379 is used by host (e.g. 6380)
#   RELAX_FORCE_FRESH_RAY  - Set to 1 to skip reusing an existing Ray cluster (set by start_all cleanup)

# Guard: skip if already sourced by another entrypoint
if [ -n "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    return 0 2>/dev/null || exit 0
fi

_LOCAL_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

# start_all.sh 清理后强制新 Ray 集群，避免复用旧 Serve / 旧 job 导致 Actor 冲突。
if [ "${RELAX_FORCE_FRESH_RAY:-0}" = "1" ]; then
    echo "=== RELAX_FORCE_FRESH_RAY=1: 不复用旧 Ray 集群，将 ray start --head ==="
    _RELAX_REUSE_RAY=0
elif RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT:-8265}}" \
    timeout 5 ray status >/dev/null 2>&1; then
    if [ -n "${RAY_ADDRESS:-}" ]; then
        echo "=== Detected existing Ray cluster (RAY_ADDRESS=$RAY_ADDRESS); delegating to ray-job.sh ==="
        # shellcheck source=./ray-job.sh
        source "${_LOCAL_SH_DIR}/ray-job.sh"
        return 0 2>/dev/null || exit 0
    fi
    echo "=== Local Ray cluster already running; will reuse (skip cleanup / ray start) ==="
    _RELAX_REUSE_RAY=1
else
    _RELAX_REUSE_RAY=0
fi

set -eo pipefail

# ── Ray port cleanup helpers ────────────────────────────────────────────────
# Relax 默认 Ray 端口；host 网络容器会与宿主机共享，残留进程会导致 ray start 失败。
# 跳过清理：export SKIP_RAY_PORT_CLEANUP=1
# 注意：只杀 Ray 自有进程，不用 fuser / 不杀宿主机 Redis（--network=host 多用户场景）。
RELAX_RAY_REDIS_PORT="${RELAX_RAY_REDIS_PORT:-6379}"
RELAX_RAY_PORTS="${RELAX_RAY_PORTS:-${RELAX_RAY_REDIS_PORT} 8265 10001}"

_relax_pids_on_port() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -tlnp 2>/dev/null | grep -E ":${port}[[:space:]]" \
            | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | sort -u
    elif command -v lsof >/dev/null 2>&1; then
        lsof -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null | sort -u
    fi
}

# True if PID belongs to Ray (embedded redis under /tmp/ray, gcs, raylet, etc.).
_relax_is_ray_pid() {
    local pid="$1"
    [ -r "/proc/${pid}/cmdline" ] || return 1
    local cmd
    cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null)
    case "${cmd}" in
        *"/ray/"*|*"/raylet/"*|*"gcs_server"*|*"/tmp/ray/"*)
            return 0
            ;;
    esac
    return 1
}

_relax_ray_pids_on_port() {
    local port="$1" pid ray_pids="" has_foreign=0
    for pid in $(_relax_pids_on_port "${port}"); do
        if _relax_is_ray_pid "${pid}"; then
            ray_pids="${ray_pids} ${pid}"
        else
            has_foreign=1
            echo "  port ${port}: non-Ray PID ${pid} — will NOT kill (may be host Redis/service)" >&2
        fi
    done
    if [ "${has_foreign}" -eq 1 ] && [ -z "${ray_pids// /}" ]; then
        return 1
    fi
    echo "${ray_pids}" | xargs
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

_relax_kill_ray_on_port() {
    local port="$1" pids
    pids=$(_relax_ray_pids_on_port "${port}") || return 1
    if [ -n "${pids}" ]; then
        echo "  port ${port}: killing Ray PID(s) ${pids}"
        # shellcheck disable=SC2086
        _relax_kill_pids ${pids}
    fi
    return 0
}

# Ray-only reset before `ray start --head`. Does NOT use fuser or kill host redis.
_relax_reset_ray_state() {
    echo "=== Resetting Ray session state (Ray processes only) ==="
    unset RAY_ADDRESS RAY_REDIS_ADDRESS RAY_SESSION_DIR 2>/dev/null || true
    ray stop --force 2>/dev/null || true

    local port foreign=0
    for port in ${RELAX_RAY_PORTS}; do
        if ! _relax_kill_ray_on_port "${port}"; then
            foreign=1
        fi
    done

    pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
    pkill -9 -f 'ray/core/src/ray/raylet/raylet' 2>/dev/null || true
    pkill -9 -f 'ray/dashboard/dashboard.py' 2>/dev/null || true
    rm -rf /tmp/ray /tmp/ray_* 2>/dev/null || true
    sleep 2

    if [ "${foreign}" -eq 1 ]; then
        echo "ERROR: Ray port(s) held by non-Ray process (e.g. host Redis on ${RELAX_RAY_REDIS_PORT})."
        echo "  Will NOT kill it. Use another port, e.g.:"
        echo "    export RELAX_RAY_REDIS_PORT=6380"
        echo "    export RELAX_RAY_PORTS=\"6380 8265 10001\""
        return 1
    fi

    local occupied
    occupied=$(_relax_list_occupied_ray_ports)
    if [ -n "${occupied}" ]; then
        echo "WARNING: Ray ports still occupied after reset: ${occupied}"
        return 1
    fi
    echo "=== Ray state reset OK (${RELAX_RAY_PORTS}) ==="
    return 0
}

_relax_cleanup_ray_ports() {
    local port pids occupied foreign=0
    occupied=$(_relax_list_occupied_ray_ports)
    if [ -z "${occupied}" ]; then
        echo "=== Ray ports free (${RELAX_RAY_PORTS}) ==="
        return 0
    fi

    echo "=== Occupied Ray ports detected: ${occupied} ==="
    for port in ${occupied}; do
        if ! _relax_kill_ray_on_port "${port}"; then
            foreign=1
        fi
    done

    pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
    pkill -9 -f 'ray/core/src/ray/raylet/raylet' 2>/dev/null || true
    pkill -9 -f 'ray/dashboard/dashboard.py' 2>/dev/null || true
    pkill -9 -f 'ray/scripts/scripts.py' 2>/dev/null || true
    sleep 2

    if [ "${foreign}" -eq 1 ]; then
        echo "WARNING: Some ports held by non-Ray services; not killed."
        return 1
    fi

    occupied=$(_relax_list_occupied_ray_ports)
    if [ -n "${occupied}" ]; then
        echo "WARNING: Ray ports still occupied after cleanup: ${occupied}"
        return 1
    fi
    echo "=== Ray ports cleaned (${RELAX_RAY_PORTS}) ==="
}

if [ "${_RELAX_REUSE_RAY:-0}" = "0" ]; then
# ── process cleanup ─────────────────────────────────────────────────────────
echo "=== Cleaning up stale processes ==="
pkill -9 sglang 2>/dev/null || true
sleep 3
ray stop --force 2>/dev/null || true
pkill -9 -f '[r]ay/' 2>/dev/null || true
pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
pkill -9 -f 'ray/core/src/ray/raylet/raylet' 2>/dev/null || true
sleep 2
rm -rf /tmp/ray 2>/dev/null || true

if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
    _relax_cleanup_ray_ports || true
fi

pkill -9 -f '[r]ay/' 2>/dev/null || true
sleep 3

if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
    _relax_cleanup_ray_ports || true
fi
fi

set -x

# ── environment setup ───────────────────────────────────────────────────────
unset MASTER_ADDR 2>/dev/null || true
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RELAX=${RELAX:-$(cd "${_LOCAL_SH_DIR}/../.." && pwd)}
# shellcheck source=/dev/null
source "${_LOCAL_SH_DIR}/prepare_megatron_unified.sh"
if [ -z "${MEGATRON:-}" ]; then
    export MEGATRON="${MODEL_DIR:-/workspace}/Megatron-LM-unified"
fi
if [ ! -d "${MEGATRON}/megatron/training/tokenizer" ] || [ ! -d "${MEGATRON}/megatron/bridge" ] || [ ! -f "${MEGATRON}/megatron/core/activations.py" ] || ! grep -q "def unwrap_model" "${MEGATRON}/megatron/core/utils.py"; then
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

if [ "${_RELAX_REUSE_RAY:-0}" = "1" ]; then
    echo "=== Reusing existing Ray cluster (skip ray start --head) ==="
else
    echo "Starting Ray head node: MASTER_ADDR=$MASTER_ADDR, NUM_GPUS=$NUM_GPUS, port=${RELAX_RAY_REDIS_PORT}"

    if [ "${SKIP_RAY_PORT_CLEANUP:-0}" != "1" ]; then
        if ! _relax_reset_ray_state; then
            echo "ERROR: Cannot start Ray."
            echo "  If host Redis uses port ${RELAX_RAY_REDIS_PORT}, try:"
            echo "    export RELAX_RAY_REDIS_PORT=6380"
            echo "    export RELAX_RAY_PORTS=\"6380 8265 10001\""
            echo "  Or stop your own stale Ray only: ray stop --force && rm -rf /tmp/ray"
            return 1 2>/dev/null || exit 1
        fi
    fi

    ray start --head \
        --node-ip-address "${MASTER_ADDR}" \
        --port "${RELAX_RAY_REDIS_PORT}" \
        --num-gpus "${NUM_GPUS}" \
        --disable-usage-stats \
        --dashboard-host=0.0.0.0 \
        --dashboard-port="${RELAX_RAY_DASHBOARD_PORT:-8265}"
    export RAY_ADDRESS="http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT:-8265}"
    export RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS:-${RAY_ADDRESS}}"
    echo "=== Ray head started: GCS port=${RELAX_RAY_REDIS_PORT}, dashboard=${RAY_ADDRESS} ==="
fi

# ── set entrypoint mode ────────────────────────────────────────────────────
export RELAX_ENTRYPOINT_MODE="local"

# Runtime env for single-node (empty, env inherited from Ray cluster)
export RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"relax.utils.logging_utils.install_asyncio_noise_filter\",
\"env_vars\": {
   \"PYTHONUNBUFFERED\": \"1\",
   \"PYTHONPATH\": \"${PYTHONPATH}\",
   \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
   \"FLASHINFER_DISABLE_VERSION_CHECK\": \"${FLASHINFER_DISABLE_VERSION_CHECK:-1}\",
   \"SGLANG_IS_FLASHINFER_AVAILABLE\": \"${SGLANG_IS_FLASHINFER_AVAILABLE:-false}\",
   \"RAY_OVERRIDE_JOB_RUNTIME_ENV\": \"1\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"GLOO_SOCKET_IFNAME\": \"${GLOO_SOCKET_IFNAME:-eno1}\",
   \"TP_SOCKET_IFNAME\": \"${TP_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME:-eno1}}\",
   \"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK\": \"${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}\",
   \"NVSHMEM_DISABLE_NCCL\": \"${NVSHMEM_DISABLE_NCCL:-1}\",
   \"SGLANG_HEALTH_CHECK_TIMEOUT\": \"${SGLANG_HEALTH_CHECK_TIMEOUT:-180}\",
   \"NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME\": \"${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${NCCL_SOCKET_IFNAME}}\",
   \"INDEXER_ROPE_NEOX_STYLE\": \"${INDEXER_ROPE_NEOX_STYLE:-0}\",
   \"TGSOPD_PATCH_SGLANG_CACHE_WRITE\": \"${TGSOPD_PATCH_SGLANG_CACHE_WRITE:-0}\"
}
}"

echo "=== Local environment ready ==="
