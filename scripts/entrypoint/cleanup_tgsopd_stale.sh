#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# 清理上一轮 TGSOPD / Relax 训练残留的 Ray job、Serve、协调器与 SGLang。
# 由 examples/tgsopd/start_all.sh 在启动前 source 并调用。
#
# 跳过清理：SKIP_TGSOPD_CLEANUP=1 bash examples/tgsopd/start_all.sh
# 调试模式保留外部进程：KEEP_EXTERNAL_PROCESSES=1（start_all 也会跳过本清理）

# shellcheck disable=SC2034
_RELAX_CLEANUP_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

_relax_cleanup_pids_on_port() {
    local port="$1" pids=""

    if command -v ss >/dev/null 2>&1; then
        pids=$(ss -tlnp 2>/dev/null | grep -E ":${port}[[:space:]]" \
            | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' | sort -u)
    fi
    if [ -z "${pids// /}" ] && command -v lsof >/dev/null 2>&1; then
        pids=$(lsof -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null | sort -u)
    fi
    echo "${pids}" | xargs
}

_relax_cleanup_describe_port() {
    local port="$1" pid cmd

    for pid in $(_relax_cleanup_pids_on_port "${port}"); do
        if [ -r "/proc/${pid}/cmdline" ]; then
            cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null | cut -c1-120)
        else
            cmd="(无法读取 cmdline)"
        fi
        echo "  端口 ${port} 占用者: PID=${pid} CMD=${cmd}"
    done
}

_relax_cleanup_is_tgsopd_coordinator_pid() {
    local pid="$1" cmd
    [ -r "/proc/${pid}/cmdline" ] || return 1
    cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null)
    case "${cmd}" in
        *start_coordinator.py*)
            return 0
            ;;
    esac
    return 1
}

# 若默认协调器端口被 VS Code/Cursor 等占用，自动向后找空闲端口
relax_resolve_tgsopd_coord_port() {
    local base_port="${1:-${TGSOPD_COORD_PORT:-29555}}"
    local max_tries="${2:-30}"
    local port="${base_port}" try=0 holder_pid

    while [ "${try}" -lt "${max_tries}" ]; do
        if ! nc -z 127.0.0.1 "${port}" 2>/dev/null; then
            export TGSOPD_COORD_PORT="${port}"
            if [ -z "${TGSOPD_COORD_ENDPOINT:-}" ] || [ "${TGSOPD_COORD_ENDPOINT}" = "tcp://127.0.0.1:${base_port}" ]; then
                export TGSOPD_COORD_ENDPOINT="tcp://127.0.0.1:${port}"
            fi
            if [ "${port}" -ne "${base_port}" ]; then
                echo "  ✓ 协调器端口 ${base_port} 被其他程序占用，已自动改用 ${port}"
            fi
            return 0
        fi

        holder_pid=""
        for holder_pid in $(_relax_cleanup_pids_on_port "${port}"); do
            if _relax_cleanup_is_tgsopd_coordinator_pid "${holder_pid}"; then
                export TGSOPD_COORD_PORT="${port}"
                if [ -z "${TGSOPD_COORD_ENDPOINT:-}" ] || [ "${TGSOPD_COORD_ENDPOINT}" = "tcp://127.0.0.1:${base_port}" ]; then
                    export TGSOPD_COORD_ENDPOINT="tcp://127.0.0.1:${port}"
                fi
                return 0
            fi
        done

        if [ "${try}" -eq 0 ]; then
            echo "  ⚠ 协调器端口 127.0.0.1:${port} 被非 TGSOPD 进程占用（不会强杀 VS Code/Cursor 等）："
            _relax_cleanup_describe_port "${port}"
        fi
        port=$((port + 1))
        try=$((try + 1))
    done

    echo "  ✗ 在 ${base_port}-$((base_port + max_tries - 1)) 内找不到空闲协调器端口"
    return 1
}

# 等待 TCP 端口释放（协调器 / 教师 SGLang 启动前也会复用）
_relax_cleanup_wait_port_free() {
    local host="${1:-127.0.0.1}"
    local port="$2"
    local timeout_sec="${3:-30}"
    local waited=0

    while [ "${waited}" -lt "${timeout_sec}" ]; do
        if ! nc -z "${host}" "${port}" 2>/dev/null; then
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    return 1
}

# 教师 SGLang 端口：可强杀 sglang / launch_server 监听进程
_relax_cleanup_force_free_teacher_port() {
    local port="$1" pid pids=""

    pkill -9 -f "sglang.launch_server.*${port}" 2>/dev/null || true
    pkill -9 -f "sglang.launch_server.*--port[[:space:]]*${port}" 2>/dev/null || true
    for pid in $(_relax_cleanup_pids_on_port "${port}"); do
        local cmd=""
        if [ -r "/proc/${pid}/cmdline" ]; then
            cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null)
        fi
        case "${cmd}" in
            *sglang*|*launch_server*)
                pids="${pids} ${pid}"
                ;;
            *)
                _relax_cleanup_describe_port "${port}"
                echo "  教师端口 ${port}: 跳过非 SGLang 进程 PID ${pid}"
                ;;
        esac
    done
    if [ -n "${pids// /}" ]; then
        echo "  教师端口 ${port}: 结束 SGLang PID ${pids}"
        # shellcheck disable=SC2086
        kill -9 ${pids} 2>/dev/null || true
    fi
    sleep 1
    return 0
}

# 协调器端口：仅杀 start_coordinator.py；VS Code/Cursor node 等不杀
_relax_cleanup_force_free_port() {
    local port="$1" pid pids="" foreign=0

    for pid in $(_relax_cleanup_pids_on_port "${port}"); do
        if _relax_cleanup_is_tgsopd_coordinator_pid "${pid}"; then
            pids="${pids} ${pid}"
        else
            foreign=1
            _relax_cleanup_describe_port "${port}"
        fi
    done
    if [ -n "${pids// /}" ]; then
        echo "  端口 ${port}: 结束 TGSOPD 协调器 PID ${pids}"
        # shellcheck disable=SC2086
        kill -9 ${pids} 2>/dev/null || true
    fi
    if [ "${foreign}" -eq 1 ]; then
        echo "  端口 ${port}: 跳过非 TGSOPD 进程（请自动换端口或手动释放）"
        return 1
    fi
    sleep 1
    return 0
}

_relax_cleanup_is_ray_pid() {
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

# ray job / ray status 必须连 Dashboard（8265），勿用 GCS 6379/6380
_relax_cleanup_export_ray_cli_address() {
    local dashboard_port="${RELAX_RAY_DASHBOARD_PORT:-8265}"
    export RAY_ADDRESS="http://127.0.0.1:${dashboard_port}"
    export RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS:-${RAY_ADDRESS}}"
}

# TGSOPD 改用 6380 后，旧 Ray 常仍占默认 GCS 6379 + Dashboard 8265，导致 job 提交到旧集群
_relax_cleanup_legacy_ray_on_6379() {
    local port=6379 target_port="${RELAX_RAY_REDIS_PORT:-6380}"

    if [ "${target_port}" = "${port}" ]; then
        return 0
    fi
    if [ -z "$(_relax_cleanup_pids_on_port "${port}")" ]; then
        return 0
    fi

    echo "  发现端口 ${port} 仍有监听（可能是旧 Ray GCS，宿主机 Redis 不会被杀）..."
    _relax_cleanup_export_ray_cli_address
    if timeout 8 ray status >/dev/null 2>&1; then
        echo "  旧 Ray 集群仍可通过 Dashboard ${RAY_ADDRESS} 访问，先 stop job / serve..."
        _relax_cleanup_stop_ray_jobs || true
        _relax_cleanup_serve_shutdown || true
        _relax_cleanup_wait_ray_jobs_gone 60 || true
    fi
    unset RAY_ADDRESS RAY_REDIS_ADDRESS RAY_SESSION_DIR 2>/dev/null || true
    ray stop --force 2>/dev/null || true
    if ! _relax_cleanup_kill_ray_on_port "${port}"; then
        echo "  ⚠ 端口 ${port} 上仍有非 Ray 服务（如宿主机 Redis），已跳过"
    fi
    pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
    sleep 2
}

_relax_cleanup_kill_ray_on_port() {
    local port="$1" pid pids="" has_foreign=0
    for pid in $(_relax_cleanup_pids_on_port "${port}"); do
        if _relax_cleanup_is_ray_pid "${pid}"; then
            pids="${pids} ${pid}"
        else
            has_foreign=1
            echo "  port ${port}: 非 Ray 进程 PID ${pid}，不杀（可能是宿主机 Redis）"
        fi
    done
    if [ -n "${pids// /}" ]; then
        echo "  port ${port}: 结束 Ray PID ${pids}"
        # shellcheck disable=SC2086
        kill -9 ${pids} 2>/dev/null || true
    fi
    [ "${has_foreign}" -eq 0 ]
}

_relax_cleanup_list_active_ray_jobs() {
    if ! command -v ray >/dev/null 2>&1; then
        return 0
    fi
    _relax_cleanup_export_ray_cli_address
    if ! timeout 8 ray status >/dev/null 2>&1; then
        return 0
    fi

    local job_ids job_id status active=""
    job_ids=$(ray job list 2>/dev/null | awk '/^Job ID:/ {print $3}' | sort -u || true)
    for job_id in ${job_ids}; do
        status=$(ray job status "${job_id}" 2>/dev/null | awk '/^Status:/ {print $2; exit}' || true)
        case "${status}" in
            RUNNING|PENDING|STOPPING|STOPPED)
                active="${active} ${job_id}:${status:-unknown}"
                ;;
        esac
    done
    # shellcheck disable=SC2001
    echo "${active}" | sed 's/^ //'
}

_relax_cleanup_stop_ray_jobs() {
    if ! command -v ray >/dev/null 2>&1; then
        return 0
    fi
    _relax_cleanup_export_ray_cli_address
    if ! timeout 8 ray status >/dev/null 2>&1; then
        echo "  无可用 Ray 集群，跳过 ray job stop"
        return 0
    fi

    local job_ids
    job_ids=$(ray job list 2>/dev/null | awk '/^Job ID:/ {print $3}' | sort -u || true)
    if [ -z "${job_ids}" ]; then
        echo "  无残留 Ray job"
        return 0
    fi

    local job_id status
    for job_id in ${job_ids}; do
        status=$(ray job status "${job_id}" 2>/dev/null | awk '/^Status:/ {print $2; exit}' || true)
        case "${status}" in
            RUNNING|PENDING|STOPPING|STOPPED)
                echo "  停止 Ray job ${job_id} (status=${status:-unknown})"
                ray job stop "${job_id}" 2>/dev/null || true
                ;;
            *)
                echo "  跳过 Ray job ${job_id} (status=${status:-unknown})"
                ;;
        esac
    done
}

_relax_cleanup_wait_ray_jobs_gone() {
    local timeout_sec="${1:-90}" waited=0 active=""
    while [ "${waited}" -lt "${timeout_sec}" ]; do
        active=$(_relax_cleanup_list_active_ray_jobs)
        if [ -z "${active}" ]; then
            echo "  ✓ 无活跃 Ray job"
            return 0
        fi
        echo "  等待 Ray job 结束 (${waited}s/${timeout_sec}s): ${active}"
        sleep 5
        waited=$((waited + 5))
    done
    echo "  ✗ 超时：仍有活跃 Ray job: ${active}"
    return 1
}

_relax_cleanup_serve_shutdown() {
    if ! command -v ray >/dev/null 2>&1; then
        return 0
    fi
    _relax_cleanup_export_ray_cli_address
    if ! timeout 8 ray status >/dev/null 2>&1; then
        return 0
    fi
    echo "  关闭 Ray Serve..."
    python3 - <<'PY' 2>/dev/null || true
import ray
from ray import serve

try:
    if not ray.is_initialized():
        ray.init(address="auto", ignore_reinit_error=True)
    serve.shutdown()
except Exception as exc:
    print(f"  serve.shutdown skipped: {exc}")
PY
    sleep 2
}

_relax_cleanup_ray_cluster() {
    local redis_port="${RELAX_RAY_REDIS_PORT:-6379}"
    local ray_ports="${RELAX_RAY_PORTS:-${redis_port} 8265 10001}"

    echo "  停止 Ray 集群 (ports: ${ray_ports} + legacy 6379)..."
    _relax_cleanup_legacy_ray_on_6379
    unset RAY_ADDRESS RAY_REDIS_ADDRESS RAY_SESSION_DIR 2>/dev/null || true
    ray stop --force 2>/dev/null || true

    local port foreign=0
    for port in ${ray_ports}; do
        if ! _relax_cleanup_kill_ray_on_port "${port}"; then
            foreign=1
        fi
    done

    pkill -9 -f 'ray/core/src/ray/gcs/gcs_server' 2>/dev/null || true
    pkill -9 -f 'ray/core/src/ray/raylet/raylet' 2>/dev/null || true
    pkill -9 -f 'ray/dashboard/dashboard.py' 2>/dev/null || true
    pkill -9 -f 'ray/scripts/scripts.py' 2>/dev/null || true
    pkill -9 -f '[r]ay/' 2>/dev/null || true
    rm -rf /tmp/ray /tmp/ray_* 2>/dev/null || true
    sleep 2

    if [ "${foreign}" -eq 1 ]; then
        echo "  ⚠ 部分端口被非 Ray 服务占用；若 ray start 失败可设 RELAX_RAY_REDIS_PORT=6380"
    fi
}

_relax_cleanup_tgsopd_sidecars() {
    local teacher_host="${TEACHER_HOST:-127.0.0.1}"
    local teacher_port="${TEACHER_PORT:-30010}"
    local coord_endpoint="${TGSOPD_COORD_ENDPOINT:-tcp://127.0.0.1:${TGSOPD_COORD_PORT:-29555}}"
    local coord_port="${TGSOPD_COORD_PORT:-29555}"

    echo "  清理 TGSOPD 协调器 / 教师 SGLang / 学生 SGLang 残留..."
    pkill -9 -f 'examples/tgsopd/start_coordinator.py' 2>/dev/null || true
    pkill -9 -f 'start_coordinator.py' 2>/dev/null || true
    if [ -n "${coord_endpoint}" ]; then
        pkill -9 -f "start_coordinator.py.*${coord_endpoint}" 2>/dev/null || true
    fi
    _relax_cleanup_force_free_port "${coord_port}"
    _relax_cleanup_force_free_teacher_port "${teacher_port}"
    pkill -9 -f "sglang.launch_server.*${teacher_port}" 2>/dev/null || true
    pkill -9 -f "sglang.launch_server.*--port[[:space:]]*${teacher_port}" 2>/dev/null || true
    pkill -9 sglang 2>/dev/null || true
    sleep 2

    if ! _relax_cleanup_wait_port_free "${teacher_host}" "${teacher_port}" 15; then
        echo "  教师端口 ${teacher_host}:${teacher_port} 仍占用，再次强制释放..."
        _relax_cleanup_force_free_teacher_port "${teacher_port}"
    fi
    if ! _relax_cleanup_wait_port_free "127.0.0.1" "${coord_port}" 15; then
        echo "  协调器端口 127.0.0.1:${coord_port} 仍占用，再次强制释放..."
        _relax_cleanup_force_free_port "${coord_port}"
    fi

    if nc -z "${teacher_host}" "${teacher_port}" 2>/dev/null; then
        echo "  ⚠ 教师端口 ${teacher_host}:${teacher_port} 仍被占用"
    fi
    if [ -n "${coord_endpoint}" ] && pgrep -f "start_coordinator.py" >/dev/null 2>&1; then
        echo "  ⚠ 协调器进程仍在运行 (endpoint=${coord_endpoint})"
    fi
    if nc -z 127.0.0.1 "${coord_port}" 2>/dev/null; then
        echo "  ⚠ 协调器 TCP 端口 127.0.0.1:${coord_port} 仍被占用"
    fi
}

# 启动前清理：避免新 job 与旧 ServeController / MegatronTrainRayActor 冲突。
relax_cleanup_tgsopd_stale() {
    local coord_port="${TGSOPD_COORD_PORT:-29555}"
    local teacher_port="${TEACHER_PORT:-30010}"

    echo "================================================================"
    echo "TGSOPD 启动前清理（旧 Ray job / Serve / 协调器 / SGLang）"
    echo "  跳过：SKIP_TGSOPD_CLEANUP=1 或 KEEP_EXTERNAL_PROCESSES=1"
    echo "================================================================"

    _relax_cleanup_export_ray_cli_address
    _relax_cleanup_legacy_ray_on_6379

    # 先清 sidecar，避免旧协调器 / 教师占端口导致新一轮 bind 失败
    _relax_cleanup_tgsopd_sidecars
    _relax_cleanup_stop_ray_jobs
    _relax_cleanup_serve_shutdown
    _relax_cleanup_wait_ray_jobs_gone 90 || true
    _relax_cleanup_serve_shutdown
    _relax_cleanup_ray_cluster
    _relax_cleanup_tgsopd_sidecars

    if nc -z 127.0.0.1 "${coord_port}" 2>/dev/null; then
        if ! relax_resolve_tgsopd_coord_port "${coord_port}" 30; then
            echo "  ✗ 协调器端口不可用，无法安全启动"
            echo "    可手动：export TGSOPD_COORD_PORT=29655 后重试"
            echo "================================================================"
            return 1
        fi
        coord_port="${TGSOPD_COORD_PORT}"
    fi
    if nc -z 127.0.0.1 "${teacher_port}" 2>/dev/null; then
        echo "  ⚠ 教师端口 127.0.0.1:${teacher_port} 仍被占用（将在启动时再次尝试释放）"
    fi

    if timeout 5 ray status >/dev/null 2>&1; then
        echo "  ✗ Ray 仍在运行 — 新 job 会与旧 Serve/Actor 冲突（ray.kill / force-killing replica）"
        echo "    当前 ray status 连的是: ${RAY_ADDRESS}"
        echo "    若日志仍出现 session_*_11-23-32 或 GCS 6379，说明旧集群未清干净。"
        echo "    请手动执行后重试："
        echo "      RAY_ADDRESS=http://127.0.0.1:${RELAX_RAY_DASHBOARD_PORT:-8265} ray job list"
        echo "      ray stop --force && rm -rf /tmp/ray /tmp/ray_*"
        echo "      ss -tlnp | grep -E '6379|6380|8265'"
        echo "    若 6379 被宿主机 Redis 占用：确保旧 Ray GCS 已停，新集群用 RELAX_RAY_REDIS_PORT=6380"
        echo "================================================================"
        return 1
    fi
    echo "  ✓ Ray 已停止，可安全启动新集群"
    echo "================================================================"
    return 0
}
