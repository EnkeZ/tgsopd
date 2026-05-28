#!/bin/bash
# Detect a usable host NIC for Gloo/NCCL (works without `ip` — common in slim Docker images).

_relax_nic_exists() {
    local nic="$1"
    [ -n "${nic}" ] && [ -d "/sys/class/net/${nic}" ]
}

_relax_detect_default_nic() {
    local nic route_nic

    if command -v ip >/dev/null 2>&1; then
        for nic in eno1 eno2 eth0 ens33 enp0s31f6 bond0; do
            if ip link show "${nic}" &>/dev/null; then
                echo "${nic}"
                return 0
            fi
        done
        route_nic=$(ip route get 1.1.1.1 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i=="dev") {print $(i+1); exit}}' || true)
        if [ -n "${route_nic}" ]; then
            echo "${route_nic}"
            return 0
        fi
    fi

    for nic in eno1 eno2 eth0 ens33 enp0s31f6 bond0; do
        if _relax_nic_exists "${nic}"; then
            echo "${nic}"
            return 0
        fi
    done

    for nic_path in /sys/class/net/*; do
        nic=$(basename "${nic_path}")
        case "${nic}" in
            lo|docker*|br-*|veth*) continue ;;
        esac
        echo "${nic}"
        return 0
    done

    echo "lo"
}

_relax_ensure_socket_ifname() {
    if [ -n "${GLOO_SOCKET_IFNAME:-}" ]; then
        if _relax_nic_exists "${GLOO_SOCKET_IFNAME}"; then
            :
        elif command -v ip >/dev/null 2>&1 && ip link show "${GLOO_SOCKET_IFNAME}" &>/dev/null; then
            :
        else
            echo "[network] GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME} not found, auto-detecting..." >&2
            GLOO_SOCKET_IFNAME="$(_relax_detect_default_nic)"
        fi
    else
        GLOO_SOCKET_IFNAME="$(_relax_detect_default_nic)"
    fi
    TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME}}"
    export GLOO_SOCKET_IFNAME TP_SOCKET_IFNAME
}
