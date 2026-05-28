#!/bin/bash
# Merge /root/Megatron-LM (bridge + newer core) with workspace tokenizer supplement.
# Relax needs megatron.bridge, megatron.training.tokenizer, and a single matching core.

relax_prepare_megatron_unified() {
    local unified_dir="${1:-${MEGATRON:-${MODEL_DIR:-/workspace}/Megatron-LM-unified}}"
    local root_src="${RELAX_ROOT_MEGATRON:-/root/Megatron-LM}"
    local ws_src="${RELAX_WS_MEGATRON:-${MODEL_DIR:-/workspace}/Megatron-LM}"
    local stamp="${unified_dir}/.relax_unified.stamp"

    _relax_megatron_ok() {
        [ -d "$1/megatron/training" ] \
            && [ -d "$1/megatron/training/tokenizer" ] \
            && [ -d "$1/megatron/bridge" ] \
            && [ -d "$1/megatron/core" ] \
            && [ -f "$1/megatron/core/datasets/megatron_tokenizer.py" ]
    }

    if _relax_megatron_ok "${unified_dir}"; then
        export MEGATRON="${unified_dir}"
        return 0
    fi

    local base_src=""
    if [ -d "${root_src}/megatron/bridge" ] && [ -d "${root_src}/megatron/core" ]; then
        base_src="${root_src}"
    elif [ -d "${ws_src}/megatron/core" ]; then
        base_src="${ws_src}"
    else
        echo "✗ 找不到可用的 Megatron-LM 源目录（需要 ${root_src} 或 ${ws_src}）" >&2
        return 1
    fi

    echo ">> 准备统一 Megatron-LM: ${unified_dir}"
    echo "   基础来源: ${base_src}"

    rm -rf "${unified_dir}"
    mkdir -p "$(dirname "${unified_dir}")"
    cp -a "${base_src}" "${unified_dir}"

    if [ ! -d "${unified_dir}/megatron/training/tokenizer" ] \
        && [ -d "${ws_src}/megatron/training/tokenizer" ]; then
        echo "   补全 training/tokenizer <- ${ws_src}"
        mkdir -p "${unified_dir}/megatron/training"
        cp -a "${ws_src}/megatron/training/tokenizer" "${unified_dir}/megatron/training/"
    fi

    if [ ! -f "${unified_dir}/megatron/core/datasets/megatron_tokenizer.py" ] \
        && [ -f "${ws_src}/megatron/core/datasets/megatron_tokenizer.py" ]; then
        echo "   补全 core/datasets/megatron_tokenizer.py <- ${ws_src}"
        mkdir -p "${unified_dir}/megatron/core/datasets"
        cp -a "${ws_src}/megatron/core/datasets/megatron_tokenizer.py" \
            "${unified_dir}/megatron/core/datasets/"
    fi

    if [ ! -d "${unified_dir}/megatron/bridge" ] \
        && [ -d "${root_src}/megatron/bridge" ]; then
        echo "   补全 bridge <- ${root_src}"
        cp -a "${root_src}/megatron/bridge" "${unified_dir}/megatron/"
    fi

    if ! _relax_megatron_ok "${unified_dir}"; then
        echo "✗ 统一 Megatron 仍不完整，缺少 bridge / training / tokenizer 之一" >&2
        echo "  目录: ${unified_dir}" >&2
        return 1
    fi

    date -Iseconds > "${stamp}"
    echo "   来源记录: base=${base_src} ws=${ws_src}" >> "${stamp}"
    export MEGATRON="${unified_dir}"
    echo "✓ Megatron-LM 已统一到 ${MEGATRON}"
    return 0
}

# Strip other Megatron-LM paths so megatron.core and megatron.bridge come from one tree.
relax_megatron_pythonpath() {
    local relax_path="${1:-${RELAX:-}}"
    local megatron_path="${2:-${MEGATRON:-}}"
    local extra=""
    if [ -n "${PYTHONPATH:-}" ]; then
        local part
        IFS=':' read -ra _relax_pp_parts <<< "${PYTHONPATH}"
        for part in "${_relax_pp_parts[@]}"; do
            [ -z "${part}" ] && continue
            case "${part}" in
                *Megatron-LM*) continue ;;
            esac
            extra="${extra:+$extra:}${part}"
        done
    fi
    echo "${relax_path}:${megatron_path}:${relax_path}${extra:+:${extra}}"
}
