#!/bin/bash
# Merge /root/Megatron-LM (bridge + newer core) with workspace tokenizer supplement.
# Relax needs megatron.bridge, megatron.training.tokenizer, and a single matching core.

relax_prepare_megatron_unified() {
    local unified_dir="${1:-${MEGATRON:-${MODEL_DIR:-/workspace}/Megatron-LM-unified}}"
    local root_src="${RELAX_ROOT_MEGATRON:-/root/Megatron-LM}"
    local ws_src="${RELAX_WS_MEGATRON:-${MODEL_DIR:-/workspace}/Megatron-LM}"
    local bridge_src="${RELAX_BRIDGE_MEGATRON:-${MODEL_DIR:-/workspace}/megatron-bridge/src}"
    local stamp="${unified_dir}/.relax_unified.stamp"

    _relax_megatron_ok() {
        [ -d "$1/megatron/training" ] \
            && [ -d "$1/megatron/training/tokenizer" ] \
            && [ -d "$1/megatron/bridge" ] \
            && [ -d "$1/megatron/core" ] \
            && [ -f "$1/megatron/core/activations.py" ] \
            && grep -q "def unwrap_model" "$1/megatron/core/utils.py" \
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

    if [ ! -d "${unified_dir}/megatron/bridge" ] \
        && [ -d "${bridge_src}/megatron/bridge" ]; then
        echo "   补全 bridge <- ${bridge_src}"
        cp -a "${bridge_src}/megatron/bridge" "${unified_dir}/megatron/"
    fi

    if [ ! -f "${unified_dir}/megatron/core/activations.py" ] \
        && [ -f "${ws_src}/megatron/training/activations.py" ]; then
        echo "   补全 core/activations.py <- ${ws_src}/megatron/training/activations.py"
        mkdir -p "${unified_dir}/megatron/core"
        cp -a "${ws_src}/megatron/training/activations.py" "${unified_dir}/megatron/core/activations.py"
    fi

    if ! grep -q "def unwrap_model" "${unified_dir}/megatron/core/utils.py" \
        && [ -f "${ws_src}/megatron/training/utils.py" ]; then
        echo "   补全 core/utils.py unwrap_model <- ${ws_src}/megatron/training/utils.py"
        cat >> "${unified_dir}/megatron/core/utils.py" <<'PY'

try:
    from megatron.core import DistributedDataParallel as _RelaxDDP
    from megatron.core.distributed.custom_fsdp import FullyShardedDataParallel as _RelaxCustomFSDP
    from megatron.core.transformer.module import Float16Module as _RelaxFloat16Module
    try:
        from megatron.core.distributed import TorchFullyShardedDataParallel as _RelaxTorchFSDP
        _RELAX_MODULE_WRAPPER_CLASSNAMES = (_RelaxDDP, _RelaxTorchFSDP, _RelaxCustomFSDP, _RelaxFloat16Module)
    except ImportError:
        _RELAX_MODULE_WRAPPER_CLASSNAMES = (_RelaxDDP, _RelaxCustomFSDP, _RelaxFloat16Module)

    def unwrap_model(model, module_instances=_RELAX_MODULE_WRAPPER_CLASSNAMES):
        return_list = True
        if not isinstance(model, list):
            model = [model]
            return_list = False
        unwrapped_model = []
        for model_module in model:
            while isinstance(model_module, module_instances):
                model_module = model_module.module
            unwrapped_model.append(model_module)
        if not return_list:
            return unwrapped_model[0]
        return unwrapped_model
except Exception:
    pass
PY
    fi

    if ! _relax_megatron_ok "${unified_dir}"; then
        echo "✗ 统一 Megatron 仍不完整，缺少 bridge / training / tokenizer / core activations / unwrap_model 之一" >&2
        echo "  目录: ${unified_dir}" >&2
        return 1
    fi

    date -Iseconds > "${stamp}"
    echo "   来源记录: base=${base_src} ws=${ws_src} bridge=${bridge_src}" >> "${stamp}"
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
