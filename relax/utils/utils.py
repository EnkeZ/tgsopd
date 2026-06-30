# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import shutil
import socket
import time
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import ray
import torch
from tensordict import TensorDict

from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.types import Sample


logger = get_logger(__name__)
CURRENT_ROLLOUT_BATCH = []


def convert_samples_to_train_data(args: Any, samples: list[Sample] | list[list[Sample]]):
    """Convert inference generated samples to training data."""
    raw_rewards, rewards = post_process_rewards(args, samples)

    assert len(raw_rewards) == len(samples)
    assert len(rewards) == len(samples)

    train_data = {
        "tokens": [sample.tokens for sample in samples],
        "response_lengths": [sample.response_length for sample in samples],
        # some reward model, e.g. remote rm, may return multiple rewards,
        # we could use key to select the reward.
        "rewards": rewards,
        "raw_reward": raw_rewards,
        "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
        "sample_indices": [sample.index for sample in samples],
    }

    # loss mask
    # TODO: compress the loss mask
    loss_masks = []
    for sample in samples:
        # always instantiate loss_mask if not provided
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length
        else:
            # NOTE(jiajia): loss_mask is not None only if args.mask_offpolicy_in_partial_rollout is True, so we need to pad it to response_length.
            sample.loss_mask += [1] * (sample.response_length - len(sample.loss_mask))

        assert len(sample.loss_mask) == sample.response_length, (
            f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        )
        if sample.remove_sample:
            sample.loss_mask = [0] * sample.response_length
        loss_masks.append(sample.loss_mask)
    train_data["loss_masks"] = loss_masks

    # overwriting the raw reward
    # populate this field for a subset of samples (e.g. SWE but not code).
    if any(sample.metadata and "raw_reward" in sample.metadata for sample in samples):
        train_data["raw_reward"] = [
            sample.metadata["raw_reward"] if sample.metadata and "raw_reward" in sample.metadata else sample.reward
            for sample in samples
        ]

    # For rollout buffer
    if samples[0].metadata and "round_number" in samples[0].metadata:
        train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

    # Add rollout log probabilities for off-policy correction
    if samples[0].rollout_log_probs is not None:
        if getattr(args, "tgsopd_zmq_draft_verify", False):
            for sample in samples:
                response_length = int(sample.response_length or 0)
                rollout_log_probs = list(sample.rollout_log_probs or [])
                if len(rollout_log_probs) != response_length:
                    raise ValueError(
                        "TGSOPD ZMQ draft/verify rollout_log_probs length mismatch: "
                        f"got {len(rollout_log_probs)} values for response_length={response_length}"
                    )
                sample.rollout_log_probs = rollout_log_probs
        train_data["rollout_log_probs"] = [sample.rollout_log_probs for sample in samples]

    if samples[0].rollout_routed_experts is not None:
        train_data["rollout_routed_experts"] = [sample.rollout_routed_experts for sample in samples]

    if samples[0].train_metadata is not None:
        train_data["metadata"] = [sample.train_metadata for sample in samples]

    if args.multimodal_keys is not None:
        train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

    if samples[0].teacher_log_probs is not None:
        train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in samples]

    if any(sample.teacher_topk_token_ids is not None for sample in samples):
        topk_k = max(
            (
                len(sample.teacher_topk_token_ids[0])
                for sample in samples
                if sample.teacher_topk_token_ids is not None and len(sample.teacher_topk_token_ids) > 0
            ),
            default=0,
        )
        train_data["teacher_topk_token_ids"] = [
            (
                [token_id for step_topk in sample.teacher_topk_token_ids for token_id in step_topk]
                if sample.teacher_topk_token_ids is not None
                else []
            )
            for sample in samples
        ]
        train_data["teacher_topk_k"] = [topk_k for _ in samples]

    total_lengths = [len(t) for t in train_data["tokens"]]
    train_data["total_lengths"] = total_lengths
    if args.debug_train_only:
        return train_data
    rollout_batch = dict_to_tensordict(train_data, len(total_lengths))
    return rollout_batch


def post_process_rewards(args: Any, samples: list[Sample] | list[list[Sample]]):
    """Post-process rewards and return (raw_rewards, possibly-normalized
    rewards).

    Returns:
        Tuple[List[float], List[float]]
    """
    if args.custom_reward_post_process_path is not None:
        custom_reward_post_process_func = load_function(args.custom_reward_post_process_path)
        return custom_reward_post_process_func(args, samples)

    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if (
        args.advantage_estimator in ["grpo", "gspo", "sapo", "reinforce_plus_plus_baseline"]
        and args.rewards_normalization
    ):
        # group norm
        rewards = torch.tensor(raw_rewards, dtype=torch.float)
        if rewards.shape[-1] == args.n_samples_per_prompt * args.rollout_batch_size:
            rewards = rewards.reshape(-1, args.n_samples_per_prompt)
        else:
            # when samples count are not equal in each group
            rewards = rewards.view(-1, rewards.shape[-1])
        mean = rewards.mean(dim=-1, keepdim=True)
        rewards = rewards - mean

        if args.advantage_estimator in ["grpo", "gspo", "sapo"] and args.grpo_std_normalization:
            std = rewards.std(dim=-1, keepdim=True)
            rewards = rewards / (std + 1e-6)

        return raw_rewards, rewards.flatten().tolist()

    return raw_rewards, raw_rewards


def dict_to_tensordict(
    data: Dict[str, List],
    batch_size: Union[int, torch.Size, None] = None,
    device: Optional[torch.device] = None,
) -> TensorDict:
    """Convert a nested-list dictionary to a TensorDict.

    Args:
        data: Mapping of keys to nested lists (supports depth 1 or 2).
        batch_size: Optional batch size. If None, caller may set an appropriate
            batch size (TensorDict accepts None or an int/torch.Size).
        device: Optional target torch.device for created tensors.

    Returns:
        A TensorDict built from the input nested lists.
    """
    if not data:
        return TensorDict({}, batch_size=0 if batch_size is None else batch_size, device=device)

    def _nesting_depth(x):
        if isinstance(x, list) and x:
            sample = next((item for item in x if not (isinstance(item, list) and not item)), x[0])
            return 1 + _nesting_depth(sample)
        return 0

    def _scalar_dtype(sample) -> Optional[torch.dtype]:
        """Return an explicit dtype only for bool/float; None lets torch.tensor
        infer."""
        if isinstance(sample, bool):
            return torch.bool
        if isinstance(sample, float):
            return torch.float32
        # int or mixed int/float: let torch.tensor auto-promote (C++ level, zero overhead)
        return None

    def _to_tensor_1d(lst):
        dtype = _scalar_dtype(lst[0])
        return torch.tensor(lst, dtype=dtype, device=device)

    def _to_tensor_2d(lst):
        first_scalar = next((seq[0] for seq in lst if seq), None)
        dtype = _scalar_dtype(first_scalar)
        if dtype is None and any(not seq for seq in lst) and isinstance(first_scalar, int):
            dtype = torch.long
        tensors = [torch.tensor(seq, dtype=dtype, device=device) for seq in lst]
        return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)

    result = {}

    for key, value in data.items():
        if not isinstance(value, list):
            raise TypeError(f"Value for key '{key}' must be a list, got {type(value)}")
        if key == "rollout_routed_experts":
            # Flatten 3D numpy (seq_i, num_layers, topk) -> 2D tensor (seq_i, num_layers*topk)
            # so NestedTensor jagged layout can handle variable seq_len efficiently.
            # This avoids NonTensorStack wrapping which forces slow pickle serialization
            # during dist.broadcast_object_list (~377 MB pickle -> ~14s overhead).
            tensors = [
                torch.from_numpy(np.ascontiguousarray(arr.reshape(arr.shape[0], -1))).to(torch.int32) for arr in value
            ]
            result[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
            continue
        depth = _nesting_depth(value)
        if depth == 0:  # empty list []
            tensor = torch.empty(0)
        elif depth == 1:
            if key == "multimodal_train_inputs":
                tensor = value
            else:
                tensor = _to_tensor_1d(
                    value,
                )
        elif depth == 2:
            tensor = _to_tensor_2d(
                value,
            )
        else:
            raise ValueError(f"Unsupported nesting depth {depth} for key '{key}'. Max supported: 2.")

        result[key] = tensor

    return TensorDict(result, batch_size=batch_size, device=device)


def _resolve_to_ip(addr: str) -> str:
    """Resolve *addr* to an IPv4/IPv6 address string.

    If *addr* is already a valid IP literal, return it unchanged. Otherwise,
    treat it as a hostname and resolve it via DNS. Falls back to
    ``"127.0.0.1"`` if resolution fails.
    """
    import ipaddress as _ipaddress

    # Fast path: addr is already an IP literal
    try:
        _ipaddress.ip_address(addr)
        return addr
    except ValueError:
        pass

    # addr is a hostname — resolve it
    try:
        return socket.gethostbyname(addr)
    except socket.gaierror:
        logger.warning("Failed to resolve hostname %r to IP; falling back to 127.0.0.1", addr)
        return "127.0.0.1"


def _nic_exists(nic: str) -> bool:
    from pathlib import Path

    if not nic:
        return False
    if Path(f"/sys/class/net/{nic}").is_dir():
        return True
    import subprocess

    if not shutil.which("ip"):
        return False
    try:
        subprocess.run(["ip", "link", "show", nic], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def detect_default_nic() -> str | None:
    """Return the first usable host NIC for Gloo/NCCL socket binding."""
    import subprocess
    from pathlib import Path

    if shutil.which("ip"):
        for nic in ("eno1", "eno2", "eth0", "ens33", "enp0s31f6", "bond0"):
            if _nic_exists(nic):
                return nic
        try:
            result = subprocess.run(
                ["ip", "route", "get", "1.1.1.1"],
                capture_output=True,
                text=True,
                check=True,
            )
            parts = result.stdout.split()
            for i, part in enumerate(parts):
                if part == "dev" and i + 1 < len(parts):
                    return parts[i + 1]
        except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
            pass

    net_sys = Path("/sys/class/net")
    if net_sys.is_dir():
        for nic in ("eno1", "eno2", "eth0", "ens33", "enp0s31f6", "bond0"):
            if (net_sys / nic).is_dir():
                return nic
        for path in sorted(net_sys.iterdir()):
            name = path.name
            if name == "lo" or name.startswith(("docker", "br-", "veth")):
                continue
            return name
    return None


def _resolve_socket_ifname(env_vars: dict, key: str) -> None:
    """Ensure *key* points at a NIC that exists on this host."""
    preferred = os.environ.get(key) or env_vars.get(key)
    if preferred and _nic_exists(preferred):
        env_vars[key] = preferred
        return
    detected = detect_default_nic()
    if detected:
        if preferred and preferred != detected:
            logger.warning("%s=%s not found on this host, using %s instead", key, preferred, detected)
        env_vars[key] = detected


def post_process_env(args, env):
    """Set and return environment variables required for rollout workers.

    Populates common env keys used by the rollout processes.
    """
    cur_dir = Path(__file__).resolve().parent
    repo_dir = cur_dir.parent.parent

    if "env_vars" not in env or not isinstance(env["env_vars"], dict):
        env["env_vars"] = {}

    env["env_vars"]["TQ_PRE_ALLOC_SAMPLE_NUM"] = str(args.rollout_batch_size * args.n_samples_per_prompt)
    env["env_vars"]["TQ_ZERO_COPY_SERIALIZATION"] = "true"
    env["env_vars"]["SLIME_HOST_IP"] = _resolve_to_ip(os.getenv("MASTER_ADDR", "127.0.0.1"))

    for key in ("GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        _resolve_socket_ifname(env["env_vars"], key)

    # Preserve job-level NCCL overrides when building the Ray runtime_env used
    # for Serve replicas and Megatron workers. Without this, variables passed
    # via `ray job submit --runtime-env-json` are visible to the driver but can
    # be dropped from the nested `ray.init(runtime_env=...)` environment.
    for key in (
        "NCCL_SHM_DISABLE",
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
    ):
        if key not in env["env_vars"] and key in os.environ:
            env["env_vars"][key] = os.environ[key]

    if os.getenv("RAY_DEBUG", "0") == "1":
        env["env_vars"]["RAY_DEBUG_POST_MORTEM"] = "1"
        env["env_vars"]["RAY_DEBUG"] = "1"

    # Propagate PYTHONPATH to Ray workers so external packages (e.g. Megatron-LM)
    # are available in Serve replicas and remote actors.
    python_paths = [str(repo_dir)]
    if pp := os.environ.get("PYTHONPATH"):
        python_paths += pp.split(":")
    if pp := env["env_vars"].get("PYTHONPATH"):
        python_paths += pp.split(":")

    # deduplicate with order
    python_paths = list(dict.fromkeys(python_paths))

    env["env_vars"]["PYTHONPATH"] = ":".join(python_paths)
    logger.info(f"Ray runtime env: {env['env_vars']}")

    # SwanLab：仅由 train.py → post_process_env 注入，勿在 ray job submit 的
    # RUNTIME_ENV_JSON 里重复写 SWANLAB_*，否则 ray.init 合并 runtime env 会冲突。
    if getattr(args, "use_swanlab", False):
        api_key = getattr(args, "swanlab_api_key", None) or os.environ.get("SWANLAB_API_KEY")
        if api_key:
            env["env_vars"]["SWANLAB_API_KEY"] = api_key
        swanlab_mode = getattr(args, "swanlab_mode", None) or os.environ.get("SWANLAB_MODE")
        if swanlab_mode:
            env["env_vars"]["SWANLAB_MODE"] = swanlab_mode
        # 容器内已 pip install 时不再加 runtime pip，避免与 job runtime env 冲突
        try:
            import importlib.util

            swanlab_missing = importlib.util.find_spec("swanlab") is None
        except Exception:
            swanlab_missing = True
        if swanlab_missing:
            pip_deps = env.setdefault("pip", [])
            if isinstance(pip_deps, str):
                pip_deps = [pip_deps]
                env["pip"] = pip_deps
            if "swanlab" not in pip_deps:
                pip_deps.append("swanlab")

    return env


def merge_dict_list(dict_list):
    """Merge a list of (dict, something) pairs into a single dict of lists.

    Each input item is expected to be a (dict, <unused>) tuple. For each key,
    values that are list/tuple are extended, otherwise appended.

    Args:
        dict_list: Iterable of (dict, any) pairs.

    Returns:
        A dict mapping keys to lists of aggregated values.
    """
    merged: Dict[str, List[Any]] = {}
    for d, _ in dict_list:
        for key, value in d.items():
            # ensure target key maps to a list
            if key not in merged:
                merged[key] = []
            # extend if iterable (list/tuple) and not a string/bytes, else append
            if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
                merged[key].extend(value)
            else:
                merged[key].append(value)
    return merged


def get_debug_data(args, rollout_id: int, batch_size, dp_rank: int) -> Dict[str, Any]:
    """Fetch debug data for a given rollout_id from the data system.

    Parameters:
        rollout_id: The rollout ID for which to fetch debug data.
    Returns:
        A dictionary containing the debug data for the specified rollout ID.
    """

    data = torch.load(
        open(args.load_debug_rollout_data.format(rollout_id=rollout_id), "rb"),
        weights_only=False,
    )["samples"]
    data = [Sample.from_dict(sample) for sample in data]
    if (ratio := args.load_debug_rollout_data_subsample) is not None:
        original_num_rows = len(data)
        rough_subsample_num_rows = int(original_num_rows * ratio)
        data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
        logger.info(
            f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
        )
    rollout_batch = convert_samples_to_train_data(args, data)

    for key in rollout_batch:
        rollout_batch[key] = rollout_batch[key][dp_rank * batch_size : (dp_rank + 1) * batch_size]
    return rollout_batch


def _tensor_nbytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    return 0


def summarize_payload_bytes(value: Any) -> dict[str, int]:
    summary: dict[str, int] = {}

    def _walk(item: Any, prefix: str) -> int:
        if isinstance(item, TensorDict):
            total = 0
            for key, child in item.items():
                child_key = f"{prefix}.{key}" if prefix else str(key)
                total += _walk(child, child_key)
            if prefix:
                summary[prefix] = summary.get(prefix, 0) + total
            return total
        if isinstance(item, dict):
            total = 0
            for key, child in item.items():
                child_key = f"{prefix}.{key}" if prefix else str(key)
                total += _walk(child, child_key)
            if prefix:
                summary[prefix] = summary.get(prefix, 0) + total
            return total
        if isinstance(item, (list, tuple)):
            return sum(_walk(child, prefix) for child in item)
        if isinstance(item, np.ndarray):
            nbytes = int(item.nbytes)
        elif isinstance(item, torch.Tensor):
            nbytes = _tensor_nbytes(item)
        else:
            nbytes = 0
        if prefix and nbytes:
            summary[prefix] = summary.get(prefix, 0) + nbytes
        return nbytes

    total = _walk(value, "")
    summary["total"] = total
    return summary


def format_tq_payload_bytes(summary: dict[str, int], fields: tuple[str, ...] | None = None) -> str:
    fields = fields or (
        "tokens",
        "loss_masks",
        "rollout_log_probs",
        "teacher_log_probs",
        "teacher_topk_token_ids",
        "rollout_routed_experts",
    )
    parts = [f"payload_bytes_total={int(summary.get('total', 0))}"]
    for field in fields:
        parts.append(f"payload_bytes_{field}={int(summary.get(field, 0))}")
    return " ".join(parts)


async def transfer_batch_to_data_system(
    args: Namespace,
    batch_samples: List,
    batch_count: int,
    rollout_id: int,
    data_system_client: Any,
) -> None:
    """Helper function to transfer a batch of samples to the data system
    client.

    Args:
        batch_samples: List of sample groups
        batch_count: Batch sequence number
        rollout_id: Rollout identifier
        data_system_client: Client for async data transfer
    """
    try:
        # Guard against empty batch_samples
        if not batch_samples:
            logger.warning(
                f"transfer_batch_to_data_system called with empty batch_samples for rollout_id={rollout_id}, batch_count={batch_count}"
            )
            return
        transfer_start = time.perf_counter()
        sort_start = time.perf_counter()
        batch_samples = sorted(
            batch_samples, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
        )
        # Flatten nested groups of samples into a single list
        while isinstance(batch_samples[0], list):
            batch_samples = sum(batch_samples, [])
        sort_flatten_ms = (time.perf_counter() - sort_start) * 1000.0

        global CURRENT_ROLLOUT_BATCH
        CURRENT_ROLLOUT_BATCH.extend(batch_samples)
        convert_start = time.perf_counter()
        rollout_batch = convert_samples_to_train_data(args, batch_samples)
        convert_ms = (time.perf_counter() - convert_start) * 1000.0
        payload_summary = summarize_payload_bytes(rollout_batch)
        num_samples = rollout_batch.numel() if hasattr(rollout_batch, "numel") else len(batch_samples)
        logger.info(f"Prepared rollout batch {batch_count} with {num_samples} samples for transfer")
        logger.info(
            "[TGSOPD][transfer-queue] side=producer event=prepared "
            f"rollout_id={rollout_id} batch_count={batch_count} samples={len(batch_samples)} "
            f"sort_flatten_ms={sort_flatten_ms:.2f} convert_ms={convert_ms:.2f} "
            f"{format_tq_payload_bytes(payload_summary)}"
        )
        put_start = time.perf_counter()
        metadata = await data_system_client.async_put(data=rollout_batch, partition_id=f"train_{rollout_id}")
        put_ms = (time.perf_counter() - put_start) * 1000.0

        # Store total_lengths in custom_meta so that the TransferQueue sampler
        # can use it for seqlen-balanced partitioning across DP ranks.
        custom_meta_ms = 0.0
        if metadata and metadata.size > 0:
            total_lengths = rollout_batch.get("total_lengths", None)
            if total_lengths is not None:
                custom_meta_start = time.perf_counter()
                custom_meta = [{"total_lengths": int(tl)} for tl in total_lengths]
                metadata.update_custom_meta(custom_meta)
                await data_system_client.async_set_custom_meta(metadata)
                custom_meta_ms = (time.perf_counter() - custom_meta_start) * 1000.0

        total_ms = (time.perf_counter() - transfer_start) * 1000.0
        logger.info(
            "[TGSOPD][transfer-queue] side=producer event=put_done "
            f"rollout_id={rollout_id} batch_count={batch_count} samples={len(batch_samples)} "
            f"sort_flatten_ms={sort_flatten_ms:.2f} convert_ms={convert_ms:.2f} "
            f"put_ms={put_ms:.2f} custom_meta_ms={custom_meta_ms:.2f} total_ms={total_ms:.2f} "
            f"{format_tq_payload_bytes(payload_summary)}"
        )
        logger.info(f"Batch {batch_count} transferred successfully for rollout_id: {rollout_id}")
    except Exception as e:
        logger.error(f"Error transferring batch {batch_count}: {e}")
        raise


def process_args(args: Namespace, role: str) -> None:
    """Process args for reference actor and actor fwd."""
    # Adjust max tokens per GPU for reference actor and actor fwd
    for key in args.ref_actor_config:
        setattr(args, key, args.ref_actor_config[key])
    args.only_load_weight = True
    if role == "reference":
        args.load = args.ref_load


_SERVE_PORT = 8000


def set_serve_port(port: int) -> None:
    """Set the Ray Serve HTTP port used by :func:`get_serve_url`."""
    global _SERVE_PORT
    _SERVE_PORT = port


def get_serve_port() -> int:
    return _SERVE_PORT


def get_serve_url(route_prefix: str = "") -> str:
    """Return an accessible HTTP URL for the current Ray Serve deployment.

    Notes:
        - Call after `serve.run()` from a client that can reach the Ray
          cluster (typically the head node).
        - Returns a URL like: http://<head-node-ip>:<http-port><route_prefix>

    Args:
        route_prefix: Optional route prefix to append to the base URL.
    """
    # 1. Determine head node IP. Prefer Ray cluster state; fall back to
    #    local hostname resolution for client-on-head scenarios.
    try:
        # ray.nodes() returns info for all nodes. Ray 2.x auto-registers
        # "node:__internal_head__" on the head node; some legacy setups also
        # mark it with a custom "head" resource. Accept either.
        for node in ray.nodes():
            if not node["Alive"]:
                continue
            resources = node.get("Resources", {})
            if "node:__internal_head__" in resources or resources.get("head"):
                head_ip = node["NodeManagerAddress"]
                break
        else:
            # If no head marker, fall back to the first alive node
            head_ip = ray.nodes()[0]["NodeManagerAddress"]
    except Exception:
        # Fallback: resolve local hostname (works when client runs on head)
        head_ip = socket.gethostbyname(socket.gethostname())

    # 2. 格式化 route_prefix
    if route_prefix and not route_prefix.startswith("/"):
        route_prefix = "/" + route_prefix

    serve_url = f"http://{head_ip}:{_SERVE_PORT}{route_prefix}"
    logger.info("Serve URL: %s", serve_url)
    return serve_url


def recovery_load_path(args: Namespace) -> Optional[str]:
    """Determine the checkpoint path to load for recovery, if applicable."""
    if args.save is not None and os.path.exists(os.path.join(args.save, "latest_checkpointed_iteration.txt")):
        args.no_load_optim = False
        args.no_load_rng = False
        args.finetune = False
        args.load = args.save


def compute_dp_size(config) -> int:
    """Compute data-parallel size from config for the actor role.

    For Megatron backend: dp_size = total_actor_gpus / (tp * pp * cp)
    """
    _, actor_total_gpus = config.resource.get("actor", (1, 1))
    tp = getattr(config, "tensor_model_parallel_size", 1)
    pp = getattr(config, "pipeline_model_parallel_size", 1)
    cp = getattr(config, "context_parallel_size", 1)
    dp_size = actor_total_gpus // (tp * pp * cp)
    if dp_size <= 0:
        raise ValueError(
            f"Computed dp_size={dp_size} is invalid. actor_total_gpus={actor_total_gpus}, tp={tp}, pp={pp}, cp={cp}"
        )
    return dp_size
