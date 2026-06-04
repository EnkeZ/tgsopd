from __future__ import annotations

import sys
from types import SimpleNamespace

from relax.distributed.ray import placement_group as placement_group_module


class FakeRolloutManager:
    captured_options = None
    captured_remote_args = None

    @classmethod
    def options(cls, **kwargs):
        cls.captured_options = kwargs
        return cls

    @classmethod
    def remote(cls, *args, **kwargs):
        cls.captured_remote_args = (args, kwargs)
        return SimpleNamespace(get_num_rollout_per_epoch=SimpleNamespace(remote=lambda: "num_rollout_ref"))


def _base_args(**overrides):
    values = dict(
        tgsopd_mode="legacy-zmq",
        use_tgsopd=True,
        num_rollout=1,
        num_epoch=1,
        check_weight_update_equal=False,
        offload_rollout=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_rollout_manager(monkeypatch):
    FakeRolloutManager.captured_options = None
    FakeRolloutManager.captured_remote_args = None
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.rollout", SimpleNamespace(RolloutManager=FakeRolloutManager))
    monkeypatch.setattr(placement_group_module, "_get_head_node_id", lambda: "1" * 56)
    monkeypatch.setattr(placement_group_module.ray, "get", lambda ref: 1)


def test_native_tgsopd_rollout_manager_reserves_gpu_and_preserves_cuda_visibility(monkeypatch):
    _patch_rollout_manager(monkeypatch)
    args = _base_args(tgsopd_mode="native-sglang")

    placement_group_module.create_rollout_manager(
        args,
        pg="pg",
        data_source="data",
        runtime_env={"env_vars": {"EXISTING": "1"}},
    )

    options = FakeRolloutManager.captured_options
    assert options["num_gpus"] > 0
    env_vars = options["runtime_env"]["env_vars"]
    assert env_vars["EXISTING"] == "1"
    assert env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "1"
    assert env_vars["RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES"] == "1"
    assert env_vars["RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR"] == "1"


def test_non_native_tgsopd_rollout_manager_keeps_zero_gpu(monkeypatch):
    _patch_rollout_manager(monkeypatch)
    args = _base_args(tgsopd_mode="legacy-zmq")

    placement_group_module.create_rollout_manager(args, pg="pg", data_source="data", runtime_env=None)

    assert FakeRolloutManager.captured_options["num_gpus"] == 0
