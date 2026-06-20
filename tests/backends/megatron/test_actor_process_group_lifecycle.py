# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from unittest.mock import MagicMock

from relax.backends.megatron import actor as actor_module
from relax.backends.megatron.actor import MegatronTrainRayActor


class _RemoteMethod:
    def __init__(self, value=None):
        self.value = value
        self.calls = 0

    def remote(self):
        self.calls += 1
        return self.value


def _make_args(**overrides):
    args = {
        "debug_train_only": False,
        "debug_rollout_only": False,
        "offload_train": True,
        "offload_rollout": False,
        "use_fault_tolerance": False,
        "use_critic": False,
        "colocate": True,
        "distributed_timeout_minutes": 30,
        "ci_test": False,
        "keep_old_actor": False,
        "update_weights_interval": 1,
        "use_tgsopd": True,
        "tgsopd_mode": "legacy-zmq",
    }
    args.update(overrides)
    return Namespace(**args)


def _make_actor(args):
    train_actor = object.__new__(MegatronTrainRayActor)
    train_actor.args = args
    train_actor.role = "actor"
    train_actor.genrm_manager = None
    train_actor._torch_memory_saver_enabled = False
    train_actor.weight_updater = MagicMock()
    train_actor.rollout_manager = MagicMock()
    train_actor.rollout_manager.get_rollout_engines_and_lock = _RemoteMethod(([], None, 0, [], []))
    return train_actor


def _patch_update_weights_runtime(monkeypatch, destroy_process_groups):
    monkeypatch.setattr(actor_module.dist, "barrier", MagicMock())
    monkeypatch.setattr(actor_module.dist, "get_rank", MagicMock(return_value=0))
    monkeypatch.setattr(actor_module, "get_gloo_group", MagicMock(return_value="gloo"))
    monkeypatch.setattr(actor_module.ray, "get", MagicMock(side_effect=lambda value: value))
    monkeypatch.setattr(actor_module, "reload_process_groups", MagicMock())
    monkeypatch.setattr(actor_module, "destroy_process_groups", destroy_process_groups)
    monkeypatch.setattr(actor_module, "print_memory", MagicMock())


def _patch_sleep_runtime(monkeypatch, destroy_process_groups):
    monkeypatch.setattr(actor_module, "clear_memory", MagicMock())
    monkeypatch.setattr(actor_module, "destroy_process_groups", destroy_process_groups)
    monkeypatch.setattr(actor_module, "print_memory", MagicMock())


def _patch_wake_up_runtime(monkeypatch):
    monkeypatch.setattr(actor_module, "clear_memory", MagicMock())
    monkeypatch.setattr(actor_module, "reload_process_groups", MagicMock())
    monkeypatch.setattr(actor_module, "print_memory", MagicMock())


def test_sleep_legacy_zmq_tgsopd_uses_configured_destroy_delay(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)
    destroy_process_groups = MagicMock()

    monkeypatch.setenv("TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY", "0")
    _patch_sleep_runtime(monkeypatch, destroy_process_groups)

    train_actor.sleep()

    destroy_process_groups.assert_called_once_with(post_destroy_delay=0.0)


def test_sleep_legacy_zmq_tgsopd_destroys_process_groups_without_env(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)
    destroy_process_groups = MagicMock()

    _patch_sleep_runtime(monkeypatch, destroy_process_groups)

    train_actor.sleep()

    destroy_process_groups.assert_called_once_with()


def test_wake_up_legacy_zmq_tgsopd_can_skip_clear_memory_by_env(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)

    monkeypatch.setenv("TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY", "1")
    _patch_wake_up_runtime(monkeypatch)

    train_actor.wake_up()

    actor_module.clear_memory.assert_not_called()
    actor_module.reload_process_groups.assert_called_once_with(timeout_minutes=args.distributed_timeout_minutes)


def test_wake_up_legacy_zmq_tgsopd_clears_memory_without_env(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)

    _patch_wake_up_runtime(monkeypatch)

    train_actor.wake_up()

    actor_module.clear_memory.assert_called_once_with()
    actor_module.reload_process_groups.assert_called_once_with(timeout_minutes=args.distributed_timeout_minutes)


def test_update_weights_legacy_zmq_tgsopd_destroys_process_groups_without_env(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)
    destroy_process_groups = MagicMock()

    _patch_update_weights_runtime(monkeypatch, destroy_process_groups)

    train_actor.update_weights()

    train_actor.weight_updater.update_weights.assert_called_once()
    destroy_process_groups.assert_called_once_with()


def test_update_weights_legacy_zmq_tgsopd_uses_configured_destroy_delay(monkeypatch):
    args = _make_args()
    train_actor = _make_actor(args)
    destroy_process_groups = MagicMock()

    monkeypatch.setenv("TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY", "0")
    _patch_update_weights_runtime(monkeypatch, destroy_process_groups)

    train_actor.update_weights()

    train_actor.weight_updater.update_weights.assert_called_once()
    destroy_process_groups.assert_called_once_with(post_destroy_delay=0.0)
