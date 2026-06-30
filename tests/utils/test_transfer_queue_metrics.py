# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import logging
from types import SimpleNamespace

import torch

from relax.components.rollout import summarize_tq_partitions
from relax.utils.data import stream_dataloader
from relax.utils import utils as utils_module
from relax.utils.utils import format_tq_payload_bytes, summarize_payload_bytes, transfer_batch_to_data_system


class _FakeSample:
    class Status:
        TRUNCATED = "truncated"

    def __init__(self, index: int):
        self.index = index
        self.tokens = [index, index + 1, index + 2]
        self.response_length = 2
        self.reward = 1.0
        self.status = "ok"
        self.loss_mask = [1, 1]
        self.metadata = None
        self.rollout_log_probs = [0.1, 0.2]
        self.rollout_routed_experts = None
        self.train_metadata = None
        self.multimodal_train_inputs = None
        self.teacher_log_probs = [0.3, 0.4]
        self.teacher_topk_token_ids = [[1, 2], [3, 4]]
        self.remove_sample = False

    def get_reward_value(self, args):
        return self.reward


class _FakeMetadata:
    def __init__(self, size: int):
        self.size = size
        self.custom_meta = None

    def update_custom_meta(self, custom_meta):
        self.custom_meta = custom_meta


class _FakeDataSystemClient:
    def __init__(self):
        self.put_partition_id = None
        self.metadata = _FakeMetadata(2)
        self.custom_meta_set = None

    async def async_put(self, data, partition_id):
        self.put_partition_id = partition_id
        return self.metadata

    async def async_set_custom_meta(self, metadata):
        self.custom_meta_set = metadata.custom_meta


def _args():
    return SimpleNamespace(
        custom_reward_post_process_path=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        grpo_std_normalization=False,
        n_samples_per_prompt=1,
        rollout_batch_size=2,
        multimodal_keys=None,
        debug_train_only=False,
        tgsopd_zmq_draft_verify=True,
    )


def test_payload_bytes_summary_handles_tensors_nested_dicts_and_lists():
    summary = summarize_payload_bytes(
        {
            "tokens": torch.ones((2, 3), dtype=torch.long),
            "nested": {"loss_masks": [torch.ones(4, dtype=torch.int32)]},
        }
    )

    assert summary["tokens"] == 2 * 3 * 8
    assert summary["nested.loss_masks"] == 4 * 4
    assert summary["nested"] == 4 * 4
    assert summary["total"] == summary["tokens"] + summary["nested"]
    formatted = format_tq_payload_bytes(summary, fields=("tokens", "loss_masks"))
    assert "payload_bytes_total=" in formatted
    assert "payload_bytes_tokens=48" in formatted
    assert "payload_bytes_loss_masks=0" in formatted


async def test_transfer_batch_to_data_system_logs_timing_and_payload_bytes(monkeypatch):
    client = _FakeDataSystemClient()
    samples = [[_FakeSample(1)], [_FakeSample(0)]]
    messages = []

    monkeypatch.setattr(utils_module.logger, "info", lambda message: messages.append(str(message)))

    await transfer_batch_to_data_system(_args(), samples, batch_count=3, rollout_id=7, data_system_client=client)

    assert client.put_partition_id == "train_7"
    assert client.custom_meta_set == [{"total_lengths": 3}, {"total_lengths": 3}]
    messages = "\n".join(messages)
    assert "[TGSOPD][transfer-queue] side=producer event=put_done" in messages
    assert "sort_flatten_ms=" in messages
    assert "convert_ms=" in messages
    assert "put_ms=" in messages
    assert "custom_meta_ms=" in messages
    assert "payload_bytes_total=" in messages
    assert "payload_bytes_tokens=" in messages
    assert "payload_bytes_teacher_topk_token_ids=" in messages


def test_summarize_tq_partitions_handles_empty_and_malformed_partitions():
    assert summarize_tq_partitions([], current_rollout_id=3, max_staleness=1) == {
        "partition_count": 0,
        "partition_min_step": -1,
        "partition_max_step": -1,
        "staleness_lag": 0,
        "local_step": 3,
        "max_staleness": 1,
    }

    summary = summarize_tq_partitions(["train_2", "bad", "train_5"], current_rollout_id=7, max_staleness=2)

    assert summary["partition_count"] == 3
    assert summary["partition_min_step"] == 2
    assert summary["partition_max_step"] == 5
    assert summary["staleness_lag"] == 6


def test_get_data_from_transfer_queue_empty_logs_consumer_timing(monkeypatch, caplog):
    class _FakeBatchMeta:
        size = 0

    class _FakeTqClient:
        def get_meta(self, **kwargs):
            return _FakeBatchMeta()

    args = SimpleNamespace(optimize_routing_replay=False)
    monkeypatch.setenv("TGSOPD_TQ_CONSUMER_LOG", "sample")
    monkeypatch.setenv("TGSOPD_TQ_CONSUMER_EMPTY_EVERY_N", "20")
    monkeypatch.setattr(stream_dataloader.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(stream_dataloader.mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(stream_dataloader.mpu, "get_tensor_model_parallel_group", lambda: object())
    monkeypatch.setattr(stream_dataloader.mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))

    def fake_broadcast_object_list(values, **kwargs):
        return None

    monkeypatch.setattr(stream_dataloader.dist, "broadcast_object_list", fake_broadcast_object_list)

    with caplog.at_level(logging.INFO, logger="relax.utils.data.stream_dataloader"):
        result = stream_dataloader.get_data_from_transfer_queue(
            args=args,
            tq_client=_FakeTqClient(),
            data_fields=["tokens"],
            batch_size=2,
            partition_id="train_0",
            task_name="actor",
            sampling_config={},
            batch_index=0,
            broadcast_pp=True,
        )

    assert result == (None, None)
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "[TGSOPD][transfer-queue] side=consumer event=fetch_done" in messages
    assert "empty=1" in messages
    assert "get_meta_ms=" in messages
    assert "get_data_ms=" in messages
    assert "broadcast_tp_ms=" in messages
    assert "broadcast_pp_ms=" in messages
    assert "empty_fetch_count=1" in messages
    assert "total_ms=" in messages
