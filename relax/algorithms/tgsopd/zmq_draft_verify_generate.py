# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""ZMQ outer-http draft/verify custom generation for TGSOPD."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from argparse import Namespace
from dataclasses import dataclass
from typing import Any

from relax.algorithms.tgsopd.channel import TGSOPDDraftAbortedError
from relax.algorithms.tgsopd.critical_path_trace import (
    TgsopdSampleTrace,
    finalize_sample_trace,
    new_sample_trace,
    read_tgsopd_active_samples,
    record_chunk_trace,
)
from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    close_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    is_student_draft_stateful_session_enabled,
    probe_tgsopd_stateful_session,
    reset_tgsopd_stateful_session,
)
from relax.algorithms.tgsopd.zmq_draft_student_coalescer import (
    get_student_draft_coalescer,
    is_student_draft_coalescer_enabled,
)
from relax.utils.logging_utils import get_logger
from relax.utils.types import Sample


@dataclass
class StudentDraftGenerateRoute:
    url: str
    mode: str
    worker_url: str | None = None
    fallback_reason: str | None = None


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


logger = get_logger(__name__)

ZMQ_DRAFT_VERIFY_GENERATE_FUNCTION_PATH = (
    "relax.algorithms.tgsopd.zmq_draft_verify_generate.generate_zmq_draft_verify_tgsopd"
)


def compute_accept_prefix_len(candidate_token_ids: list[int], topk_rows: list[list[int]]) -> int:
    accept_len = 0
    for token_id, topk in zip(candidate_token_ids, topk_rows):
        if int(token_id) not in {int(x) for x in topk}:
            break
        accept_len += 1
    return accept_len


def compute_teacher_topk_ranks(candidate_token_ids: list[int], topk_rows: list[list[int]]) -> list[int]:
    ranks = []
    for token_id, topk in zip(candidate_token_ids, topk_rows):
        rank = -1
        for idx, topk_token_id in enumerate(topk):
            if int(token_id) == int(topk_token_id):
                rank = idx
                break
        ranks.append(rank)
    return ranks


def build_teacher_topk_rank_diagnostic_message(
    *,
    req_id: str,
    start_step: int,
    prefix_len: int,
    draft_token_ids: list[int],
    topk_rows: list[list[int]],
    accept_len: int,
    effective_accept_len: int,
    ids_only_field: str,
    max_positions: int = 8,
) -> str:
    limit = max(0, int(max_positions))
    ranks = compute_teacher_topk_ranks(draft_token_ids, topk_rows)
    rank_labels = [rank if rank >= 0 else "miss" for rank in ranks[:limit]]
    mismatch_offset = int(accept_len) if int(accept_len) < len(draft_token_ids) else -1
    mismatch_token = draft_token_ids[mismatch_offset] if mismatch_offset >= 0 else None
    mismatch_topk = topk_rows[mismatch_offset] if mismatch_offset >= 0 and mismatch_offset < len(topk_rows) else []
    discarded_after_mismatch = len(draft_token_ids) - mismatch_offset - 1 if mismatch_offset >= 0 else 0
    return (
        "[TGSOPD][zmq-draft-topk-rank] "
        f"req={req_id} start_step={int(start_step)} prefix_len={int(prefix_len)} "
        f"draft_len={len(draft_token_ids)} accept_len={int(accept_len)} "
        f"effective_accept_len={int(effective_accept_len)} ids_only_field={ids_only_field or 'none'} "
        f"first_mismatch_offset={mismatch_offset} first_mismatch_global_step={int(start_step) + mismatch_offset} "
        f"student_rejected_token={mismatch_token} discarded_after_mismatch={discarded_after_mismatch} "
        f"draft_tokens={draft_token_ids[:limit]} ranks={rank_labels} first_topk={topk_rows[:1]} "
        f"mismatch_topk={mismatch_topk}"
    )


def maybe_log_teacher_topk_rank_diagnostic(
    stats: dict[str, Any],
    *,
    req_id: str,
    start_step: int,
    prefix_len: int,
    draft_token_ids: list[int],
    topk_rows: list[list[int]],
    accept_len: int,
    effective_accept_len: int,
) -> None:
    if not _env_flag("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG", default=False):
        return
    limit = int(os.environ.get("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG_LIMIT", "5") or 5)
    logged = int(stats.get("teacher_topk_rank_debug_logged", 0) or 0)
    if logged >= limit:
        return
    max_positions = int(os.environ.get("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG_POSITIONS", "8") or 8)
    logger.info(
        build_teacher_topk_rank_diagnostic_message(
            req_id=req_id,
            start_step=start_step,
            prefix_len=prefix_len,
            draft_token_ids=draft_token_ids,
            topk_rows=topk_rows,
            accept_len=accept_len,
            effective_accept_len=effective_accept_len,
            ids_only_field=str(stats.get("teacher_ids_only_field_name", "") or ""),
            max_positions=max_positions,
        )
    )
    stats["teacher_topk_rank_debug_logged"] = logged + 1


def maybe_log_student_recovery_diagnostic(
    stats: dict[str, Any],
    *,
    req_id: str,
    start_step: int,
    accept_len: int,
    recovery_topk: list[int],
    recovery_token: int,
    recovery_source: str,
) -> None:
    if not _env_flag("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG", default=False):
        return
    limit = int(os.environ.get("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG_LIMIT", "5") or 5)
    logged = int(stats.get("teacher_topk_rank_debug_logged", 0) or 0)
    if logged >= limit:
        return
    recovery_rank = -1
    for idx, token_id in enumerate(recovery_topk):
        if int(token_id) == int(recovery_token):
            recovery_rank = idx
            break
    logger.info(
        "[TGSOPD][zmq-draft-recovery] "
        "req=%s mismatch_offset=%s mismatch_global_step=%s recovery_source=%s "
        "recovery_token=%s recovery_rank=%s recovery_topk=%s",
        req_id,
        int(accept_len),
        int(start_step) + int(accept_len),
        recovery_source,
        int(recovery_token),
        recovery_rank if recovery_rank >= 0 else "miss",
        recovery_topk,
    )
    stats["teacher_topk_rank_debug_logged"] = logged + 1


def select_recovery_token(recovery_topk: list[int], eos_token_id: int | None) -> int:
    if recovery_topk:
        return int(recovery_topk[0])
    return int(eos_token_id or 0)


def init_zmq_draft_stats(draft_len: int, draft_len_min: int = 24, draft_len_max: int = 48) -> dict[str, Any]:
    return {
        "draft_len": int(draft_len),
        "draft_len_min": int(draft_len_min),
        "draft_len_max": int(draft_len_max),
        "draft_len_sum": 0,
        "draft_len_min_observed": 0,
        "draft_len_max_observed": 0,
        "draft_len_increase_chunks": 0,
        "draft_len_decrease_chunks": 0,
        "chunks": 0,
        "outer_student_http_calls": 0,
        "drafted_tokens": 0,
        "accepted_tokens": 0,
        "recovery_tokens": 0,
        "recovery_chunks": 0,
        "rejected_tokens": 0,
        "rejected_ratio": 0.0,
        "full_accept_chunks": 0,
        "acceptance_ratio": 0.0,
        "avg_accept_len": 0.0,
        "avg_draft_len": 0.0,
        "student_http_ms_per_chunk": 0.0,
        "teacher_replay_ms_per_chunk": 0.0,
        "verifier_queue_ms_per_chunk": 0.0,
        "accepted_tokens_per_student_http_call": 0.0,
        "accepted_tokens_per_teacher_call": 0.0,
        "draft_len_low_accept_streak_max": 0,
        "draft_len_high_accept_streak_max": 0,
        "draft_len_adjustment_cooldown_chunks": 0,
        "draft_len_last_adjustment": "none",
        "draft_len_last_effective_adjustment": "none",
        "draft_len_increase_total": 0,
        "draft_len_decrease_total": 0,
        "draft_len_cooldown_total": 0,
        "draft_len_clamped_total": 0,
        "draft_len_adaptive_policy": "accept_ratio",
        "draft_len_target_accepted_per_call": 28,
        "draft_len_latency_backoff_ms": 800.0,
        "draft_len_last_accept_ratio": 0.0,
        "draft_len_last_accepted_per_call": 0,
        "draft_len_last_student_http_ms": 0.0,
        "draft_len_last_latency_backoff_ms": 0.0,
        "draft_len_last_latency_too_high": False,
        "draft_len_target_latency_ms": 0.0,
        "draft_len_last_target_latency_ms": 0.0,
        "draft_len_last_latency_over_target": False,
        "draft_len_latency_high_streak_max": 0,
        "draft_len_last_scheduler_reason": "",
        "draft_len_last_cost_aware_p75": 0,
        "draft_len_last_cost_aware_target": 0,
        "draft_len_last_waste_ratio": 0.0,
        "student_draft_ms_sum": 0.0,
        "student_draft_ms_max": 0.0,
        "student_http_ms_sum": 0.0,
        "student_http_ms_max": 0.0,
        "pipeline_potential_overlap_ms_sum": 0.0,
        "pipeline_potential_overlap_ms_max": 0.0,
        "pipeline_teacher_wait_ms_sum": 0.0,
        "pipeline_teacher_wait_ms_max": 0.0,
        "pipeline_student_draft_ms_per_chunk": 0.0,
        "pipeline_full_accept_prefetch_eligible_chunks": 0,
        "pipeline_non_full_accept_chunks": 0,
        "pipeline_eos_after_accept_chunks": 0,
        "pipeline_overlap_opportunity_ratio": 0.0,
        "student_parse_ms_sum": 0.0,
        "student_parse_ms_max": 0.0,
        "student_logprob_parse_ms_sum": 0.0,
        "student_logprob_parse_ms_max": 0.0,
        "student_payload_bytes_sum": 0,
        "student_payload_bytes_max": 0,
        "student_response_bytes_sum": 0,
        "student_response_bytes_max": 0,
        "student_response_parse_ms_sum": 0.0,
        "student_response_parse_ms_max": 0.0,
        "student_client_http_ms_sum": 0.0,
        "student_client_http_ms_max": 0.0,
        "student_response_body_read_ms_sum": 0.0,
        "student_response_body_read_ms_max": 0.0,
        "student_json_parse_ms_sum": 0.0,
        "student_json_parse_ms_max": 0.0,
        "student_http_retry_count_sum": 0,
        "student_http_retry_count_max": 0,
        "student_sglang_queue_ms_sum": 0.0,
        "student_sglang_queue_ms_max": 0.0,
        "student_sglang_prefill_ms_sum": 0.0,
        "student_sglang_prefill_ms_max": 0.0,
        "student_sglang_decode_ms_sum": 0.0,
        "student_sglang_decode_ms_max": 0.0,
        "student_sglang_total_ms_sum": 0.0,
        "student_sglang_total_ms_max": 0.0,
        "student_sglang_timing_chunks": 0,
        "student_input_ids_len_sum": 0,
        "student_input_ids_len_max": 0,
        "student_returned_tokens_sum": 0,
        "student_returned_tokens_max": 0,
        "student_return_logprob_chunks": 0,
        "student_worker_hash": "",
        "student_cached_tokens": 0,
        "student_prompt_tokens": 0,
        "student_cache_metric_chunks": 0,
        "teacher_replay_ms_sum": 0.0,
        "teacher_replay_ms_max": 0.0,
        "teacher_payload_bytes_sum": 0,
        "teacher_payload_bytes_max": 0,
        "teacher_response_bytes_sum": 0,
        "teacher_response_bytes_max": 0,
        "teacher_response_parse_ms_sum": 0.0,
        "teacher_response_parse_ms_max": 0.0,
        "teacher_forced_replay_input_len_sum": 0,
        "teacher_forced_replay_input_len_max": 0,
        "teacher_topk_rows_sum": 0,
        "teacher_topk_rows_max": 0,
        "recovery_ms_sum": 0.0,
        "recovery_ms_max": 0.0,
        "recovery_student_sampling_chunks": 0,
        "recovery_teacher_top1_fallback_chunks": 0,
        "recovery_empty_topk_chunks": 0,
        "recovery_rank_sum": 0,
        "recovery_rank_max": 0,
        "teacher_replay_chunks": 0,
        "teacher_http_ms_sum": 0.0,
        "teacher_http_ms_max": 0.0,
        "verifier_queue_ms_sum": 0.0,
        "verifier_queue_ms_max": 0.0,
        "verifier_total_ms_sum": 0.0,
        "verifier_total_ms_max": 0.0,
        "coord_overhead_ms_sum": 0.0,
        "coord_overhead_ms_max": 0.0,
        "teacher_cached_tokens": 0,
        "teacher_prompt_tokens": 0,
        "teacher_completion_tokens": 0,
        "teacher_metrics_chunks": 0,
        "teacher_ids_only_requested_chunks": 0,
        "teacher_ids_only_field_present_chunks": 0,
        "teacher_ids_only_missed_chunks": 0,
        "teacher_ids_only_field_name": "",
        "teacher_fallback_input_top_logprobs_present_chunks": 0,
        "teacher_input_top_rows_sum": 0,
        "teacher_input_top_last_row_len_max": 0,
        "teacher_output_top_logprobs_present_chunks": 0,
        "student_rid_chunks": 0,
        "student_sticky_header_chunks": 0,
        "student_route_mode": "router",
        "student_direct_worker_enabled": False,
        "student_direct_worker_chunks": 0,
        "student_router_chunks": 0,
        "student_router_fallback_chunks": 0,
        "student_direct_worker_discovery_attempts": 0,
        "student_direct_worker_discovery_ms_sum": 0.0,
        "student_direct_worker_discovery_ms_max": 0.0,
        "student_direct_worker_discovery_errors": 0,
        "student_direct_worker_empty_discovery": 0,
        "student_direct_worker_post_errors": 0,
        "student_direct_worker_fallback_posts": 0,
        "student_direct_worker_count": 0,
        "student_direct_worker_route_reused_chunks": 0,
        "student_direct_worker_route_discovery_chunks": 0,
        "student_direct_worker_route_changed_chunks": 0,
        "student_direct_worker_route_fallback_chunks": 0,
        "student_stateful_session_requested": False,
        "student_stateful_session_enabled": False,
        "student_stateful_session_mode": "off",
        "student_stateful_session_probe_attempts": 0,
        "student_stateful_session_probe_errors": 0,
        "student_stateful_session_create_attempts": 0,
        "student_stateful_session_create_errors": 0,
        "student_stateful_session_generate_chunks": 0,
        "student_stateful_session_generate_errors": 0,
        "student_stateful_session_reset_attempts": 0,
        "student_stateful_session_reset_errors": 0,
        "student_stateful_session_close_attempts": 0,
        "student_stateful_session_close_errors": 0,
        "student_stateful_session_fallback_chunks": 0,
        "student_stateful_session_fallback_reason": "",
        "student_session_enabled": False,
        "student_session_generate_chunks": 0,
        "student_session_reset_chunks": 0,
        "student_session_fallback_chunks": 0,
        "student_session_fallback_reasons": "",
        "native_chunk_paired_enabled": False,
        "native_chunk_student_session": "off",
        "native_chunk_effective_student_session": "off",
        "native_chunk_session_fallback": "stateless",
        "native_chunk_reset_on_reject": False,
        "native_chunk_direct_worker_forced": False,
        "native_chunk_session_fallback_chunks": 0,
        "native_chunk_session_fallback_reasons": "",
        "student_stateful_session_probe_ms_sum": 0.0,
        "student_stateful_session_create_ms_sum": 0.0,
        "student_stateful_session_generate_ms_sum": 0.0,
        "student_stateful_session_generate_ms_max": 0.0,
        "student_coalescer_enabled": False,
        "student_coalescer_mode": "direct",
        "student_coalescer_queue_ms_sum": 0.0,
        "student_coalescer_queue_ms_max": 0.0,
        "student_coalescer_flush_size_sum": 0,
        "student_coalescer_flush_size_max": 0,
        "student_coalescer_physical_http_calls": 0,
        "student_coalescer_errors": 0,
        "pipeline_one_step_prefetch_enabled": False,
        "pipeline_prefetch_mode": "off",
        "pipeline_prefetch_full_accept_streak": 0,
        "pipeline_prefetch_full_accept_streak_required": 2,
        "pipeline_prefetch_gate_blocked_chunks": 0,
        "pipeline_prefetch_recovery_reset_chunks": 0,
        "pipeline_prefetch_submitted_chunks": 0,
        "pipeline_prefetch_adopted_chunks": 0,
        "pipeline_prefetch_discarded_chunks": 0,
        "pipeline_prefetch_cancelled_chunks": 0,
        "pipeline_prefetch_errors": 0,
        "pipeline_prefetch_wait_ms_sum": 0.0,
        "pipeline_prefetch_wait_ms_max": 0.0,
        "risk_prefetch_cap_discarded_chunks": 0,
        "tail_aware_enabled": 0,
        "tail_level_last": "none",
        "tail_policy_last": "none",
        "tail_watch_chunks": 0,
        "tail_tail_chunks": 0,
        "tail_severe_chunks": 0,
        "tail_good_accept_chunks": 0,
        "tail_recovery_limited_chunks": 0,
        "tail_draft_len_boosted_chunks": 0,
        "tail_small_prefetch_chunks": 0,
        "tail_medium_prefetch_chunks": 0,
        "tail_fast_prefetch_chunks": 0,
        "tail_prefetch_submitted_chunks": 0,
        "tail_prefetch_adopted_chunks": 0,
        "tail_prefetch_discarded_chunks": 0,
        "tail_prefetch_cancelled_chunks": 0,
        "tail_red_small_prefetch_chunks": 0,
        "tail_yellow_medium_prefetch_chunks": 0,
    }


def compute_json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def _coerce_int_metric(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _coerce_float_metric(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def format_tgsopd_attribution_log_fields(stats: dict[str, Any]) -> str:
    int_fields = (
        "student_payload_bytes_sum",
        "student_response_bytes_sum",
        "student_input_ids_len_sum",
        "student_returned_tokens_sum",
        "student_http_retry_count_sum",
        "student_http_retry_count_max",
        "student_sglang_timing_chunks",
        "teacher_payload_bytes_sum",
        "teacher_response_bytes_sum",
        "teacher_forced_replay_input_len_sum",
        "teacher_topk_rows_sum",
        "straggler_slowest_chunk_id",
        "draft_len_last_accepted_per_call",
        "draft_len_last_cost_aware_p75",
        "draft_len_last_cost_aware_target",
        "draft_len_last_latency_too_high",
        "draft_len_last_latency_over_target",
        "tail_aware_enabled",
        "tail_watch_chunks",
        "tail_tail_chunks",
        "tail_severe_chunks",
        "tail_good_accept_chunks",
        "tail_recovery_limited_chunks",
        "tail_draft_len_boosted_chunks",
        "tail_small_prefetch_chunks",
        "tail_medium_prefetch_chunks",
        "tail_fast_prefetch_chunks",
        "tail_prefetch_submitted_chunks",
        "tail_prefetch_adopted_chunks",
        "tail_prefetch_discarded_chunks",
        "tail_prefetch_cancelled_chunks",
        "tail_red_small_prefetch_chunks",
        "tail_yellow_medium_prefetch_chunks",
        "student_direct_worker_route_reused_chunks",
        "student_direct_worker_route_discovery_chunks",
        "student_direct_worker_route_changed_chunks",
        "student_direct_worker_route_fallback_chunks",
        "aborted",
    )
    float_fields = (
        "student_response_parse_ms_sum",
        "student_client_http_ms_sum",
        "student_client_http_ms_max",
        "student_response_body_read_ms_sum",
        "student_response_body_read_ms_max",
        "student_json_parse_ms_sum",
        "student_json_parse_ms_max",
        "student_sglang_queue_ms_sum",
        "student_sglang_queue_ms_max",
        "student_sglang_prefill_ms_sum",
        "student_sglang_prefill_ms_max",
        "student_sglang_decode_ms_sum",
        "student_sglang_decode_ms_max",
        "student_sglang_total_ms_sum",
        "student_sglang_total_ms_max",
        "student_direct_worker_discovery_ms_sum",
        "student_direct_worker_discovery_ms_max",
        "teacher_response_parse_ms_sum",
        "straggler_cost_per_progress_token",
        "draft_len_last_student_http_ms",
        "draft_len_last_latency_backoff_ms",
        "draft_len_last_target_latency_ms",
    )
    ratio_fields = ("draft_len_last_accept_ratio", "draft_len_last_waste_ratio")
    string_fields = (
        "student_worker_hash",
        "straggler_slowest_chunk_route_mode",
        "draft_len_last_scheduler_reason",
        "tail_level_last",
        "tail_policy_last",
        "abort_phase",
        "error_type",
        "error_message",
    )
    parts = [f"{field}={_coerce_int_metric(stats.get(field, 0))}" for field in int_fields]
    parts.extend(f"{field}={_coerce_float_metric(stats.get(field, 0.0)):.2f}" for field in float_fields)
    parts.extend(f"{field}={_coerce_float_metric(stats.get(field, 0.0)):.3f}" for field in ratio_fields)
    parts.extend(f"{field}={str(stats.get(field, '') or '')}" for field in string_fields)
    parts.extend(
        (
            f"tail_level={str(stats.get('tail_level_last', 'none') or 'none')}",
            f"tail_policy={str(stats.get('tail_policy_last', 'none') or 'none')}",
        )
    )
    parts.extend(
        (
            f"risk_attr={stats.get('risk_attribution_enabled')}",
            f"risk_mode={stats.get('risk_scheduler_mode')}",
            f"risk_conf_chunks={stats.get('risk_confidence_chunks')}",
            f"risk_tail_min={stats.get('risk_confidence_tail_min_last')}",
            f"risk_low={stats.get('risk_low_conf_count_last')}",
            f"risk_tail_low={stats.get('risk_tail_low_conf_count_last')}",
            f"risk_first_low={stats.get('risk_first_low_conf_pos_last')}",
            f"risk_level={stats.get('risk_level_last')}",
            f"risk_reason={stats.get('risk_reason_last')}",
            f"risk_score={float(stats.get('risk_score_last', 0.0) or 0.0):.2f}",
            f"risk_cap={stats.get('risk_cap_last')}",
            f"risk_cap_applied={stats.get('risk_cap_applied')}",
            f"risk_green={stats.get('risk_green_chunks')}",
            f"risk_yellow={stats.get('risk_yellow_chunks')}",
            f"risk_red={stats.get('risk_red_chunks')}",
            f"risk_mode_last={stats.get('risk_mode_last')}",
            f"risk_prefetch_blocked={stats.get('risk_prefetch_blocked')}",
            f"risk_guarded={stats.get('risk_guarded_chunks')}",
            f"risk_fast={stats.get('risk_fast_chunks')}",
        )
    )
    return " ".join(parts)


def _stable_url_hash(value: str | None) -> str:
    if not value:
        return ""
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8]


def build_tgsopd_straggler_summary(stats: dict[str, Any], chunk_traces: list[dict[str, Any]]) -> dict[str, Any]:
    progressed_tokens = int(stats.get("accepted_tokens", 0) or 0) + int(stats.get("recovery_tokens", 0) or 0)
    total_cost_ms = (
        float(stats.get("student_http_ms_sum", 0.0) or 0.0)
        + float(stats.get("teacher_replay_ms_sum", 0.0) or 0.0)
        + float(stats.get("student_response_parse_ms_sum", 0.0) or 0.0)
        + float(stats.get("teacher_response_parse_ms_sum", 0.0) or 0.0)
        + float(stats.get("recovery_ms_sum", 0.0) or 0.0)
    )
    slowest_chunk = max(chunk_traces, key=lambda item: float(item.get("chunk_elapsed_ms", 0.0) or 0.0), default={})
    return {
        "progressed_tokens": progressed_tokens,
        "total_cost_ms": total_cost_ms,
        "cost_per_progress_token": total_cost_ms / max(1, progressed_tokens),
        "slowest_chunk_id": int(slowest_chunk.get("chunk_id", -1)),
        "slowest_chunk_worker_hash": _stable_url_hash(str(slowest_chunk.get("worker_url", "") or "")),
        "slowest_chunk_route_mode": str(slowest_chunk.get("route_mode", "") or ""),
        "slowest_chunk_draft_len": int(slowest_chunk.get("draft_len", 0) or 0),
        "slowest_chunk_recovered": bool(slowest_chunk.get("recovered", False)),
    }


def _extract_sglang_token_metrics(response: dict[str, Any]) -> dict[str, int]:
    meta = response.get("meta_info", {}) or {}
    return {
        "cached_tokens": int(meta.get("cached_tokens", meta.get("cached_token_num", 0)) or 0),
        "prompt_tokens": int(meta.get("prompt_tokens", meta.get("prompt_token_num", 0)) or 0),
    }


def _coerce_seconds_or_ms_to_ms(value: Any) -> float:
    metric = _coerce_float_metric(value)
    if metric > 0.0 and metric < 10.0:
        return metric * 1000.0
    return metric


def _first_meta_timing_ms(meta_info: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in meta_info and meta_info.get(key) is not None:
            if key.endswith("_ms"):
                return _coerce_float_metric(meta_info.get(key))
            return _coerce_seconds_or_ms_to_ms(meta_info.get(key))
    return 0.0


def extract_sglang_timing_metrics(meta_info: dict[str, Any]) -> dict[str, float]:
    meta_info = meta_info or {}
    return {
        "queue": _first_meta_timing_ms(meta_info, ("queue_ms", "queue_time_ms", "queue_time", "queue")),
        "prefill": _first_meta_timing_ms(
            meta_info,
            (
                "prefill_ms",
                "prefill_time_ms",
                "prefill_time",
                "prefill",
                "prefill_launch_latency_ms",
                "prefill_launch_latency",
                "prefill_launch_delay_ms",
                "prefill_launch_delay",
            ),
        ),
        "decode": _first_meta_timing_ms(meta_info, ("decode_ms", "decode_time_ms", "decode_time", "decode")),
        "total": _first_meta_timing_ms(
            meta_info,
            ("total_ms", "total_time_ms", "total_time", "e2e_latency_ms", "e2e_latency", "latency_ms"),
        ),
    }


def _coerce_float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def extract_student_token_logprobs(meta_info: object, candidate_token_ids: list[int]) -> list[float]:
    if not isinstance(meta_info, dict):
        return []
    raw = meta_info.get("output_token_logprobs") or meta_info.get("token_logprobs")
    if not isinstance(raw, list):
        return []

    values: list[float] = []
    for row in raw[: len(candidate_token_ids)]:
        value: float | None
        if isinstance(row, (list, tuple)) and row:
            value = _coerce_float_or_none(row[0])
        elif isinstance(row, dict):
            if "logprob" in row:
                value = _coerce_float_or_none(row.get("logprob"))
            else:
                value = _coerce_float_or_none(row.get("log_prob"))
        else:
            value = _coerce_float_or_none(row)
        if value is None:
            return []
        values.append(value)
    if len(values) != len(candidate_token_ids):
        return []
    return values


def summarize_student_confidence(
    token_logprobs: list[float],
    *,
    low_conf_threshold: float = -5.0,
    tail_tokens: int = 8,
) -> dict[str, object]:
    if not token_logprobs:
        return {
            "has_confidence": False,
            "confidence_min": 0.0,
            "confidence_avg": 0.0,
            "confidence_tail_min": 0.0,
            "confidence_tail_avg": 0.0,
            "low_conf_count": 0,
            "tail_low_conf_count": 0,
            "first_low_conf_pos": -1,
        }

    threshold = float(low_conf_threshold)
    tail_len = max(1, int(tail_tokens))
    tail = token_logprobs[-tail_len:]
    low_positions = [idx for idx, value in enumerate(token_logprobs) if value <= threshold]
    tail_low_count = sum(1 for value in tail if value <= threshold)
    return {
        "has_confidence": True,
        "confidence_min": min(token_logprobs),
        "confidence_avg": sum(token_logprobs) / float(len(token_logprobs)),
        "confidence_tail_min": min(tail),
        "confidence_tail_avg": sum(tail) / float(len(tail)),
        "low_conf_count": len(low_positions),
        "tail_low_conf_count": tail_low_count,
        "first_low_conf_pos": low_positions[0] if low_positions else -1,
    }


def init_risk_scheduler_stats(*, attribution_enabled: bool, scheduler_mode: str) -> dict[str, object]:
    return {
        "risk_attribution_enabled": bool(attribution_enabled),
        "risk_scheduler_mode": str(scheduler_mode or "off"),
        "risk_confidence_chunks": 0,
        "risk_confidence_min_last": 0.0,
        "risk_confidence_avg_last": 0.0,
        "risk_confidence_tail_min_last": 0.0,
        "risk_confidence_tail_avg_last": 0.0,
        "risk_low_conf_count_last": 0,
        "risk_tail_low_conf_count_last": 0,
        "risk_first_low_conf_pos_last": -1,
        "risk_level_last": "off",
        "risk_reason_last": "off",
        "risk_score_last": 0.0,
        "risk_cap_last": 0,
        "risk_cap_applied": 0,
        "risk_green_chunks": 0,
        "risk_yellow_chunks": 0,
        "risk_red_chunks": 0,
        "risk_mode_last": "off",
        "risk_prefetch_blocked": 0,
        "risk_guarded_chunks": 0,
        "risk_fast_chunks": 0,
    }


def resolve_two_speed_scheduler_decision(
    risk: dict[str, object],
    *,
    base_prefetch_enabled: bool,
) -> dict[str, object]:
    level = str(risk.get("risk_level", "yellow") or "yellow")
    if level == "red":
        return {
            "risk_mode": "guarded",
            "prefetch_allowed": False,
            "verify_priority": "high",
            "verify_batch_deadline_ms": 0.0,
        }
    if level == "green":
        return {
            "risk_mode": "fast",
            "prefetch_allowed": bool(base_prefetch_enabled),
            "verify_priority": "normal",
            "verify_batch_deadline_ms": 1.0,
        }
    return {
        "risk_mode": "normal",
        "prefetch_allowed": bool(base_prefetch_enabled),
        "verify_priority": "normal",
        "verify_batch_deadline_ms": 0.0,
    }


def update_risk_attribution_stats(stats: dict[str, object], confidence_summary: dict[str, object]) -> None:
    if not bool(confidence_summary.get("has_confidence", False)):
        return
    stats["risk_confidence_chunks"] = int(stats.get("risk_confidence_chunks", 0) or 0) + 1
    stats["risk_confidence_min_last"] = float(confidence_summary.get("confidence_min", 0.0) or 0.0)
    stats["risk_confidence_avg_last"] = float(confidence_summary.get("confidence_avg", 0.0) or 0.0)
    stats["risk_confidence_tail_min_last"] = float(confidence_summary.get("confidence_tail_min", 0.0) or 0.0)
    stats["risk_confidence_tail_avg_last"] = float(confidence_summary.get("confidence_tail_avg", 0.0) or 0.0)
    stats["risk_low_conf_count_last"] = int(confidence_summary.get("low_conf_count", 0) or 0)
    stats["risk_tail_low_conf_count_last"] = int(confidence_summary.get("tail_low_conf_count", 0) or 0)
    stats["risk_first_low_conf_pos_last"] = int(confidence_summary.get("first_low_conf_pos", -1))


def update_risk_scheduler_stats(stats: dict[str, object], risk: dict[str, object], *, cap_applied: bool) -> None:
    level = str(risk.get("risk_level", "yellow") or "yellow")
    stats["risk_level_last"] = level
    stats["risk_reason_last"] = str(risk.get("risk_reason", "neutral") or "neutral")
    stats["risk_score_last"] = float(risk.get("risk_score", 0.0) or 0.0)
    cap = risk.get("risk_cap")
    stats["risk_cap_last"] = int(cap) if cap is not None else 0
    if bool(cap_applied):
        stats["risk_cap_applied"] = int(stats.get("risk_cap_applied", 0) or 0) + 1
    if level == "green":
        stats["risk_green_chunks"] = int(stats.get("risk_green_chunks", 0) or 0) + 1
    elif level == "red":
        stats["risk_red_chunks"] = int(stats.get("risk_red_chunks", 0) or 0) + 1
    else:
        stats["risk_yellow_chunks"] = int(stats.get("risk_yellow_chunks", 0) or 0) + 1


def estimate_draft_risk(
    confidence_summary: dict[str, object],
    *,
    recovered: bool,
    accept_ratio: float,
    full_accept_streak: int,
    student_http_ms: float,
    latency_backoff_ms: float,
    red_cap: int = 28,
    yellow_cap: int = 40,
) -> dict[str, object]:
    reasons: list[str] = []
    score = 0.0
    has_confidence = bool(confidence_summary.get("has_confidence", False))
    tail_low_count = int(confidence_summary.get("tail_low_conf_count", 0) or 0)
    low_count = int(confidence_summary.get("low_conf_count", 0) or 0)
    latency_too_high = float(latency_backoff_ms) > 0.0 and float(student_http_ms) > float(latency_backoff_ms)

    if recovered:
        score += 3.0
        reasons.append("recovery")
    if has_confidence and tail_low_count > 0:
        score += 2.0
        reasons.append("low_conf_tail")
    elif has_confidence and low_count > 0:
        score += 1.0
        reasons.append("low_conf")
    if float(accept_ratio) < 0.75:
        score += 1.5
        reasons.append("low_accept")
    if latency_too_high:
        score += 1.0
        reasons.append("latency")

    if score >= 2.0:
        return {
            "risk_level": "red",
            "risk_score": score,
            "risk_reason": "+".join(reasons) if reasons else "red",
            "risk_cap": max(1, int(red_cap)),
        }
    if has_confidence and int(full_accept_streak) >= 2 and float(accept_ratio) >= 0.95 and not latency_too_high:
        return {
            "risk_level": "green",
            "risk_score": score,
            "risk_reason": "stable_full_accept",
            "risk_cap": None,
        }
    return {
        "risk_level": "yellow",
        "risk_score": score,
        "risk_reason": "+".join(reasons) if reasons else "neutral",
        "risk_cap": max(1, int(yellow_cap)),
    }


def apply_risk_cap_to_draft_len(
    cost_aware_len: int,
    risk: dict[str, object],
    *,
    min_len: int,
    max_len: int,
) -> int:
    base = max(int(min_len), min(int(max_len), int(cost_aware_len)))
    cap = risk.get("risk_cap")
    if cap is None:
        return base
    try:
        cap_value = int(cap)
    except (TypeError, ValueError):
        return base
    capped = min(base, cap_value)
    return max(int(min_len), min(int(max_len), capped))


def classify_tail_state(args: Any, generated_tokens: int, chunks: int) -> dict[str, Any]:
    enabled = bool(getattr(args, "tgsopd_zmq_draft_tail_aware_scheduler", False))
    if not enabled:
        return {
            "tail_aware_enabled": False,
            "tail_level": "none",
            "tail_reason": "disabled",
            "tail_chunks": int(chunks),
            "tail_generated_tokens": int(generated_tokens),
        }

    watch_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_watch_chunks", 48))
    tail_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_chunks", 64))
    severe_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_severe_chunks", 80))
    generated_tokens = int(generated_tokens)
    chunks = int(chunks)

    if chunks >= 96:
        level = "severe"
        reason = "chunks_severe_absolute"
    elif generated_tokens >= 1536 and chunks >= severe_chunks:
        level = "severe"
        reason = "chunks_severe"
    elif generated_tokens >= 1024 and chunks >= tail_chunks:
        level = "tail"
        reason = "chunks_tail"
    elif generated_tokens >= 1024 and chunks >= watch_chunks:
        level = "watch"
        reason = "chunks_watch"
    else:
        level = "none"
        reason = "below_threshold"

    return {
        "tail_aware_enabled": True,
        "tail_level": level,
        "tail_reason": reason,
        "tail_chunks": chunks,
        "tail_generated_tokens": generated_tokens,
    }


def resolve_tail_aware_scheduler_decision(
    args: Any,
    tail_state: dict[str, Any],
    risk_decision: dict[str, Any] | None,
    next_draft_len: int,
    recent_accept_ratio: float,
    recent_recovery_chunks: int,
) -> dict[str, Any]:
    risk_decision = risk_decision or {}
    risk_level = str(risk_decision.get("risk_level") or "green")
    prefetch_allowed = bool(risk_decision.get("prefetch_allowed", True))
    enabled = bool(tail_state.get("tail_aware_enabled"))
    tail_level = str(tail_state.get("tail_level") or "none")
    result = {
        "tail_policy": "disabled" if not enabled else "none",
        "tail_level": tail_level,
        "tail_reason": str(tail_state.get("tail_reason") or "none"),
        "risk_level": risk_level,
        "draft_len": int(next_draft_len),
        "prefetch_allowed": prefetch_allowed,
        "tail_draft_len_boosted": False,
        "tail_small_prefetch": False,
        "tail_medium_prefetch": False,
        "tail_fast_prefetch": False,
        "tail_recovery_limited": False,
        "tail_good_accept": False,
    }
    if not enabled or tail_level == "none":
        return result

    small_prefetch = int(getattr(args, "tgsopd_zmq_draft_tail_small_prefetch", 12))
    medium_prefetch = int(getattr(args, "tgsopd_zmq_draft_tail_medium_prefetch", 32))
    fast_draft = int(getattr(args, "tgsopd_zmq_draft_tail_fast_draft", 64))
    recent_accept_ratio = float(recent_accept_ratio or 0.0)
    recent_recovery_chunks = int(recent_recovery_chunks or 0)

    if tail_level in ("tail", "severe") and risk_level != "red" and recent_accept_ratio >= 0.90 and recent_recovery_chunks <= 0:
        boosted_len = max(int(next_draft_len), fast_draft)
        result.update(
            {
                "tail_policy": "good_accept_fast",
                "draft_len": boosted_len,
                "prefetch_allowed": prefetch_allowed,
                "tail_draft_len_boosted": boosted_len > int(next_draft_len),
                "tail_fast_prefetch": True,
                "tail_good_accept": True,
            }
        )
        return result

    if risk_level == "red" or recent_recovery_chunks > 0:
        result.update(
            {
                "tail_policy": "red_small_prefetch",
                "draft_len": min(int(next_draft_len), small_prefetch),
                "prefetch_allowed": prefetch_allowed,
                "tail_small_prefetch": True,
                "tail_recovery_limited": True,
            }
        )
        return result

    if risk_level == "yellow" or tail_level == "watch":
        result.update(
            {
                "tail_policy": "yellow_medium_prefetch",
                "draft_len": min(int(next_draft_len), medium_prefetch),
                "prefetch_allowed": prefetch_allowed,
                "tail_medium_prefetch": True,
            }
        )
        return result

    result.update(
        {
            "tail_policy": "tail_fast_prefetch",
            "prefetch_allowed": prefetch_allowed,
            "tail_fast_prefetch": True,
        }
    )
    return result


def is_tail_aware_active_tail(stats: dict[str, Any]) -> bool:
    return bool(stats.get("tail_aware_enabled", 0)) and str(stats.get("tail_level_last") or "none") in (
        "watch",
        "tail",
        "severe",
    )


def update_tail_aware_scheduler_stats(stats: dict[str, Any], decision: dict[str, Any]) -> None:
    stats["tail_aware_enabled"] = 1
    tail_level = str(decision.get("tail_level") or "none")
    tail_policy = str(decision.get("tail_policy") or "none")
    stats["tail_level_last"] = tail_level
    stats["tail_policy_last"] = tail_policy
    if tail_level == "watch":
        stats["tail_watch_chunks"] = int(stats.get("tail_watch_chunks", 0) or 0) + 1
    elif tail_level == "tail":
        stats["tail_tail_chunks"] = int(stats.get("tail_tail_chunks", 0) or 0) + 1
    elif tail_level == "severe":
        stats["tail_severe_chunks"] = int(stats.get("tail_severe_chunks", 0) or 0) + 1
    if bool(decision.get("tail_good_accept", False)):
        stats["tail_good_accept_chunks"] = int(stats.get("tail_good_accept_chunks", 0) or 0) + 1
    if bool(decision.get("tail_recovery_limited", False)):
        stats["tail_recovery_limited_chunks"] = int(stats.get("tail_recovery_limited_chunks", 0) or 0) + 1
    if bool(decision.get("tail_draft_len_boosted", False)):
        stats["tail_draft_len_boosted_chunks"] = int(stats.get("tail_draft_len_boosted_chunks", 0) or 0) + 1
    if bool(decision.get("tail_small_prefetch", False)):
        stats["tail_small_prefetch_chunks"] = int(stats.get("tail_small_prefetch_chunks", 0) or 0) + 1
    if bool(decision.get("tail_medium_prefetch", False)):
        stats["tail_medium_prefetch_chunks"] = int(stats.get("tail_medium_prefetch_chunks", 0) or 0) + 1
    if bool(decision.get("tail_fast_prefetch", False)):
        stats["tail_fast_prefetch_chunks"] = int(stats.get("tail_fast_prefetch_chunks", 0) or 0) + 1
    if tail_policy == "red_small_prefetch":
        stats["tail_red_small_prefetch_chunks"] = int(stats.get("tail_red_small_prefetch_chunks", 0) or 0) + 1
    elif tail_policy == "yellow_medium_prefetch":
        stats["tail_yellow_medium_prefetch_chunks"] = int(stats.get("tail_yellow_medium_prefetch_chunks", 0) or 0) + 1


def update_prefetch_cap_invariant_stats(
    stats: dict[str, Any],
    prefetched: dict[str, Any] | None,
    *,
    capped_next_draft_len: int,
    risk_scheduler_mode: str,
) -> bool:
    if risk_scheduler_mode not in ("cap", "two_speed") or prefetched is None:
        return True
    if len(prefetched.get("candidate_token_ids", []) or []) <= int(capped_next_draft_len):
        return True
    stats["pipeline_prefetch_discarded_chunks"] += 1
    stats["risk_prefetch_cap_discarded_chunks"] = int(stats.get("risk_prefetch_cap_discarded_chunks", 0) or 0) + 1
    return False


def should_keep_one_step_prefetch_for_risk_decision(
    stats: dict[str, Any],
    *,
    prefetch_task_present: bool,
    prefetched: dict[str, Any] | None,
    risk_scheduler_mode: str,
    risk_scheduler_decision: dict[str, object],
) -> bool:
    if risk_scheduler_mode != "two_speed" or bool(risk_scheduler_decision.get("prefetch_allowed", True)):
        return True
    if not prefetch_task_present and prefetched is None:
        return True
    if prefetched is not None or prefetch_task_present:
        stats["pipeline_prefetch_discarded_chunks"] += 1
    if prefetch_task_present:
        stats["pipeline_prefetch_cancelled_chunks"] += 1
    stats["risk_prefetch_blocked"] = int(stats.get("risk_prefetch_blocked", 0) or 0) + 1
    return False


def record_student_http_timing(stats: dict[str, Any], timing: dict[str, Any] | None) -> None:
    timing = timing or {}
    metric_pairs = (
        ("student_client_http_ms", _coerce_float_metric(timing.get("total_ms", 0.0))),
        ("student_response_body_read_ms", _coerce_float_metric(timing.get("body_read_ms", 0.0))),
        ("student_json_parse_ms", _coerce_float_metric(timing.get("json_parse_ms", 0.0))),
    )
    for metric_name, metric_value in metric_pairs:
        stats[f"{metric_name}_sum"] += metric_value
        stats[f"{metric_name}_max"] = max(float(stats.get(f"{metric_name}_max", 0.0) or 0.0), metric_value)
    retry_count = _coerce_int_metric(timing.get("retry_count", 0))
    stats["student_http_retry_count_sum"] += retry_count
    stats["student_http_retry_count_max"] = max(
        int(stats.get("student_http_retry_count_max", 0) or 0), retry_count
    )


def record_student_sglang_timing(stats: dict[str, Any], meta_info: dict[str, Any] | None) -> None:
    timings = extract_sglang_timing_metrics(meta_info or {})
    if not any(value > 0.0 for value in timings.values()):
        return
    stats["student_sglang_timing_chunks"] += 1
    for name, value in timings.items():
        metric_name = f"student_sglang_{name}_ms"
        stats[f"{metric_name}_sum"] += value
        stats[f"{metric_name}_max"] = max(float(stats.get(f"{metric_name}_max", 0.0) or 0.0), value)


def record_student_runtime_attribution(
    stats: dict[str, Any],
    *,
    route: StudentDraftGenerateRoute,
    payload: dict[str, Any],
    response: dict[str, Any],
    response_parse_ms: float,
    input_ids_len: int,
    draft_len: int,
    returned_tokens: int,
    return_logprob: bool,
) -> None:
    payload_bytes = compute_json_payload_size(payload)
    response_bytes = compute_json_payload_size(response)
    stats["student_payload_bytes_sum"] += payload_bytes
    stats["student_payload_bytes_max"] = max(int(stats.get("student_payload_bytes_max", 0) or 0), payload_bytes)
    stats["student_response_bytes_sum"] += response_bytes
    stats["student_response_bytes_max"] = max(int(stats.get("student_response_bytes_max", 0) or 0), response_bytes)
    stats["student_response_parse_ms_sum"] += float(response_parse_ms)
    stats["student_response_parse_ms_max"] = max(
        float(stats.get("student_response_parse_ms_max", 0.0) or 0.0), float(response_parse_ms)
    )
    stats["student_input_ids_len_sum"] += int(input_ids_len)
    stats["student_input_ids_len_max"] = max(int(stats.get("student_input_ids_len_max", 0) or 0), int(input_ids_len))
    stats["student_returned_tokens_sum"] += int(returned_tokens)
    stats["student_returned_tokens_max"] = max(
        int(stats.get("student_returned_tokens_max", 0) or 0), int(returned_tokens)
    )
    if return_logprob:
        stats["student_return_logprob_chunks"] += 1
    if route.worker_url:
        stats["student_worker_hash"] = _stable_url_hash(route.worker_url)
    record_student_sglang_timing(stats, response.get("meta_info", {}) or {})
    token_metrics = _extract_sglang_token_metrics(response)
    if token_metrics["cached_tokens"] or token_metrics["prompt_tokens"]:
        stats["student_cached_tokens"] += token_metrics["cached_tokens"]
        stats["student_prompt_tokens"] += token_metrics["prompt_tokens"]
        stats["student_cache_metric_chunks"] += 1
def record_zmq_draft_latency(
    stats: dict[str, Any],
    *,
    student_draft_ms: float = 0.0,
    student_http_ms: float = 0.0,
    student_parse_ms: float = 0.0,
    student_logprob_parse_ms: float = 0.0,
    teacher_replay_ms: float = 0.0,
    recovery_ms: float = 0.0,
    cache_metrics: dict[str, int] | None = None,
    teacher_metrics: dict[str, Any] | None = None,
) -> None:
    stats["student_draft_ms_sum"] += float(student_draft_ms)
    stats["student_http_ms_sum"] += float(student_http_ms)
    stats["student_parse_ms_sum"] += float(student_parse_ms)
    stats["student_logprob_parse_ms_sum"] += float(student_logprob_parse_ms)
    stats["teacher_replay_ms_sum"] += float(teacher_replay_ms)
    stats["recovery_ms_sum"] += float(recovery_ms)
    stats["student_draft_ms_max"] = max(float(stats.get("student_draft_ms_max", 0.0)), float(student_draft_ms))
    stats["student_http_ms_max"] = max(float(stats.get("student_http_ms_max", 0.0)), float(student_http_ms))
    stats["student_parse_ms_max"] = max(float(stats.get("student_parse_ms_max", 0.0)), float(student_parse_ms))
    stats["student_logprob_parse_ms_max"] = max(
        float(stats.get("student_logprob_parse_ms_max", 0.0)), float(student_logprob_parse_ms)
    )
    stats["teacher_replay_ms_max"] = max(float(stats.get("teacher_replay_ms_max", 0.0)), float(teacher_replay_ms))
    stats["recovery_ms_max"] = max(float(stats.get("recovery_ms_max", 0.0)), float(recovery_ms))
    overlap_ms = min(float(student_http_ms), float(teacher_replay_ms))
    stats["pipeline_potential_overlap_ms_sum"] += overlap_ms
    stats["pipeline_potential_overlap_ms_max"] = max(
        float(stats.get("pipeline_potential_overlap_ms_max", 0.0)), overlap_ms
    )
    stats["pipeline_teacher_wait_ms_sum"] += float(teacher_replay_ms)
    stats["pipeline_teacher_wait_ms_max"] = max(
        float(stats.get("pipeline_teacher_wait_ms_max", 0.0)), float(teacher_replay_ms)
    )
    if teacher_replay_ms > 0:
        stats["teacher_replay_chunks"] += 1
    if teacher_metrics:
        for metric_name in (
            "teacher_payload_bytes",
            "teacher_response_bytes",
            "teacher_forced_replay_input_len",
            "teacher_topk_rows",
        ):
            metric_value = _coerce_int_metric(teacher_metrics.get(metric_name, 0))
            stats[f"{metric_name}_sum"] += metric_value
            stats[f"{metric_name}_max"] = max(stats.get(f"{metric_name}_max", 0) or 0, metric_value)
        metric_name = "teacher_response_parse_ms"
        metric_value = _coerce_float_metric(teacher_metrics.get(metric_name, 0.0))
        stats[f"{metric_name}_sum"] += metric_value
        stats[f"{metric_name}_max"] = max(stats.get(f"{metric_name}_max", 0.0) or 0.0, metric_value)
    if cache_metrics:
        teacher_http_ms = float(cache_metrics.get("teacher_http_ms", 0.0) or 0.0)
        verifier_queue_ms = float(cache_metrics.get("verifier_queue_ms", 0.0) or 0.0)
        verifier_total_ms = float(cache_metrics.get("verifier_total_ms", 0.0) or 0.0)
        coord_overhead_ms = max(0.0, float(teacher_replay_ms) - verifier_total_ms)
        stats["teacher_http_ms_sum"] += teacher_http_ms
        stats["verifier_queue_ms_sum"] += verifier_queue_ms
        stats["verifier_total_ms_sum"] += verifier_total_ms
        stats["coord_overhead_ms_sum"] += coord_overhead_ms
        stats["teacher_http_ms_max"] = max(float(stats.get("teacher_http_ms_max", 0.0)), teacher_http_ms)
        stats["verifier_queue_ms_max"] = max(float(stats.get("verifier_queue_ms_max", 0.0)), verifier_queue_ms)
        stats["verifier_total_ms_max"] = max(float(stats.get("verifier_total_ms_max", 0.0)), verifier_total_ms)
        stats["coord_overhead_ms_max"] = max(float(stats.get("coord_overhead_ms_max", 0.0)), coord_overhead_ms)
        stats["teacher_cached_tokens"] += int(cache_metrics.get("cached_tokens", 0))
        stats["teacher_prompt_tokens"] += int(cache_metrics.get("prompt_tokens", 0))
        stats["teacher_completion_tokens"] += int(cache_metrics.get("completion_tokens", 0))
        stats["teacher_metrics_chunks"] += 1
        stats["teacher_ids_only_requested_chunks"] += int(bool(cache_metrics.get("teacher_ids_only_requested", False)))
        stats["teacher_ids_only_field_present_chunks"] += int(
            bool(cache_metrics.get("teacher_ids_only_field_present", False))
        )
        stats["teacher_ids_only_missed_chunks"] += int(bool(cache_metrics.get("teacher_ids_only_missed", False)))
        ids_only_field_name = str(cache_metrics.get("teacher_ids_only_field_name", "") or "")
        if ids_only_field_name:
            stats["teacher_ids_only_field_name"] = ids_only_field_name
        stats["teacher_fallback_input_top_logprobs_present_chunks"] += int(
            bool(cache_metrics.get("teacher_fallback_input_top_logprobs_present", False))
        )
        stats["teacher_input_top_rows_sum"] += int(cache_metrics.get("teacher_input_top_rows", 0) or 0)
        stats["teacher_input_top_last_row_len_max"] = max(
            int(stats.get("teacher_input_top_last_row_len_max", 0) or 0),
            int(cache_metrics.get("teacher_input_top_last_row_len", 0) or 0),
        )
        stats["teacher_output_top_logprobs_present_chunks"] += int(
            bool(cache_metrics.get("teacher_output_top_logprobs_present", False))
        )


def extract_sglang_cache_metrics(meta_info: dict[str, Any]) -> dict[str, int]:
    return {
        "cached_tokens": int(meta_info.get("cached_tokens", meta_info.get("cached_token_num", 0)) or 0),
        "prompt_tokens": int(meta_info.get("prompt_tokens", meta_info.get("prompt_token_num", 0)) or 0),
        "completion_tokens": int(meta_info.get("completion_tokens", meta_info.get("completion_token_num", 0)) or 0),
    }


def select_sticky_worker_url(worker_urls: list[str], req_id: str) -> str:
    if not worker_urls:
        raise ValueError("worker_urls must not be empty")
    digest = hashlib.sha256(str(req_id).encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "big") % len(worker_urls)
    return worker_urls[idx].rstrip("/")


def resolve_student_draft_generate_url(args: Namespace) -> str:
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"


def is_student_draft_direct_worker_enabled(args: Namespace) -> bool:
    if bool(getattr(args, "tgsopd_native_chunk_paired", False)):
        return True
    value = getattr(args, "tgsopd_zmq_draft_direct_worker", None)
    if value is None:
        return _env_flag("TGSOPD_ZMQ_DRAFT_DIRECT_WORKER", default=False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _add_native_chunk_fallback_reason(stats: dict[str, Any], reason: str) -> None:
    reason = str(reason or "")
    if not reason:
        return
    reasons = stats.get("native_chunk_session_fallback_reasons", "")
    if isinstance(reasons, str):
        reason_set = {item for item in reasons.split(",") if item}
    elif isinstance(reasons, (list, tuple, set)):
        reason_set = {str(item) for item in reasons if item}
    elif reasons:
        reason_set = {str(reasons)}
    else:
        reason_set = set()
    reason_set.add(reason)
    stats["native_chunk_session_fallback_reasons"] = ",".join(sorted(reason_set))


def resolve_native_chunk_paired_config(args: Namespace, stats: dict[str, Any]) -> dict[str, Any]:
    enabled = bool(getattr(args, "tgsopd_native_chunk_paired", False))
    requested_session = str(getattr(args, "tgsopd_native_chunk_student_session", "off") or "off")
    if requested_session not in {"off", "stateful", "sglang-native"}:
        requested_session = "off"
    session_fallback = str(getattr(args, "tgsopd_native_chunk_session_fallback", "stateless") or "stateless")
    if session_fallback not in {"stateless", "fail-fast"}:
        session_fallback = "stateless"
    reset_on_reject = bool(getattr(args, "tgsopd_native_chunk_reset_on_reject", False))
    direct_worker_forced = bool(enabled and not bool(getattr(args, "tgsopd_zmq_draft_direct_worker", False)))
    effective_session = requested_session
    if enabled:
        setattr(args, "tgsopd_zmq_draft_direct_worker", True)
        if requested_session == "stateful":
            setattr(args, "tgsopd_zmq_draft_stateful_session", True)
        elif requested_session == "sglang-native":
            effective_session = "sglang-native"
            setattr(args, "tgsopd_native_session", True)
            setattr(args, "tgsopd_zmq_draft_stateful_session", False)

    stats["native_chunk_paired_enabled"] = enabled
    stats["native_chunk_student_session"] = requested_session
    stats["native_chunk_effective_student_session"] = effective_session if enabled else "off"
    stats["native_chunk_session_fallback"] = session_fallback
    stats["native_chunk_reset_on_reject"] = reset_on_reject
    stats["native_chunk_direct_worker_forced"] = direct_worker_forced
    return {
        "enabled": enabled,
        "student_session": effective_session if enabled else requested_session,
        "requested_student_session": requested_session,
        "session_fallback": session_fallback,
        "reset_on_reject": reset_on_reject,
        "direct_worker_forced": direct_worker_forced,
    }


def is_native_chunk_fail_fast_session_fallback(stats: dict[str, Any]) -> bool:
    return bool(stats.get("native_chunk_paired_enabled", False)) and str(
        stats.get("native_chunk_session_fallback", "stateless")
    ) == "fail-fast"


async def discover_student_draft_worker_urls(args: Namespace, get_fn: Any) -> list[str]:
    router_base = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    use_list_workers = bool(getattr(args, "use_slime_router", False))
    if not use_list_workers:
        try:
            import sglang_router
            from packaging.version import parse

            use_list_workers = parse(str(sglang_router.__version__)) <= parse("0.2.1")
        except Exception:
            use_list_workers = False

    if use_list_workers:
        response = await get_fn(f"{router_base}/list_workers")
        return [str(url).rstrip("/") for url in response.get("urls", []) if url]

    response = await get_fn(f"{router_base}/workers")
    return [str(worker.get("url")).rstrip("/") for worker in response.get("workers", []) if worker.get("url")]


async def resolve_student_draft_generate_route(
    args: Namespace,
    req_id: str,
    get_fn: Any,
    stats: dict[str, Any] | None = None,
) -> StudentDraftGenerateRoute:
    router_url = resolve_student_draft_generate_url(args)
    native_chunk_enabled = bool((stats or {}).get("native_chunk_paired_enabled", False))
    if not is_student_draft_direct_worker_enabled(args):
        return StudentDraftGenerateRoute(url=router_url, mode="router")

    if stats is not None:
        stats["student_direct_worker_enabled"] = True
        stats["student_direct_worker_discovery_attempts"] += 1
    try:
        discovery_start = time.perf_counter()
        worker_urls = await discover_student_draft_worker_urls(args, get_fn)
        discovery_ms = (time.perf_counter() - discovery_start) * 1000.0
        if stats is not None:
            stats["student_direct_worker_discovery_ms_sum"] += discovery_ms
            stats["student_direct_worker_discovery_ms_max"] = max(
                float(stats.get("student_direct_worker_discovery_ms_max", 0.0) or 0.0), discovery_ms
            )
    except Exception as exc:
        reason = type(exc).__name__
        if stats is not None:
            stats["student_direct_worker_discovery_errors"] += 1
            _add_native_chunk_fallback_reason(stats, reason)
        if native_chunk_enabled:
            raise RuntimeError(f"native chunk paired requires direct worker discovery: {reason}") from exc
        logger.warning("[TGSOPD][zmq-draft] direct worker discovery failed; fallback to router: %s", exc)
        return StudentDraftGenerateRoute(url=router_url, mode="router_fallback", fallback_reason=reason)

    if not worker_urls:
        if stats is not None:
            stats["student_direct_worker_empty_discovery"] += 1
            _add_native_chunk_fallback_reason(stats, "empty_workers")
        if native_chunk_enabled:
            raise RuntimeError("native chunk paired requires at least one direct worker")
        logger.warning("[TGSOPD][zmq-draft] direct worker discovery returned no workers; fallback to router")
        return StudentDraftGenerateRoute(url=router_url, mode="router_fallback", fallback_reason="empty_workers")

    if stats is not None:
        stats["student_direct_worker_count"] = max(
            int(stats.get("student_direct_worker_count", 0) or 0), len(worker_urls)
        )
    worker_url = select_sticky_worker_url(worker_urls, req_id)
    return StudentDraftGenerateRoute(url=f"{worker_url}/generate", mode="direct_worker", worker_url=worker_url)


def record_student_route(stats: dict[str, Any], route: StudentDraftGenerateRoute) -> None:
    stats["student_route_mode"] = route.mode
    previous_worker_url = str(stats.get("student_direct_worker_last_url", "") or "")
    current_worker_url = str(route.worker_url or "")
    if route.mode == "direct_worker":
        stats["student_direct_worker_enabled"] = True
        stats["student_direct_worker_chunks"] += 1
        if previous_worker_url:
            stats["student_direct_worker_route_reused_chunks"] += int(previous_worker_url == current_worker_url)
            stats["student_direct_worker_route_changed_chunks"] += int(previous_worker_url != current_worker_url)
        else:
            stats["student_direct_worker_route_discovery_chunks"] += 1
        stats["student_direct_worker_last_url"] = current_worker_url
    elif route.mode == "router_fallback":
        stats["student_direct_worker_enabled"] = True
        stats["student_router_fallback_chunks"] += 1
        stats["student_router_chunks"] += 1
        stats["student_direct_worker_route_fallback_chunks"] += 1
    else:
        stats["student_router_chunks"] += 1
        if bool(stats.get("student_direct_worker_enabled", False)):
            stats["student_direct_worker_route_fallback_chunks"] += 1


def build_student_draft_headers(args: Namespace, sample: Sample, req_id: str) -> dict[str, str] | None:
    if getattr(args, "sglang_router_policy", None) != "consistent_hashing":
        return None
    routing_key = getattr(sample, "session_id", None) or req_id
    if not routing_key:
        return None
    return {"X-SMG-Routing-Key": str(routing_key)}


def build_zmq_draft_verify_req_id(sample: Sample) -> str:
    base = None
    metadata = getattr(sample, "metadata", None)
    if isinstance(metadata, dict):
        base = metadata.get("tgsopd_req_id")
    if not base:
        base = getattr(sample, "session_id", None)
    if not base:
        base = getattr(sample, "uid", None) or getattr(sample, "id", None)
    if not base:
        base = "sample"
    return f"{base}:zmq-draft:{uuid.uuid4().hex}"


def build_student_draft_rid(req_id: str, start_step: int, attempt: int = 0) -> str:
    rid = f"{req_id}:draft:{int(start_step)}"
    if int(attempt) > 0:
        rid = f"{rid}:retry:{int(attempt)}"
    return rid


def build_student_draft_payload(
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    return_logprob: bool = True,
    rid: str | None = None,
    use_native_session: bool = False,
    session_id: str | None = None,
    last_session_rid: str | None = None,
    append_input_ids: list[int] | None = None,
) -> dict[str, Any]:
    if use_native_session:
        from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload as _build_sess

        return _build_sess(
            is_first=(last_session_rid is None),
            session_id=session_id or rid or "unknown",
            last_rid=last_session_rid,
            prefix_ids=prefix_ids,
            draft_len=current_draft_len,
            sampling_params=sampling_params,
            rid=rid,
            append_input_ids=append_input_ids,
        )
    payload = {
        "input_ids": list(prefix_ids),
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "return_logprob": bool(return_logprob),
    }
    if rid is not None:
        payload["rid"] = str(rid)
    return payload


def build_student_recovery_payload(
    *,
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    req_id: str,
    recovery_topk: list[int],
    eos_token_id: int | None,
) -> dict[str, Any]:
    from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
    from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor

    recovery_sampling_params = dict(sampling_params)
    recovery_sampling_params["max_new_tokens"] = 1
    recovery_sampling_params["top_k"] = -1
    custom_params = dict(recovery_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_req_id"] = req_id
    custom_params["tgsopd_allowed_token_ids"] = [int(token_id) for token_id in recovery_topk]
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    recovery_sampling_params["custom_params"] = custom_params
    return {
        "input_ids": list(prefix_ids),
        "sampling_params": recovery_sampling_params,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": encode_tgsopd_paired_rid(req_id, recovery_topk, eos_token_id),
        "routing_key": req_id,
    }


def record_student_request_metadata(stats: dict[str, Any], headers: dict[str, str] | None, rid: str | None) -> None:
    if rid:
        stats["student_rid_chunks"] += 1
    if headers and "X-SMG-Routing-Key" in headers:
        stats["student_sticky_header_chunks"] += 1


def record_student_coalescer_result(stats: dict[str, Any], result: Any) -> None:
    stats["student_coalescer_mode"] = str(getattr(result, "mode", "single") or "single")
    queue_wait_ms = float(getattr(result, "queue_wait_ms", 0.0) or 0.0)
    flush_size = int(getattr(result, "flush_size", 1) or 1)
    stats["student_coalescer_queue_ms_sum"] += queue_wait_ms
    stats["student_coalescer_queue_ms_max"] = max(
        float(stats.get("student_coalescer_queue_ms_max", 0.0) or 0.0), queue_wait_ms
    )
    stats["student_coalescer_flush_size_sum"] += flush_size
    stats["student_coalescer_flush_size_max"] = max(
        int(stats.get("student_coalescer_flush_size_max", 0) or 0), flush_size
    )
    physical_http_calls = float(getattr(result, "physical_http_calls", 1.0) or 0.0)
    stats["student_coalescer_physical_http_calls"] += physical_http_calls


async def resolve_student_draft_stateful_session(
    args: Namespace,
    route: StudentDraftGenerateRoute | None,
    req_id: str,
    post_fn: Any,
    stats: dict[str, Any],
) -> TgsopdStatefulSessionClient | None:
    stats["student_stateful_session_requested"] = is_student_draft_stateful_session_enabled(args)
    if not stats["student_stateful_session_requested"]:
        return None
    if route is None or route.mode != "direct_worker" or not route.worker_url:
        stats["student_stateful_session_enabled"] = False
        stats["student_stateful_session_mode"] = "direct_worker_required"
        stats["student_stateful_session_fallback_reason"] = "direct_worker_required"
        _add_native_chunk_fallback_reason(stats, "direct_worker_required")
        if is_native_chunk_fail_fast_session_fallback(stats):
            raise RuntimeError("native chunk paired stateful session requires direct worker route")
        return None

    worker_url = route.worker_url.rstrip("/")
    try:
        probe_start = time.perf_counter()
        stats["student_stateful_session_probe_attempts"] += 1
        available, mode, reasons = await probe_tgsopd_stateful_session(worker_url, post_fn)
        stats["student_stateful_session_probe_ms_sum"] += (time.perf_counter() - probe_start) * 1000.0
        if not available:
            stats["student_stateful_session_mode"] = mode
            stats["student_stateful_session_fallback_reason"] = ",".join(reasons) or "probe_unavailable"
            _add_native_chunk_fallback_reason(stats, stats["student_stateful_session_fallback_reason"])
            if is_native_chunk_fail_fast_session_fallback(stats):
                raise RuntimeError(
                    f"native chunk paired stateful session unavailable: "
                    f"{stats['student_stateful_session_fallback_reason']}"
                )
            return None

        create_start = time.perf_counter()
        stats["student_stateful_session_create_attempts"] += 1
        client = await create_tgsopd_stateful_session(worker_url, post_fn, session_id=req_id)
        stats["student_stateful_session_create_ms_sum"] += (time.perf_counter() - create_start) * 1000.0
        stats["student_stateful_session_enabled"] = True
        stats["student_stateful_session_mode"] = client.mode
        return client
    except Exception as exc:
        if stats["student_stateful_session_create_attempts"]:
            stats["student_stateful_session_create_errors"] += 1
        else:
            stats["student_stateful_session_probe_errors"] += 1
        stats["student_stateful_session_enabled"] = False
        previous_reason = str(stats.get("student_stateful_session_fallback_reason", "") or "")
        stats["student_stateful_session_mode"] = "fallback_stateless"
        if not previous_reason:
            stats["student_stateful_session_fallback_reason"] = type(exc).__name__
            _add_native_chunk_fallback_reason(stats, type(exc).__name__)
        logger.warning("[TGSOPD][zmq-draft] stateful session setup failed for req=%s: %s", req_id, exc)
        if is_native_chunk_fail_fast_session_fallback(stats):
            raise
        return None


async def post_student_draft_generate(
    args: Namespace,
    post_fn: Any,
    stats: dict[str, Any],
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None,
    req_id: str,
    start_step: int,
    timeout_ms: int,
    fallback_url: str | None = None,
    route_mode: str = "router",
) -> dict[str, Any]:
    try:
        if not is_student_draft_coalescer_enabled(args):
            response = await post_fn(url, payload, headers=headers)
            if isinstance(response, tuple) and len(response) == 2:
                parsed_response, timing = response
                record_student_http_timing(stats, timing)
                return parsed_response
            return response
        stats["student_coalescer_enabled"] = True
        routing_key = headers.get("X-SMG-Routing-Key") if headers else None
        result = await get_student_draft_coalescer(args, post_fn=post_fn).submit(
            url=url,
            payload=payload,
            headers=headers,
            req_id=req_id,
            start_step=start_step,
            routing_key=routing_key,
            timeout_ms=timeout_ms,
        )
        record_student_coalescer_result(stats, result)
        response = result.response
        if isinstance(response, tuple) and len(response) == 2:
            parsed_response, timing = response
            record_student_http_timing(stats, timing)
            return parsed_response
        return response
    except Exception:
        if is_student_draft_coalescer_enabled(args):
            stats["student_coalescer_errors"] += 1
        if route_mode == "direct_worker":
            stats["student_direct_worker_post_errors"] += 1
            if fallback_url and not bool(stats.get("native_chunk_paired_enabled", False)):
                stats["student_direct_worker_fallback_posts"] += 1
                stats["student_direct_worker_route_fallback_chunks"] += 1
                logger.warning(
                    "[TGSOPD][zmq-draft] direct student POST failed for req=%s step=%s; fallback to router",
                    req_id,
                    start_step,
                )
                fallback_response = await post_fn(fallback_url, payload, headers=headers)
                if isinstance(fallback_response, tuple) and len(fallback_response) == 2:
                    parsed_response, timing = fallback_response
                    record_student_http_timing(stats, timing)
                    return parsed_response
                return fallback_response
        raise


def extract_candidate_logprobs(meta_info: dict[str, Any], candidate_count: int) -> list[float]:
    output_logprobs = (meta_info or {}).get("output_token_logprobs", [])
    candidate_logprobs: list[float] = []
    for i in range(int(candidate_count)):
        if isinstance(output_logprobs, list) and i < len(output_logprobs):
            entry = output_logprobs[i]
            if isinstance(entry, (list, tuple)) and entry:
                candidate_logprobs.append(float(entry[0]))
            elif isinstance(entry, dict):
                candidate_logprobs.append(float(entry.get("logprob", 0.0)))
            else:
                candidate_logprobs.append(0.0)
        else:
            candidate_logprobs.append(0.0)
    return candidate_logprobs


def extract_single_output_token(response: dict[str, Any]) -> tuple[int | None, float]:
    output_ids = response.get("output_ids", []) if isinstance(response, dict) else []
    if not output_ids:
        return None, 0.0
    token_id = int(output_ids[0])
    logprobs = extract_candidate_logprobs(response.get("meta_info", {}) or {}, candidate_count=1)
    return token_id, float(logprobs[0]) if logprobs else 0.0


def _refresh_zmq_draft_acceptance_stats(stats: dict[str, Any]) -> None:
    chunks = int(stats.get("chunks", 0) or 0)
    drafted_tokens = int(stats.get("drafted_tokens", 0) or 0)
    accepted_tokens = int(stats.get("accepted_tokens", 0) or 0)
    rejected_tokens = int(stats.get("rejected_tokens", 0) or 0)
    stats["acceptance_ratio"] = float(accepted_tokens) / float(drafted_tokens) if drafted_tokens else 0.0
    stats["rejected_ratio"] = float(rejected_tokens) / float(drafted_tokens) if drafted_tokens else 0.0
    stats["avg_accept_len"] = float(accepted_tokens) / float(chunks) if chunks else 0.0
    stats["avg_draft_len"] = float(stats.get("draft_len_sum", 0) or 0) / float(chunks) if chunks else 0.0


def record_zmq_draft_chunk(
    stats: dict[str, Any],
    drafted: int,
    accepted: int,
    recovered: bool,
    *,
    effective_accepted: int | None = None,
    eos_after_accept: bool = False,
    has_remaining_after_accept: bool = False,
) -> None:
    drafted = int(drafted)
    accepted = int(accepted)
    accepted_for_stats = int(accepted if effective_accepted is None else effective_accepted)
    accepted_for_stats = max(0, min(drafted, accepted_for_stats))
    stats["chunks"] += 1
    stats["outer_student_http_calls"] += 1
    stats["drafted_tokens"] += drafted
    stats["accepted_tokens"] += accepted_for_stats
    stats["rejected_tokens"] += max(0, drafted - accepted_for_stats)
    stats["draft_len_sum"] += drafted
    if drafted > 0:
        observed_min = int(stats.get("draft_len_min_observed", 0) or 0)
        stats["draft_len_min_observed"] = drafted if observed_min == 0 else min(observed_min, drafted)
        stats["draft_len_max_observed"] = max(int(stats.get("draft_len_max_observed", 0) or 0), drafted)
    if recovered:
        stats["recovery_tokens"] += 1
        stats["recovery_chunks"] += 1
    full_accept = drafted > 0 and accepted_for_stats == drafted
    if full_accept:
        stats["full_accept_chunks"] += 1
    if eos_after_accept:
        stats["pipeline_eos_after_accept_chunks"] += 1
    elif full_accept and has_remaining_after_accept:
        stats["pipeline_full_accept_prefetch_eligible_chunks"] += 1
    elif not full_accept or recovered:
        stats["pipeline_non_full_accept_chunks"] += 1
    _refresh_zmq_draft_acceptance_stats(stats)


def record_adaptive_draft_state(stats: dict[str, Any], state: dict[str, Any]) -> None:
    stats["draft_len_low_accept_streak_max"] = max(
        int(stats.get("draft_len_low_accept_streak_max", 0) or 0),
        int(state.get("low_accept_streak", 0) or 0),
    )
    stats["draft_len_high_accept_streak_max"] = max(
        int(stats.get("draft_len_high_accept_streak_max", 0) or 0),
        int(state.get("high_accept_streak", 0) or 0),
    )
    stats["draft_len_adjustment_cooldown_chunks"] = int(state.get("draft_len_cooldown", 0) or 0)
    stats["draft_len_last_adjustment"] = str(state.get("last_adjustment", "none") or "none")
    stats["draft_len_last_effective_adjustment"] = str(
        state.get(
            "last_effective_adjustment",
            stats.get("draft_len_last_effective_adjustment", "none"),
        )
        or "none"
    )
    stats["draft_len_increase_total"] = int(state.get("draft_len_increase_total", 0) or 0)
    stats["draft_len_decrease_total"] = int(state.get("draft_len_decrease_total", 0) or 0)
    stats["draft_len_cooldown_total"] = int(state.get("draft_len_cooldown_total", 0) or 0)
    stats["draft_len_clamped_total"] = int(state.get("draft_len_clamped_total", 0) or 0)
    stats["draft_len_last_accept_ratio"] = float(state.get("last_accept_ratio", 0.0) or 0.0)
    stats["draft_len_last_accepted_per_call"] = int(state.get("last_accepted_per_call", 0) or 0)
    stats["draft_len_last_student_http_ms"] = float(state.get("last_student_http_ms", 0.0) or 0.0)
    stats["draft_len_last_latency_backoff_ms"] = float(state.get("last_latency_backoff_ms", 0.0) or 0.0)
    stats["draft_len_last_latency_too_high"] = bool(state.get("last_latency_too_high", False))
    stats["draft_len_last_target_latency_ms"] = float(state.get("last_target_latency_ms", 0.0) or 0.0)
    stats["draft_len_last_latency_over_target"] = bool(state.get("last_latency_over_target", False))
    stats["draft_len_latency_high_streak_max"] = max(
        int(stats.get("draft_len_latency_high_streak_max", 0) or 0),
        int(state.get("latency_high_streak", 0) or 0),
    )
    stats["draft_len_last_scheduler_reason"] = str(state.get("last_latency_scheduler_reason", "") or "")
    stats["draft_len_last_cost_aware_p75"] = int(state.get("last_cost_aware_p75", 0) or 0)
    stats["draft_len_last_cost_aware_target"] = int(state.get("last_cost_aware_target", 0) or 0)
    stats["draft_len_last_waste_ratio"] = float(state.get("last_waste_ratio", 0.0) or 0.0)


def finalize_zmq_draft_stats(stats: dict[str, Any]) -> None:
    chunks = int(stats.get("chunks", 0) or 0)
    student_calls = int(stats.get("outer_student_http_calls", 0) or 0)
    if chunks > 0:
        stats["student_http_ms_per_chunk"] = float(stats.get("student_http_ms_sum", 0.0) or 0.0) / float(chunks)
        stats["teacher_replay_ms_per_chunk"] = float(stats.get("teacher_replay_ms_sum", 0.0) or 0.0) / float(chunks)
        stats["verifier_queue_ms_per_chunk"] = float(stats.get("verifier_queue_ms_sum", 0.0) or 0.0) / float(chunks)
        stats["pipeline_student_draft_ms_per_chunk"] = float(
            stats.get("student_draft_ms_sum", 0.0) or 0.0
        ) / float(chunks)
    else:
        stats["student_http_ms_per_chunk"] = 0.0
        stats["teacher_replay_ms_per_chunk"] = 0.0
        stats["verifier_queue_ms_per_chunk"] = 0.0
        stats["pipeline_student_draft_ms_per_chunk"] = 0.0
    stats["accepted_tokens_per_student_http_call"] = (
        float(stats.get("accepted_tokens", 0) or 0) / float(student_calls) if student_calls else 0.0
    )
    teacher_calls = int(stats.get("teacher_replay_chunks", 0) or 0) or chunks
    stats["accepted_tokens_per_teacher_call"] = (
        float(stats.get("accepted_tokens", 0) or 0) / float(teacher_calls) if teacher_calls else 0.0
    )
    stats["student_session_enabled"] = bool(stats.get("student_stateful_session_enabled", False))
    stats["student_session_generate_chunks"] = int(stats.get("student_stateful_session_generate_chunks", 0) or 0)
    stats["student_session_reset_chunks"] = int(stats.get("student_stateful_session_reset_attempts", 0) or 0)
    stats["student_session_fallback_chunks"] = int(stats.get("student_stateful_session_fallback_chunks", 0) or 0)
    fallback_reasons = stats.get("student_session_fallback_reasons", "")
    if fallback_reasons is None:
        reason_set = set()
    elif isinstance(fallback_reasons, str):
        reason_set = {reason for reason in fallback_reasons.split(",") if reason}
    elif isinstance(fallback_reasons, (list, tuple, set)):
        reason_set = {str(reason) for reason in fallback_reasons if reason}
    else:
        reason_set = {str(fallback_reasons)}
    stateful_reason = str(stats.get("student_stateful_session_fallback_reason", "") or "")
    if stateful_reason:
        reason_set.update(reason for reason in stateful_reason.split(",") if reason)
    stats["student_session_fallback_reasons"] = ",".join(sorted(reason_set))
    stats["native_chunk_session_fallback_chunks"] = int(stats.get("student_session_fallback_chunks", 0) or 0)
    native_reasons = stats.get("native_chunk_session_fallback_reasons", "")
    if isinstance(native_reasons, str):
        native_reason_set = {reason for reason in native_reasons.split(",") if reason}
    elif isinstance(native_reasons, (list, tuple, set)):
        native_reason_set = {str(reason) for reason in native_reasons if reason}
    elif native_reasons:
        native_reason_set = {str(native_reasons)}
    else:
        native_reason_set = set()
    native_reason_set.update(reason_set)
    stats["native_chunk_session_fallback_reasons"] = ",".join(sorted(native_reason_set))
    _refresh_zmq_draft_acceptance_stats(stats)
    pipeline_denominator_ms = float(stats.get("student_draft_ms_sum", 0.0) or 0.0) + float(
        stats.get("teacher_replay_ms_sum", 0.0) or 0.0
    )
    stats["pipeline_overlap_opportunity_ratio"] = (
        float(stats.get("pipeline_potential_overlap_ms_sum", 0.0) or 0.0) / pipeline_denominator_ms
        if pipeline_denominator_ms > 0
        else 0.0
    )


def finalize_tgsopd_critical_path_trace(
    sample: Sample,
    stats: dict[str, Any],
    trace: TgsopdSampleTrace,
    *,
    completed_at_ms: float,
) -> None:
    summary = finalize_sample_trace(trace, completed_at_ms=completed_at_ms)
    if not isinstance(getattr(sample, "metadata", None), dict):
        sample.metadata = {}
    metadata = sample.metadata
    metadata["tgsopd_critical_path"] = summary
    straggler_summary = build_tgsopd_straggler_summary(stats, summary.get("chunk_traces", []))
    metadata["tgsopd_straggler_summary"] = straggler_summary
    for key, value in straggler_summary.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            stats[f"straggler_{key}"] = value
        elif isinstance(value, str):
            stats[f"straggler_{key}"] = value
    stats["critical_path_sample_completion_ms"] = float(summary.get("sample_completion_ms", 0.0) or 0.0)
    stats["critical_path_tail_active_le_2_ms"] = float(summary.get("tail_active_le_2_ms", 0.0) or 0.0)
    stats["critical_path_active_start_min"] = int(summary.get("active_start_min", 0) or 0)
    stats["critical_path_active_start_max"] = int(summary.get("active_start_max", 0) or 0)
    stats["critical_path_active_end_min"] = int(summary.get("active_end_min", 0) or 0)
    stats["critical_path_active_end_max"] = int(summary.get("active_end_max", 0) or 0)
    stats["critical_path_tail_le2_chunks"] = int(summary.get("tail_active_le_2_chunks", 0) or 0)
    stats["critical_path_slowest_worker_url_hash"] = str(summary.get("slowest_worker_url_hash", "") or "")
    stats["critical_path_chunks"] = int(summary.get("chunks", 0) or 0)
    stats["critical_path_recovery_chunks"] = int(summary.get("recovery_chunks", 0) or 0)
    stats["critical_path_student_http_ms_sum"] = float(summary.get("student_http_ms_sum", 0.0) or 0.0)
    stats["critical_path_teacher_wait_ms_sum"] = float(summary.get("teacher_wait_ms_sum", 0.0) or 0.0)


def update_adaptive_draft_len(
    current_draft_len: int,
    *,
    drafted: int,
    accepted: int,
    recovered: bool,
    min_len: int = 24,
    max_len: int = 48,
    step: int = 4,
) -> int:
    if drafted <= 0:
        return max(min_len, min(max_len, int(current_draft_len)))
    accept_ratio = float(accepted) / float(drafted)
    next_len = int(current_draft_len)
    if accept_ratio <= 0.5:
        next_len -= int(step)
    elif recovered and accept_ratio < 0.75:
        next_len -= int(step)
    elif accept_ratio >= 0.85:
        next_len += int(step)
    return max(int(min_len), min(int(max_len), next_len))


def compute_latency_aware_draft_signals(
    *,
    drafted: int,
    accepted: int,
    recovered: bool,
    target_accepted_per_call: int,
    student_http_ms: float,
    target_latency_ms: float,
    latency_backoff_ms: float,
) -> dict[str, object]:
    drafted = int(drafted)
    accepted = int(accepted)
    target = max(1, int(target_accepted_per_call))
    accept_ratio = float(accepted) / float(drafted) if drafted > 0 else 0.0
    latency_backoff = max(0.0, float(latency_backoff_ms))
    target_latency = max(0.0, float(target_latency_ms))
    student_latency = max(0.0, float(student_http_ms))
    latency_too_high = latency_backoff > 0 and student_latency > latency_backoff
    latency_over_target = target_latency > 0 and student_latency > target_latency
    latency_high = latency_too_high or latency_over_target
    good_accept = drafted > 0 and accepted == drafted and accepted >= target
    bad_accept = bool(accepted < target * 0.6 or (recovered and accept_ratio < 0.75))
    if bad_accept:
        reason = "low_accept"
    elif good_accept and latency_too_high:
        reason = "latency_backoff"
    elif good_accept and latency_over_target:
        reason = "latency_over_target"
    elif good_accept:
        reason = "good_accept"
    else:
        reason = "hold"
    return {
        "accept_ratio": accept_ratio,
        "good_accept": good_accept,
        "bad_accept": bad_accept,
        "latency_over_target": latency_over_target,
        "latency_too_high": latency_too_high,
        "latency_high": latency_high,
        "reason": reason,
    }


def compute_cost_aware_draft_signals(
    *,
    drafted: int,
    accepted: int,
    recovered: bool,
    state: dict[str, Any],
    min_len: int,
    max_len: int,
    step: int,
    target_accepted_per_call: int,
    student_http_ms: float,
    latency_backoff_ms: float,
    prefetch_adopted: bool = False,
) -> dict[str, object]:
    drafted = int(drafted)
    accepted = int(accepted)
    target = max(1, int(target_accepted_per_call))
    accept_ratio = float(accepted) / float(drafted) if drafted > 0 else 0.0
    waste_ratio = float(max(0, drafted - accepted)) / float(drafted) if drafted > 0 else 0.0
    latency_backoff = max(0.0, float(latency_backoff_ms))
    latency_too_high = latency_backoff > 0.0 and float(student_http_ms) > latency_backoff

    window = state.setdefault("accepted_len_window", [])
    window.append(max(0, int(accepted)))
    del window[:-8]
    sorted_window = sorted(window)
    p75_index = int((len(sorted_window) - 1) * 0.75) if sorted_window else 0
    accepted_p75 = int(sorted_window[p75_index]) if sorted_window else 0
    cost_target = max(int(min_len), min(int(max_len), accepted_p75 + int(step)))

    full_accept = drafted > 0 and accepted == drafted
    high_accept = bool(full_accept and accepted >= target and not latency_too_high)
    recovery_backoff_target = max(int(min_len), min(int(max_len), max(accepted + int(step), int(drafted) - int(step))))
    low_accept = bool(recovered or accept_ratio < 0.85 or accepted < target * 0.75)
    if bool(prefetch_adopted) and not recovered and accept_ratio >= 0.85:
        low_accept = False
    if recovered:
        reason = "recovery_backoff"
    elif latency_too_high and full_accept and accepted >= target:
        reason = "latency_backoff"
    elif high_accept:
        reason = "good_accept"
    elif low_accept:
        reason = "waste_backoff"
    else:
        reason = "hold"

    return {
        "accept_ratio": accept_ratio,
        "waste_ratio": waste_ratio,
        "accepted_p75": accepted_p75,
        "cost_target": cost_target,
        "recovery_backoff_target": recovery_backoff_target,
        "latency_too_high": latency_too_high,
        "high_accept": high_accept,
        "low_accept": low_accept,
        "reason": reason,
    }


def update_adaptive_draft_len_with_state(
    current_draft_len: int,
    *,
    drafted: int,
    accepted: int,
    recovered: bool,
    state: dict[str, Any],
    min_len: int = 24,
    max_len: int = 48,
    step: int = 4,
    low_accept_threshold: float = 0.55,
    high_accept_threshold: float = 0.90,
    low_accept_streak_required: int = 1,
    high_accept_streak_required: int = 2,
    cooldown_chunks: int = 1,
    adaptive_policy: str = "accept_ratio",
    target_accepted_per_call: int = 28,
    student_http_ms: float = 0.0,
    latency_backoff_ms: float = 800.0,
    target_latency_ms: float = 0.0,
    prefetch_adopted: bool = False,
) -> int:
    min_len = int(min_len)
    max_len = int(max_len)
    step = int(step)
    current = max(min_len, min(max_len, int(current_draft_len)))
    if drafted <= 0:
        state["last_accept_ratio"] = 0.0
        state["last_adjustment"] = "none"
        state.setdefault("last_effective_adjustment", "none")
        return current

    accept_ratio = float(accepted) / float(drafted)
    state["last_accept_ratio"] = accept_ratio
    state["last_accepted_per_call"] = int(accepted)
    state["last_student_http_ms"] = float(student_http_ms)
    state["last_latency_backoff_ms"] = float(latency_backoff_ms)
    state["last_latency_too_high"] = False
    state["last_target_latency_ms"] = max(0.0, float(target_latency_ms))
    state["last_latency_over_target"] = False
    state.setdefault("latency_high_streak", 0)
    state["last_latency_scheduler_reason"] = ""

    policy = str(adaptive_policy or "accept_ratio")
    if policy == "latency_aware":
        signals = compute_latency_aware_draft_signals(
            drafted=drafted,
            accepted=accepted,
            recovered=recovered,
            target_accepted_per_call=target_accepted_per_call,
            student_http_ms=student_http_ms,
            target_latency_ms=target_latency_ms,
            latency_backoff_ms=latency_backoff_ms,
        )
        state["last_accept_ratio"] = float(signals["accept_ratio"])
        state["last_latency_too_high"] = bool(signals["latency_too_high"])
        state["last_latency_over_target"] = bool(signals["latency_over_target"])
        state["last_latency_scheduler_reason"] = str(signals["reason"])
        high_accept = bool(signals["good_accept"] and not signals["latency_high"])
        low_accept = bool(signals["bad_accept"])
        if signals["latency_high"]:
            state["latency_high_streak"] = int(state.get("latency_high_streak", 0) or 0) + 1
        else:
            state["latency_high_streak"] = 0
        if bool(signals["good_accept"] and signals["latency_high"]):
            state["high_accept_streak"] = 0
            if int(state["latency_high_streak"]) >= max(2, int(low_accept_streak_required)):
                low_accept = True
                state["last_latency_scheduler_reason"] = "latency_decrease"
            else:
                state["low_accept_streak"] = 0
                state["last_adjustment"] = "latency_block_increase"
                state.setdefault("last_effective_adjustment", "none")
                state["draft_len_cooldown"] = 0
                return current
    elif policy == "accepted_per_call":
        target = max(1, int(target_accepted_per_call))
        latency_backoff = float(latency_backoff_ms)
        latency_too_high = latency_backoff > 0 and float(student_http_ms) > latency_backoff
        state["last_latency_too_high"] = bool(latency_too_high)
        high_accept = bool(accepted == drafted and accepted >= target and not latency_too_high)
        low_accept = bool(accepted < target * 0.6)
        if latency_too_high and accepted == drafted and accepted >= target:
            state["high_accept_streak"] = 0
            state["low_accept_streak"] = 0
            state["last_adjustment"] = "latency_backoff"
            state.setdefault("last_effective_adjustment", "none")
            state["draft_len_cooldown"] = 0
            return current
    elif policy == "cost_aware":
        signals = compute_cost_aware_draft_signals(
            drafted=drafted,
            accepted=accepted,
            recovered=recovered,
            state=state,
            min_len=min_len,
            max_len=max_len,
            step=step,
            target_accepted_per_call=target_accepted_per_call,
            student_http_ms=student_http_ms,
            latency_backoff_ms=latency_backoff_ms,
            prefetch_adopted=prefetch_adopted,
        )
        state["last_accept_ratio"] = float(signals["accept_ratio"])
        state["last_waste_ratio"] = float(signals["waste_ratio"])
        state["last_cost_aware_p75"] = int(signals["accepted_p75"])
        state["last_cost_aware_target"] = int(signals["cost_target"])
        state["last_latency_too_high"] = bool(signals["latency_too_high"])
        state["last_latency_scheduler_reason"] = str(signals["reason"])
        high_accept = bool(signals["high_accept"])
        low_accept = bool(signals["low_accept"])
        if str(signals["reason"]) == "latency_backoff":
            state["high_accept_streak"] = 0
            state["low_accept_streak"] = 0
            state["last_adjustment"] = "latency_backoff"
            state.setdefault("last_effective_adjustment", "none")
            state["draft_len_cooldown"] = 0
            return current
    else:
        high_accept = accepted == drafted or accept_ratio >= float(high_accept_threshold)
        low_accept = accept_ratio <= float(low_accept_threshold) or (recovered and accept_ratio < 0.75)

    if low_accept:
        state["low_accept_streak"] = int(state.get("low_accept_streak", 0) or 0) + 1
        state["high_accept_streak"] = 0
    elif high_accept:
        state["high_accept_streak"] = int(state.get("high_accept_streak", 0) or 0) + 1
        state["low_accept_streak"] = 0
    else:
        state["low_accept_streak"] = 0
        state["high_accept_streak"] = 0

    cooldown = int(state.get("draft_len_cooldown", 0) or 0)
    if cooldown > 0:
        state["draft_len_cooldown"] = max(0, cooldown - 1)
        state["draft_len_cooldown_total"] = int(state.get("draft_len_cooldown_total", 0) or 0) + 1
        state["last_adjustment"] = "cooldown"
        state.setdefault("last_effective_adjustment", "none")
        return current

    next_len = current
    if policy == "cost_aware" and low_accept and int(state["low_accept_streak"]) >= int(low_accept_streak_required):
        reason = str(state.get("last_latency_scheduler_reason", "") or "")
        if reason == "recovery_backoff":
            next_len = min(current, int(signals["recovery_backoff_target"]))
        else:
            next_len = min(current - step, int(signals["cost_target"]))
        next_len = max(min_len, min(max_len, next_len))
        state["low_accept_streak"] = 0
        state["high_accept_streak"] = 0
        if next_len < current:
            state["last_adjustment"] = "decrease"
            state["last_effective_adjustment"] = "decrease"
            state["draft_len_decrease_total"] = int(state.get("draft_len_decrease_total", 0) or 0) + 1
        else:
            state["last_adjustment"] = "clamped"
            state["draft_len_clamped_total"] = int(state.get("draft_len_clamped_total", 0) or 0) + 1
            state.setdefault("last_effective_adjustment", "none")
    elif low_accept and int(state["low_accept_streak"]) >= int(low_accept_streak_required):
        next_len = max(min_len, current - step)
        state["low_accept_streak"] = 0
        state["high_accept_streak"] = 0
        if next_len < current:
            state["last_adjustment"] = "decrease"
            state["last_effective_adjustment"] = "decrease"
            state["draft_len_decrease_total"] = int(state.get("draft_len_decrease_total", 0) or 0) + 1
        else:
            state["last_adjustment"] = "clamped"
            state["draft_len_clamped_total"] = int(state.get("draft_len_clamped_total", 0) or 0) + 1
            state.setdefault("last_effective_adjustment", "none")
    elif policy == "cost_aware" and high_accept and int(state["high_accept_streak"]) >= int(high_accept_streak_required):
        next_len = min(max_len, max(current + step, int(signals["cost_target"])))
        state["low_accept_streak"] = 0
        state["high_accept_streak"] = 0
        if next_len > current:
            state["last_adjustment"] = "increase"
            state["last_effective_adjustment"] = "increase"
            state["draft_len_increase_total"] = int(state.get("draft_len_increase_total", 0) or 0) + 1
        else:
            state["last_adjustment"] = "clamped"
            state["draft_len_clamped_total"] = int(state.get("draft_len_clamped_total", 0) or 0) + 1
            state.setdefault("last_effective_adjustment", "none")
    elif high_accept and int(state["high_accept_streak"]) >= int(high_accept_streak_required):
        next_len = min(max_len, current + step)
        state["low_accept_streak"] = 0
        state["high_accept_streak"] = 0
        if next_len > current:
            state["last_adjustment"] = "increase"
            state["last_effective_adjustment"] = "increase"
            state["draft_len_increase_total"] = int(state.get("draft_len_increase_total", 0) or 0) + 1
        else:
            state["last_adjustment"] = "clamped"
            state["draft_len_clamped_total"] = int(state.get("draft_len_clamped_total", 0) or 0) + 1
            state.setdefault("last_effective_adjustment", "none")
    else:
        state["last_adjustment"] = "none"
        state.setdefault("last_effective_adjustment", "none")

    if next_len != current:
        state["draft_len_cooldown"] = max(0, int(cooldown_chunks))
    else:
        state["draft_len_cooldown"] = 0
    return next_len


def resolve_zmq_adaptive_draft_policy(args: Namespace, draft_len: int) -> tuple[int, int, int, int]:
    min_len = int(getattr(args, "tgsopd_zmq_draft_adaptive_min_len", 24))
    max_len = int(getattr(args, "tgsopd_zmq_draft_adaptive_max_len", 48))
    if min_len > max_len:
        min_len, max_len = max_len, min_len
    step = max(1, int(getattr(args, "tgsopd_zmq_draft_adaptive_step", 4)))
    initial_len = max(min_len, min(max_len, int(draft_len)))
    return initial_len, min_len, max_len, step


def resolve_zmq_adaptive_draft_strategy(args: Namespace) -> tuple[str, int, float]:
    policy = str(getattr(args, "tgsopd_zmq_draft_adaptive_policy", "accept_ratio") or "accept_ratio")
    if policy not in {"accept_ratio", "accepted_per_call", "latency_aware", "cost_aware"}:
        policy = "accept_ratio"
    target_accepted_per_call = max(1, int(getattr(args, "tgsopd_zmq_draft_target_accepted_per_call", 28)))
    latency_backoff_ms = max(0.0, float(getattr(args, "tgsopd_zmq_draft_latency_backoff_ms", 800.0)))
    return policy, target_accepted_per_call, latency_backoff_ms


def resolve_zmq_latency_aware_draft_config(args: Namespace) -> float:
    return max(0.0, float(getattr(args, "tgsopd_zmq_draft_target_latency_ms", 0.0) or 0.0))


async def cancel_prefetch_task(prefetch_task: asyncio.Task | None) -> None:
    if prefetch_task is None or prefetch_task.done():
        return
    prefetch_task.cancel()
    try:
        await prefetch_task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.warning("[TGSOPD][zmq-draft] one-step prefetch failed while cancelling: %s", exc)


async def reset_student_session_after_reject(
    *,
    args: Namespace,
    post_fn: Any,
    stats: dict[str, Any],
    req_id: str,
    student_url: str,
    stateful_session: TgsopdStatefulSessionClient | None,
) -> None:
    if not bool(stats.get("native_chunk_reset_on_reject", False)):
        return

    if stateful_session is not None:
        try:
            stats["student_stateful_session_reset_attempts"] += 1
            reset_ok = await reset_tgsopd_stateful_session(stateful_session, post_fn)
            if not reset_ok:
                stats["student_stateful_session_reset_errors"] += 1
                stats["student_stateful_session_fallback_reason"] = "reset_failed"
                _add_native_chunk_fallback_reason(stats, "reset_failed")
                if is_native_chunk_fail_fast_session_fallback(stats):
                    raise RuntimeError("TGSOPD stateful session reset failed")
        except Exception as exc:
            stats["student_stateful_session_reset_errors"] += 1
            stats["student_stateful_session_fallback_reason"] = type(exc).__name__
            _add_native_chunk_fallback_reason(stats, type(exc).__name__)
            logger.warning("[TGSOPD][zmq-draft] stateful session reset failed for req=%s: %s", req_id, exc)
            if is_native_chunk_fail_fast_session_fallback(stats):
                raise

    if stats.get("student_native_session_last_rid") is not None:
        from relax.algorithms.tgsopd.sglang_native_session import close_native_session, is_native_session_enabled

        if is_native_session_enabled(args):
            try:
                stats["student_stateful_session_reset_attempts"] += 1
                await close_native_session(
                    student_url.rsplit("/generate", 1)[0] if "/generate" in student_url else student_url,
                    post_fn,
                    session_id=req_id,
                )
            except Exception as exc:
                stats["student_stateful_session_reset_errors"] += 1
                stats["student_stateful_session_fallback_reason"] = type(exc).__name__
                _add_native_chunk_fallback_reason(stats, type(exc).__name__)
                logger.warning("[TGSOPD][zmq-draft] native session close-on-reject failed for req=%s: %s", req_id, exc)
                if is_native_chunk_fail_fast_session_fallback(stats):
                    raise
            finally:
                stats.pop("student_native_session_last_rid", None)
                stats.pop("student_native_session_opened", None)


async def build_and_submit_student_draft(
    *,
    args: Namespace,
    post_fn: Any,
    ch: Any,
    stats: dict[str, Any],
    student_url: str,
    router_student_url: str,
    student_route: StudentDraftGenerateRoute,
    student_headers: dict[str, str] | None,
    req_id: str,
    start_step: int,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    stateful_session: TgsopdStatefulSessionClient | None = None,
    submit_to_teacher: bool = True,
    rid_attempt: int = 0,
) -> dict[str, Any]:
    # Phase 1B: native session path (KV-resident, SGLang session_params)
    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    _native_session = is_native_session_enabled(args)
    if _native_session:
        from relax.algorithms.tgsopd.sglang_native_session import close_native_session, open_native_session
        from relax.algorithms.tgsopd.sglang_native_session import normalize_generate_response as normalize_native_session_generate_response

        _last_rid = stats.get("student_native_session_last_rid")
        is_first_chunk = _last_rid is None
        native_recorded = False
        opened_this_chunk = False
        try:
            if is_first_chunk:
                await open_native_session(
                    student_url.rsplit("/generate", 1)[0] if "/generate" in student_url else student_url,
                    post_fn,
                    session_id=req_id,
                )
                stats["student_native_session_opened"] = True
                opened_this_chunk = True
            # Use consistent chunk RID for tracking across chunks.
            # First chunk is a new root; append chunks link to the previous chunk's RID.
            chunk_rid = f"{req_id}:chunk-{int(time.perf_counter() * 1e6)}"
            draft_rid = chunk_rid
            draft_payload = build_student_draft_payload(
                prefix_ids=prefix_ids,
                current_draft_len=current_draft_len,
                sampling_params=sampling_params,
                return_logprob=True,
                rid=chunk_rid,
                use_native_session=True,
                session_id=req_id,
                last_session_rid=_last_rid,
            )
            record_student_request_metadata(stats, student_headers, draft_rid)
            record_student_route(stats, student_route)
            native_recorded = True
            student_start = time.perf_counter()
            student_submit_start_ms = student_start * 1000.0
            student_response = await post_student_draft_generate(
                args,
                post_fn,
                stats,
                student_url,
                draft_payload,
                student_headers,
                req_id,
                start_step,
                int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                route_mode=student_route.mode,
            )
            # Track the actual response RID for next append; SGLang adds a _0 suffix
            # when the append sentinel uses batched empty input_ids.
            student_response = normalize_native_session_generate_response(student_response)
            stats["student_native_session_last_rid"] = (student_response.get("meta_info") or {}).get("id") or chunk_rid
            stats["student_stateful_session_generate_chunks"] += 1
            student_submit_end_ms = time.perf_counter() * 1000.0
        except Exception as exc:
            stats["student_stateful_session_generate_errors"] += 1
            stats["student_stateful_session_fallback_chunks"] += 1
            stats["student_stateful_session_fallback_reason"] = type(exc).__name__
            _add_native_chunk_fallback_reason(stats, type(exc).__name__)
            logger.warning("[TGSOPD][zmq-draft] native session generate failed for req=%s: %s", req_id, exc)
            stats.pop("student_native_session_last_rid", None)
            if opened_this_chunk:
                try:
                    await close_native_session(
                        student_url.rsplit("/generate", 1)[0] if "/generate" in student_url else student_url,
                        post_fn,
                        session_id=req_id,
                    )
                except Exception:
                    pass
                finally:
                    stats.pop("student_native_session_opened", None)
            if is_native_chunk_fail_fast_session_fallback(stats):
                raise
            draft_rid = build_student_draft_rid(req_id, start_step, attempt=rid_attempt)
            draft_payload = build_student_draft_payload(
                prefix_ids=prefix_ids,
                current_draft_len=current_draft_len,
                sampling_params=sampling_params,
                return_logprob=True,
                rid=draft_rid,
            )
            if not native_recorded:
                record_student_request_metadata(stats, student_headers, draft_rid)
                record_student_route(stats, student_route)
            student_start = time.perf_counter()
            student_submit_start_ms = student_start * 1000.0
            student_response = await post_student_draft_generate(
                args,
                post_fn,
                stats,
                student_url,
                draft_payload,
                student_headers,
                req_id,
                start_step,
                int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                route_mode=student_route.mode,
            )
            student_submit_end_ms = time.perf_counter() * 1000.0
    else:
        draft_rid = build_student_draft_rid(req_id, start_step, attempt=rid_attempt)
        draft_payload = build_student_draft_payload(
            prefix_ids=prefix_ids,
            current_draft_len=current_draft_len,
            sampling_params=sampling_params,
            return_logprob=True,
            rid=draft_rid,
        )
        record_student_request_metadata(stats, student_headers, draft_rid)
        record_student_route(stats, student_route)
        student_start = time.perf_counter()
        student_submit_start_ms = student_start * 1000.0
        if stateful_session is not None:
            try:
                session_start = time.perf_counter()
                student_response = await generate_tgsopd_stateful_session(
                    stateful_session,
                    post_fn,
                    prefix_ids=prefix_ids,
                    current_draft_len=current_draft_len,
                    sampling_params=sampling_params,
                    headers=student_headers,
                )
                session_ms = (time.perf_counter() - session_start) * 1000.0
                stats["student_stateful_session_generate_chunks"] += 1
                stats["student_stateful_session_generate_ms_sum"] += session_ms
                stats["student_stateful_session_generate_ms_max"] = max(
                    float(stats.get("student_stateful_session_generate_ms_max", 0.0) or 0.0), session_ms
                )
            except Exception as exc:
                stats["student_stateful_session_generate_errors"] += 1
                stats["student_stateful_session_fallback_chunks"] += 1
                stats["student_stateful_session_fallback_reason"] = type(exc).__name__
                _add_native_chunk_fallback_reason(stats, type(exc).__name__)
                logger.warning("[TGSOPD][zmq-draft] stateful session generate failed for req=%s: %s", req_id, exc)
                if is_native_chunk_fail_fast_session_fallback(stats):
                    raise
                student_response = await post_student_draft_generate(
                    args,
                    post_fn,
                    stats,
                    student_url,
                    draft_payload,
                    student_headers,
                    req_id,
                    start_step,
                    int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                    fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                    route_mode=student_route.mode,
                )
            student_submit_end_ms = time.perf_counter() * 1000.0
        else:
            student_response = await post_student_draft_generate(
                args,
                post_fn,
                stats,
                student_url,
                draft_payload,
                student_headers,
                req_id,
                start_step,
                int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                route_mode=student_route.mode,
            )
            student_submit_end_ms = time.perf_counter() * 1000.0
    student_http_ms = student_submit_end_ms - student_submit_start_ms
    parse_start = time.perf_counter()
    candidate_token_ids = [int(x) for x in student_response.get("output_ids", [])[:current_draft_len]]
    student_parse_ms = (time.perf_counter() - parse_start) * 1000.0
    logprob_parse_start = time.perf_counter()
    candidate_logprobs = extract_candidate_logprobs(
        student_response.get("meta_info", {}) or {},
        candidate_count=len(candidate_token_ids),
    )
    student_logprob_parse_ms = (time.perf_counter() - logprob_parse_start) * 1000.0
    record_student_runtime_attribution(
        stats,
        route=student_route,
        payload=draft_payload,
        response=student_response,
        response_parse_ms=student_parse_ms + student_logprob_parse_ms,
        input_ids_len=len(prefix_ids),
        draft_len=current_draft_len,
        returned_tokens=len(candidate_token_ids),
        return_logprob=bool(draft_payload.get("return_logprob", False)),
    )
    handle = None
    draft_topk = None
    draft_error = None
    if candidate_token_ids and submit_to_teacher:
        if hasattr(ch, "submit_draft"):
            handle = ch.submit_draft(
                req_id,
                start_step=start_step,
                draft_token_ids=candidate_token_ids,
                prefix_ids=prefix_ids,
            )
        else:
            try:
                draft_topk = ch.exchange_draft(
                    req_id,
                    start_step=start_step,
                    draft_token_ids=candidate_token_ids,
                    prefix_ids=prefix_ids,
                )
            except (TimeoutError, TGSOPDDraftAbortedError) as exc:
                draft_error = exc
    return {
        "start_step": int(start_step),
        "prefix_ids": list(prefix_ids),
        "current_draft_len": int(current_draft_len),
        "candidate_token_ids": candidate_token_ids,
        "candidate_logprobs": candidate_logprobs,
        "meta_info": student_response.get("meta_info", {}) or {},
        "student_http_ms": student_http_ms,
        "student_parse_ms": student_parse_ms,
        "student_logprob_parse_ms": student_logprob_parse_ms,
        "student_draft_ms": student_http_ms + student_parse_ms + student_logprob_parse_ms,
        "_tgsopd_student_submit_start_ms": student_submit_start_ms,
        "_tgsopd_student_submit_end_ms": student_submit_end_ms,
        "handle": handle,
        "draft_topk": draft_topk,
        "draft_error": draft_error,
    }


def is_zmq_draft_one_step_prefetch_enabled(args: Namespace) -> bool:
    value = getattr(args, "tgsopd_zmq_draft_one_step_prefetch", None)
    if value is None:
        return _env_flag("TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH", default=False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_zmq_draft_prefetch_full_accept_streak(args: Namespace) -> int:
    value = getattr(args, "tgsopd_zmq_draft_prefetch_full_accept_streak", None)
    if value is None:
        value = os.environ.get("TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK", "2")
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 2


def should_submit_gated_one_step_prefetch(
    *,
    enabled: bool,
    stats: dict[str, Any],
    candidate_token_ids: list[int],
    eos_token_id: int | None,
    optimistic_start_step: int,
    max_new_tokens: int,
) -> bool:
    if not enabled:
        return False
    if not candidate_token_ids:
        return False
    if eos_token_id is not None and eos_token_id in candidate_token_ids:
        return False
    if optimistic_start_step >= max_new_tokens:
        return False
    required = int(stats.get("pipeline_prefetch_full_accept_streak_required", 0) or 0)
    streak = int(stats.get("pipeline_prefetch_full_accept_streak", 0) or 0)
    if streak < required:
        stats["pipeline_prefetch_gate_blocked_chunks"] += 1
        return False
    return True


def update_gated_prefetch_full_accept_streak(
    stats: dict[str, Any],
    *,
    drafted: int,
    accepted: int,
    recovered: bool,
    eos_after_accept: bool,
    has_remaining_after_accept: bool,
) -> None:
    full_accept = int(drafted) > 0 and int(accepted) == int(drafted)
    if full_accept and not bool(recovered) and not bool(eos_after_accept) and bool(has_remaining_after_accept):
        stats["pipeline_prefetch_full_accept_streak"] = int(
            stats.get("pipeline_prefetch_full_accept_streak", 0) or 0
        ) + 1
        return
    if recovered:
        stats["pipeline_prefetch_recovery_reset_chunks"] += 1
    stats["pipeline_prefetch_full_accept_streak"] = 0


async def generate_zmq_draft_verify_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    if evaluation:
        raise ValueError("ZMQ draft/verify TGSOPD custom generation does not support evaluation")

    from sglang.srt.utils.hf_transformers_utils import get_tokenizer

    from relax.algorithms.tgsopd.channel import StudentChannel
    from relax.utils.http_utils import get, post, post_with_timing

    student_model_path = getattr(args, "load", None) or getattr(args, "model_path", None)
    if not student_model_path:
        raise ValueError("ZMQ draft/verify requires args.load or args.model_path to resolve the tokenizer")
    tokenizer = get_tokenizer(str(student_model_path))

    prompt_ids = list(sample.rollout_tokens or sample.tokens or [])
    if not prompt_ids:
        prompt_ids = tokenizer.encode(str(sample.prompt), add_special_tokens=False)

    prefix_ids = list(prompt_ids)
    generated_ids: list[int] = []
    student_logprobs: list[float] = []
    teacher_topk_token_ids: list[list[int]] = []

    coord_endpoint = str(getattr(args, "tgsopd_coord_endpoint", ""))
    if not coord_endpoint:
        raise ValueError("ZMQ draft/verify requires --tgsopd-coord-endpoint")

    draft_len = int(getattr(args, "tgsopd_zmq_draft_len", 32))
    adaptive_draft_len, adaptive_min_len, adaptive_max_len, adaptive_step = resolve_zmq_adaptive_draft_policy(
        args, draft_len
    )
    adaptive_policy, target_accepted_per_call, latency_backoff_ms = resolve_zmq_adaptive_draft_strategy(args)
    target_latency_ms = resolve_zmq_latency_aware_draft_config(args)
    max_new_tokens = int(sampling_params.get("max_new_tokens", 1))
    eos_token_id = getattr(args, "eos_token_id", None)
    eos_token_id = int(eos_token_id) if eos_token_id is not None else None
    req_id = build_zmq_draft_verify_req_id(sample)
    router_student_url = resolve_student_draft_generate_url(args)
    student_headers = build_student_draft_headers(args, sample, req_id)
    stats = init_zmq_draft_stats(draft_len, draft_len_min=adaptive_min_len, draft_len_max=adaptive_max_len)
    risk_attribution_enabled = bool(getattr(args, "tgsopd_zmq_draft_risk_attribution", False))
    risk_scheduler_mode = str(getattr(args, "tgsopd_zmq_draft_risk_scheduler", "off") or "off")
    stats.update(
        init_risk_scheduler_stats(
            attribution_enabled=risk_attribution_enabled,
            scheduler_mode=risk_scheduler_mode,
        )
    )
    stats["draft_len_adaptive_policy"] = adaptive_policy
    stats["draft_len_target_accepted_per_call"] = target_accepted_per_call
    stats["draft_len_latency_backoff_ms"] = latency_backoff_ms
    stats["draft_len_target_latency_ms"] = target_latency_ms
    resolve_native_chunk_paired_config(args, stats)
    one_step_prefetch_enabled = is_zmq_draft_one_step_prefetch_enabled(args)
    prefetch_full_accept_streak_required = resolve_zmq_draft_prefetch_full_accept_streak(args)
    stats["pipeline_one_step_prefetch_enabled"] = one_step_prefetch_enabled
    stats["pipeline_prefetch_full_accept_streak_required"] = prefetch_full_accept_streak_required
    stats["pipeline_prefetch_mode"] = "gated_full_accept" if one_step_prefetch_enabled else "off"
    student_route = await resolve_student_draft_generate_route(args, req_id, get, stats=stats)
    student_url = student_route.url
    stateful_session = await resolve_student_draft_stateful_session(args, student_route, req_id, post, stats)
    adaptive_state: dict[str, Any] = {}
    risk_scheduler_decision = {
        "risk_mode": "off",
        "prefetch_allowed": bool(one_step_prefetch_enabled),
        "verify_priority": "normal",
        "verify_batch_deadline_ms": 0.0,
    }

    ch = StudentChannel(
        coord_endpoint,
        worker_id=f"zmq_draft_stu_{uuid.uuid4().hex[:8]}",
        timeout_ms=int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
    )
    ch.connect()
    start = time.perf_counter()
    trace_started_at_ms = start * 1000.0
    sample_index = int((getattr(sample, "metadata", {}) or {}).get("rollout_sample_index", -1))
    critical_path_trace = new_sample_trace(
        req_id=req_id,
        sample_index=sample_index,
        started_at_ms=trace_started_at_ms,
    )
    prefetch_task = None
    prefetch_start_step = None
    prefetch_draft_len = None
    prefetched = None
    discarded_prefetch_attempts: dict[int, int] = {}
    try:
        while len(generated_ids) < max_new_tokens:
            start_step = len(generated_ids)
            chunk_id = int(stats.get("chunks", 0) or 0)
            chunk_start_ms = time.perf_counter() * 1000.0
            active_samples_at_chunk_start = read_tgsopd_active_samples(sample)
            if prefetch_task is not None:
                expected_prefetch_start_step = prefetch_start_step
                if prefetch_task.done():
                    prefetch_wait_start = time.perf_counter()
                    try:
                        prefetched = prefetch_task.result()
                    except Exception as exc:
                        stats["pipeline_prefetch_errors"] += 1
                        stats["pipeline_prefetch_discarded_chunks"] += 1
                        stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                        if is_native_chunk_fail_fast_session_fallback(stats):
                            raise
                        logger.warning(
                            "[TGSOPD][zmq-draft] one-step prefetch failed for req=%s: %s",
                            req_id,
                            exc,
                        )
                        prefetched = None
                    finally:
                        prefetch_task = None
                        prefetch_start_step = None
                        prefetch_draft_len = None
                        prefetch_wait_ms = (time.perf_counter() - prefetch_wait_start) * 1000.0
                        stats["pipeline_prefetch_wait_ms_sum"] += prefetch_wait_ms
                        stats["pipeline_prefetch_wait_ms_max"] = max(
                            float(stats.get("pipeline_prefetch_wait_ms_max", 0.0) or 0.0), prefetch_wait_ms
                        )
                elif expected_prefetch_start_step == start_step:
                    prefetch_wait_start = time.perf_counter()
                    try:
                        prefetched = await prefetch_task
                    except Exception as exc:
                        stats["pipeline_prefetch_errors"] += 1
                        stats["pipeline_prefetch_discarded_chunks"] += 1
                        stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                        if is_native_chunk_fail_fast_session_fallback(stats):
                            raise
                        logger.warning(
                            "[TGSOPD][zmq-draft] one-step prefetch failed for req=%s: %s",
                            req_id,
                            exc,
                        )
                        prefetched = None
                    finally:
                        prefetch_task = None
                        prefetch_start_step = None
                        prefetch_draft_len = None
                        prefetch_wait_ms = (time.perf_counter() - prefetch_wait_start) * 1000.0
                        stats["pipeline_prefetch_wait_ms_sum"] += prefetch_wait_ms
                        stats["pipeline_prefetch_wait_ms_max"] = max(
                            float(stats.get("pipeline_prefetch_wait_ms_max", 0.0) or 0.0), prefetch_wait_ms
                        )
                else:
                    if expected_prefetch_start_step is not None:
                        discarded_prefetch_attempts[int(expected_prefetch_start_step)] = (
                            discarded_prefetch_attempts.get(int(expected_prefetch_start_step), 0) + 1
                        )
                    stats["pipeline_prefetch_discarded_chunks"] += 1
                    stats["pipeline_prefetch_cancelled_chunks"] += 1
                    stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                    stats["tail_prefetch_cancelled_chunks"] += int(is_tail_aware_active_tail(stats))
                    await cancel_prefetch_task(prefetch_task)
                    prefetch_task = None
                    prefetch_start_step = None
                    prefetch_draft_len = None
                    prefetched = None
            remaining = max_new_tokens - len(generated_ids)
            current_draft_len = min(adaptive_draft_len, remaining)
            prefetch_adopted_for_chunk = False
            chunk_prefix = list(prefix_ids)
            if (
                prefetched is not None
                and prefetched.get("start_step") == start_step
                and prefetched.get("prefix_ids") == chunk_prefix
            ):
                draft_request = prefetched
                student_submit_start_ms = float(
                    draft_request.get("_tgsopd_student_submit_start_ms", chunk_start_ms) or chunk_start_ms
                )
                student_submit_end_ms = float(
                    draft_request.get(
                        "_tgsopd_student_submit_end_ms",
                        student_submit_start_ms + float(draft_request.get("student_draft_ms", 0.0) or 0.0),
                    )
                    or student_submit_start_ms
                )
                prefetched = None
                if draft_request.get("handle") is None and draft_request["candidate_token_ids"]:
                    draft_request["handle"] = ch.submit_draft(
                        req_id,
                        start_step=start_step,
                        draft_token_ids=draft_request["candidate_token_ids"],
                        prefix_ids=chunk_prefix,
                    )
                stats["pipeline_prefetch_adopted_chunks"] += 1
                stats["tail_prefetch_adopted_chunks"] += int(is_tail_aware_active_tail(stats))
                prefetch_adopted_for_chunk = True
            else:
                if prefetched is not None:
                    prefetched_start_step = int(prefetched.get("start_step", start_step))
                    discarded_prefetch_attempts[prefetched_start_step] = (
                        discarded_prefetch_attempts.get(prefetched_start_step, 0) + 1
                    )
                    stats["pipeline_prefetch_discarded_chunks"] += 1
                    stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                    prefetched = None
                if prefetch_task is not None:
                    if prefetch_start_step is not None:
                        discarded_prefetch_attempts[int(prefetch_start_step)] = (
                            discarded_prefetch_attempts.get(int(prefetch_start_step), 0) + 1
                        )
                    stats["pipeline_prefetch_discarded_chunks"] += 1
                    stats["pipeline_prefetch_cancelled_chunks"] += 1
                    stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                    stats["tail_prefetch_cancelled_chunks"] += int(is_tail_aware_active_tail(stats))
                    await cancel_prefetch_task(prefetch_task)
                    prefetch_task = None
                    prefetch_start_step = None
                    prefetch_draft_len = None
                    prefetched = None
                student_submit_start_ms = time.perf_counter() * 1000.0
                draft_request = await build_and_submit_student_draft(
                    args=args,
                    post_fn=post_with_timing,
                    ch=ch,
                    stats=stats,
                    student_url=student_url,
                    router_student_url=router_student_url,
                    student_route=student_route,
                    student_headers=student_headers,
                    req_id=req_id,
                    start_step=start_step,
                    prefix_ids=chunk_prefix,
                    current_draft_len=current_draft_len,
                    sampling_params=sampling_params,
                    stateful_session=stateful_session,
                    rid_attempt=discarded_prefetch_attempts.get(start_step, 0),
                )
                student_submit_end_ms = time.perf_counter() * 1000.0
            if current_draft_len > 0:
                current_draft_len = int(draft_request.get("current_draft_len", current_draft_len) or current_draft_len)
            candidate_token_ids = draft_request["candidate_token_ids"]
            candidate_logprobs = draft_request["candidate_logprobs"]
            student_meta_info = draft_request.get("meta_info", {}) if isinstance(draft_request, dict) else {}
            risk_confidence_summary = summarize_student_confidence(
                extract_student_token_logprobs(student_meta_info, candidate_token_ids),
                low_conf_threshold=float(getattr(args, "tgsopd_zmq_draft_risk_low_conf_threshold", -5.0)),
                tail_tokens=int(getattr(args, "tgsopd_zmq_draft_risk_tail_tokens", 8)),
            )
            if risk_attribution_enabled or risk_scheduler_mode != "off":
                update_risk_attribution_stats(stats, risk_confidence_summary)
            student_http_ms = draft_request["student_http_ms"]
            student_parse_ms = draft_request["student_parse_ms"]
            student_logprob_parse_ms = draft_request["student_logprob_parse_ms"]
            student_draft_ms = draft_request["student_draft_ms"]
            if not candidate_token_ids:
                break

            has_eos_in_candidate = eos_token_id is not None and eos_token_id in candidate_token_ids
            optimistic_start_step = len(generated_ids) + len(candidate_token_ids)
            if (
                one_step_prefetch_enabled
                and not bool(risk_scheduler_decision.get("prefetch_allowed", one_step_prefetch_enabled))
            ):
                stats["risk_prefetch_blocked"] = int(stats.get("risk_prefetch_blocked", 0) or 0) + 1
            if (
                prefetch_task is None
                and should_submit_gated_one_step_prefetch(
                    enabled=bool(risk_scheduler_decision.get("prefetch_allowed", one_step_prefetch_enabled)),
                    stats=stats,
                    candidate_token_ids=candidate_token_ids,
                    eos_token_id=eos_token_id,
                    optimistic_start_step=optimistic_start_step,
                    max_new_tokens=max_new_tokens,
                )
            ):
                next_remaining = max_new_tokens - optimistic_start_step
                next_draft_len = min(adaptive_draft_len, next_remaining)
                if next_draft_len > 0:
                    stats["pipeline_prefetch_submitted_chunks"] += 1
                    stats["tail_prefetch_submitted_chunks"] += int(is_tail_aware_active_tail(stats))
                    prefetch_start_step = optimistic_start_step
                    prefetch_draft_len = next_draft_len
                    prefetch_task = asyncio.create_task(
                        build_and_submit_student_draft(
                            args=args,
                            post_fn=post_with_timing,
                            ch=ch,
                            stats=stats,
                            student_url=student_url,
                            router_student_url=router_student_url,
                            student_route=student_route,
                            student_headers=student_headers,
                            req_id=req_id,
                            start_step=optimistic_start_step,
                            prefix_ids=list(prefix_ids) + list(candidate_token_ids),
                            current_draft_len=next_draft_len,
                            sampling_params=sampling_params,
                            stateful_session=stateful_session,
                            submit_to_teacher=False,
                            rid_attempt=discarded_prefetch_attempts.get(optimistic_start_step, 0),
                        )
                    )

            teacher_start = time.perf_counter()
            teacher_wait_start_ms = teacher_start * 1000.0
            try:
                if draft_request.get("draft_error") is not None:
                    raise draft_request["draft_error"]
                if draft_request.get("draft_topk") is not None:
                    draft_topk = draft_request["draft_topk"]
                else:
                    draft_topk = await asyncio.to_thread(ch.wait_draft, draft_request["handle"])
            except (TimeoutError, TGSOPDDraftAbortedError) as exc:
                record_zmq_draft_latency(
                    stats,
                    student_draft_ms=student_draft_ms,
                    student_http_ms=student_http_ms,
                    student_parse_ms=student_parse_ms,
                    student_logprob_parse_ms=student_logprob_parse_ms,
                )
                stats["outer_student_http_calls"] += 1
                stats["drafted_tokens"] += len(candidate_token_ids)
                stats["rejected_tokens"] += len(candidate_token_ids)
                stats["draft_len_sum"] += len(candidate_token_ids)
                _refresh_zmq_draft_acceptance_stats(stats)
                stats["aborted"] = True
                stats["abort_phase"] = (
                    "teacher_draft_abort" if isinstance(exc, TGSOPDDraftAbortedError) else "teacher_draft_exchange"
                )
                stats["error_type"] = type(exc).__name__
                stats["error_message"] = str(exc)[:500]
                if isinstance(exc, TGSOPDDraftAbortedError):
                    sample.status = Sample.Status.ABORTED
                    sample.remove_sample = True
                else:
                    sample.status = Sample.Status.TRUNCATED
                break
            teacher_replay_ms = (time.perf_counter() - teacher_start) * 1000.0
            teacher_wait_end_ms = time.perf_counter() * 1000.0
            topk_rows = draft_topk.top_k_ids_rows
            while len(topk_rows) < len(candidate_token_ids):
                topk_rows.append([])
            topk_rows = topk_rows[: len(candidate_token_ids)]

            accept_len = compute_accept_prefix_len(candidate_token_ids, topk_rows)
            accepted = candidate_token_ids[:accept_len]
            effective_accept_len = accept_len
            if eos_token_id is not None and eos_token_id in accepted:
                effective_accept_len = accepted.index(eos_token_id) + 1
            recovered = accept_len < len(candidate_token_ids) and len(generated_ids) + accept_len < max_new_tokens
            eos_after_accept = eos_token_id is not None and eos_token_id in accepted
            has_remaining_after_accept = len(generated_ids) + effective_accept_len < max_new_tokens
            maybe_log_teacher_topk_rank_diagnostic(
                stats,
                req_id=req_id,
                start_step=start_step,
                prefix_len=len(draft_request["prefix_ids"]),
                draft_token_ids=candidate_token_ids,
                topk_rows=topk_rows,
                accept_len=accept_len,
                effective_accept_len=effective_accept_len,
            )
            record_zmq_draft_chunk(
                stats,
                drafted=len(candidate_token_ids),
                accepted=accept_len,
                recovered=recovered,
                effective_accepted=effective_accept_len,
                eos_after_accept=eos_after_accept,
                has_remaining_after_accept=has_remaining_after_accept,
            )
            update_gated_prefetch_full_accept_streak(
                stats,
                drafted=len(candidate_token_ids),
                accepted=accept_len,
                recovered=recovered,
                eos_after_accept=eos_after_accept,
                has_remaining_after_accept=has_remaining_after_accept,
            )
            record_zmq_draft_latency(
                stats,
                student_draft_ms=student_draft_ms,
                student_http_ms=student_http_ms,
                student_parse_ms=student_parse_ms,
                student_logprob_parse_ms=student_logprob_parse_ms,
                teacher_replay_ms=teacher_replay_ms,
                cache_metrics=draft_topk.metrics,
                teacher_metrics=draft_topk.metrics,
            )
            generated_ids.extend(accepted)
            student_logprobs.extend(candidate_logprobs[:accept_len])
            teacher_topk_token_ids.extend(topk_rows[:accept_len])
            prefix_ids.extend(accepted)

            recovery_start_ms = None
            recovery_end_ms = None
            chunk_trace_recorded = False

            def _record_current_chunk_trace() -> None:
                nonlocal chunk_trace_recorded
                if chunk_trace_recorded:
                    return
                record_chunk_trace(
                    critical_path_trace,
                    chunk_id=chunk_id,
                    start_step=start_step,
                    worker_url=student_route.worker_url or student_route.url,
                    route_mode=student_route.mode,
                    draft_len=current_draft_len,
                    drafted_tokens=len(candidate_token_ids),
                    accepted_tokens=effective_accept_len,
                    recovered=recovered,
                    chunk_start_ms=chunk_start_ms,
                    student_http_start_ms=student_submit_start_ms,
                    student_http_end_ms=student_submit_end_ms,
                    teacher_wait_start_ms=teacher_wait_start_ms,
                    teacher_wait_end_ms=teacher_wait_end_ms,
                    recovery_start_ms=recovery_start_ms,
                    recovery_end_ms=recovery_end_ms,
                    chunk_end_ms=time.perf_counter() * 1000.0,
                    active_samples_at_start=active_samples_at_chunk_start,
                    active_samples_at_end=read_tgsopd_active_samples(sample),
                )
                chunk_trace_recorded = True

            if eos_token_id is not None and eos_token_id in accepted:
                eos_pos = accepted.index(eos_token_id) + 1
                generated_ids = generated_ids[: len(generated_ids) - len(accepted) + eos_pos]
                student_logprobs = student_logprobs[: len(student_logprobs) - len(accepted) + eos_pos]
                teacher_topk_token_ids = teacher_topk_token_ids[
                    : len(teacher_topk_token_ids) - len(accepted) + eos_pos
                ]
                _record_current_chunk_trace()
                break

            if accept_len < len(candidate_token_ids) and len(generated_ids) < max_new_tokens:
                await reset_student_session_after_reject(
                    args=args,
                    post_fn=post,
                    stats=stats,
                    req_id=req_id,
                    student_url=student_url,
                    stateful_session=stateful_session,
                )
                if prefetch_task is not None and not prefetch_task.done():
                    if prefetch_start_step is not None:
                        discarded_prefetch_attempts[int(prefetch_start_step)] = (
                            discarded_prefetch_attempts.get(int(prefetch_start_step), 0) + 1
                        )
                    stats["pipeline_prefetch_cancelled_chunks"] += 1
                    await cancel_prefetch_task(prefetch_task)
                    prefetch_task = None
                    prefetch_start_step = None
                    prefetch_draft_len = None
                recovery_topk = topk_rows[accept_len] if accept_len < len(topk_rows) else []
                recovery_start = time.perf_counter()
                recovery_start_ms = recovery_start * 1000.0
                recovery_source = "student_constrained_sample"
                rec_logprob = 0.0
                if recovery_topk:
                    recovery_payload = build_student_recovery_payload(
                        prefix_ids=prefix_ids,
                        sampling_params=sampling_params,
                        req_id=req_id,
                        recovery_topk=recovery_topk,
                        eos_token_id=eos_token_id,
                    )
                    record_student_request_metadata(stats, student_headers, str(recovery_payload.get("rid") or ""))
                    record_student_route(stats, student_route)
                    recovery_response = await post_student_draft_generate(
                        args,
                        post,
                        stats,
                        student_url,
                        recovery_payload,
                        student_headers,
                        req_id,
                        start_step + accept_len,
                        int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                        fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                        route_mode=student_route.mode,
                    )
                    stats["outer_student_http_calls"] += 1
                    recovery_parse_start = time.perf_counter()
                    rec_token, rec_logprob = extract_single_output_token(recovery_response)
                    recovery_parse_ms = (time.perf_counter() - recovery_parse_start) * 1000.0
                    record_student_runtime_attribution(
                        stats,
                        route=student_route,
                        payload=recovery_payload,
                        response=recovery_response,
                        response_parse_ms=recovery_parse_ms,
                        input_ids_len=len(prefix_ids),
                        draft_len=1,
                        returned_tokens=1 if rec_token is not None else 0,
                        return_logprob=bool(recovery_payload.get("return_logprob", False)),
                    )
                    if rec_token is None:
                        recovery_source = "teacher_top1_fallback"
                        stats["recovery_teacher_top1_fallback_chunks"] += 1
                        rec_token = select_recovery_token(recovery_topk, eos_token_id)
                        rec_logprob = 0.0
                    else:
                        stats["recovery_student_sampling_chunks"] += 1
                else:
                    recovery_source = "empty_topk_fallback"
                    stats["recovery_empty_topk_chunks"] += 1
                    rec_token = select_recovery_token(recovery_topk, eos_token_id)
                recovery_end_ms = time.perf_counter() * 1000.0
                record_zmq_draft_latency(
                    stats,
                    recovery_ms=recovery_end_ms - recovery_start_ms,
                )
                recovery_rank = -1
                for idx, token_id in enumerate(recovery_topk):
                    if int(token_id) == int(rec_token):
                        recovery_rank = idx
                        break
                if recovery_rank >= 0:
                    stats["recovery_rank_sum"] += recovery_rank
                    stats["recovery_rank_max"] = max(int(stats.get("recovery_rank_max", 0) or 0), recovery_rank)
                maybe_log_student_recovery_diagnostic(
                    stats,
                    req_id=req_id,
                    start_step=start_step,
                    accept_len=accept_len,
                    recovery_topk=recovery_topk,
                    recovery_token=int(rec_token),
                    recovery_source=recovery_source,
                )
                # Phase 1B: recovery invalidates native session KV; next chunk must recreate from full prefix.
                if not bool(stats.get("native_chunk_reset_on_reject", False)):
                    stats.pop("student_native_session_last_rid", None)
                generated_ids.append(int(rec_token))
                prefix_ids.append(int(rec_token))
                teacher_topk_token_ids.append(recovery_topk)
                student_logprobs.append(float(rec_logprob))
                if eos_token_id is not None and int(rec_token) == eos_token_id:
                    _record_current_chunk_trace()
                    break

            _record_current_chunk_trace()

            next_adaptive_draft_len = update_adaptive_draft_len_with_state(
                adaptive_draft_len,
                drafted=len(candidate_token_ids),
                accepted=accept_len,
                recovered=recovered,
                state=adaptive_state,
                min_len=adaptive_min_len,
                max_len=adaptive_max_len,
                step=adaptive_step,
                adaptive_policy=adaptive_policy,
                target_accepted_per_call=target_accepted_per_call,
                student_http_ms=student_http_ms,
                latency_backoff_ms=latency_backoff_ms,
                target_latency_ms=target_latency_ms,
                prefetch_adopted=prefetch_adopted_for_chunk,
            )
            risk = {"risk_level": "green"}
            capped_draft_len = next_adaptive_draft_len
            if risk_scheduler_mode in ("cap", "two_speed"):
                risk = estimate_draft_risk(
                    risk_confidence_summary,
                    recovered=recovered,
                    accept_ratio=(float(accept_len) / float(len(candidate_token_ids)) if candidate_token_ids else 0.0),
                    full_accept_streak=int(stats.get("pipeline_prefetch_full_accept_streak", 0) or 0),
                    student_http_ms=student_http_ms,
                    latency_backoff_ms=latency_backoff_ms,
                    red_cap=int(getattr(args, "tgsopd_zmq_draft_risk_red_cap", 28)),
                    yellow_cap=int(getattr(args, "tgsopd_zmq_draft_risk_yellow_cap", 40)),
                )
                capped_draft_len = apply_risk_cap_to_draft_len(
                    next_adaptive_draft_len,
                    risk,
                    min_len=adaptive_min_len,
                    max_len=adaptive_max_len,
                )
                update_risk_scheduler_stats(stats, risk, cap_applied=capped_draft_len < next_adaptive_draft_len)
                if risk_scheduler_mode == "two_speed":
                    risk_scheduler_decision = resolve_two_speed_scheduler_decision(
                        risk,
                        base_prefetch_enabled=bool(one_step_prefetch_enabled),
                    )
                    stats["risk_mode_last"] = str(risk_scheduler_decision["risk_mode"])
                    if risk_scheduler_decision["risk_mode"] == "guarded":
                        stats["risk_guarded_chunks"] = int(stats.get("risk_guarded_chunks", 0) or 0) + 1
                    elif risk_scheduler_decision["risk_mode"] == "fast":
                        stats["risk_fast_chunks"] = int(stats.get("risk_fast_chunks", 0) or 0) + 1
                    if not should_keep_one_step_prefetch_for_risk_decision(
                        stats,
                        prefetch_task_present=prefetch_task is not None,
                        prefetched=prefetched,
                        risk_scheduler_mode=risk_scheduler_mode,
                        risk_scheduler_decision=risk_scheduler_decision,
                    ):
                        if prefetched is not None:
                            prefetched_start_step = int(prefetched.get("start_step", start_step))
                            discarded_prefetch_attempts[prefetched_start_step] = (
                                discarded_prefetch_attempts.get(prefetched_start_step, 0) + 1
                            )
                        if prefetch_task is not None:
                            if prefetch_start_step is not None:
                                discarded_prefetch_attempts[int(prefetch_start_step)] = (
                                    discarded_prefetch_attempts.get(int(prefetch_start_step), 0) + 1
                                )
                            await cancel_prefetch_task(prefetch_task)
                            prefetch_task = None
                            prefetch_start_step = None
                            prefetch_draft_len = None
                        prefetched = None
                next_adaptive_draft_len = capped_draft_len
            tail_risk_decision = {
                **risk,
                "prefetch_allowed": risk_scheduler_decision.get("prefetch_allowed", one_step_prefetch_enabled),
            }
            tail_state = classify_tail_state(args, generated_tokens=len(generated_ids), chunks=int(stats.get("chunks", 0) or 0))
            tail_decision = resolve_tail_aware_scheduler_decision(
                args=args,
                tail_state=tail_state,
                risk_decision=tail_risk_decision,
                next_draft_len=next_adaptive_draft_len,
                recent_accept_ratio=(float(accept_len) / float(len(candidate_token_ids)) if candidate_token_ids else 0.0),
                recent_recovery_chunks=1 if recovered else 0,
            )
            if tail_state.get("tail_aware_enabled"):
                update_tail_aware_scheduler_stats(stats, tail_decision)
                next_adaptive_draft_len = int(tail_decision["draft_len"])
                risk_scheduler_decision["prefetch_allowed"] = bool(tail_decision["prefetch_allowed"])
            if prefetch_task is not None and prefetch_draft_len is not None and prefetch_draft_len > next_adaptive_draft_len:
                if prefetch_start_step is not None:
                    discarded_prefetch_attempts[int(prefetch_start_step)] = (
                        discarded_prefetch_attempts.get(int(prefetch_start_step), 0) + 1
                    )
                stats["pipeline_prefetch_discarded_chunks"] += 1
                stats["pipeline_prefetch_cancelled_chunks"] += 1
                stats["tail_prefetch_discarded_chunks"] += int(is_tail_aware_active_tail(stats))
                stats["tail_prefetch_cancelled_chunks"] += int(is_tail_aware_active_tail(stats))
                stats["risk_prefetch_cap_discarded_chunks"] = int(
                    stats.get("risk_prefetch_cap_discarded_chunks", 0) or 0
                ) + 1
                await cancel_prefetch_task(prefetch_task)
                prefetch_task = None
                prefetch_start_step = None
                prefetch_draft_len = None
            if not update_prefetch_cap_invariant_stats(
                stats,
                prefetched,
                capped_next_draft_len=next_adaptive_draft_len,
                risk_scheduler_mode=risk_scheduler_mode,
            ):
                prefetched = None
            record_adaptive_draft_state(stats, adaptive_state)
            if next_adaptive_draft_len > adaptive_draft_len:
                stats["draft_len_increase_chunks"] += 1
            elif next_adaptive_draft_len < adaptive_draft_len:
                stats["draft_len_decrease_chunks"] += 1
            adaptive_draft_len = next_adaptive_draft_len
    finally:
        if prefetch_task is not None and not prefetch_task.done():
            if prefetch_start_step is not None:
                discarded_prefetch_attempts[int(prefetch_start_step)] = (
                    discarded_prefetch_attempts.get(int(prefetch_start_step), 0) + 1
                )
            stats["pipeline_prefetch_cancelled_chunks"] += 1
            await cancel_prefetch_task(prefetch_task)
        if stateful_session is not None:
            try:
                stats["student_stateful_session_close_attempts"] += 1
                close_ok = await close_tgsopd_stateful_session(stateful_session, post)
                if not close_ok:
                    stats["student_stateful_session_close_errors"] += 1
            except Exception as exc:
                stats["student_stateful_session_close_errors"] += 1
                logger.warning("[TGSOPD][zmq-draft] stateful session close failed for req=%s: %s", req_id, exc)
        # Phase 1B: close native session
        if stats.get("student_native_session_opened") or stats.get("student_native_session_last_rid") is not None:
            from relax.algorithms.tgsopd.sglang_native_session import close_native_session

            await close_native_session(
                student_url.rsplit("/generate", 1)[0] if "/generate" in student_url else student_url,
                post,
                session_id=req_id,
            )
            stats.pop("student_native_session_opened", None)
            stats.pop("student_native_session_last_rid", None)
        try:
            ch.notify_eos(req_id)
        finally:
            ch.close()

    sample.tokens = list(sample.tokens or prompt_ids) + generated_ids
    sample.rollout_tokens = list(sample.rollout_tokens or prompt_ids) + generated_ids
    sample.response_length += len(generated_ids)
    sample.response += tokenizer.decode(generated_ids, skip_special_tokens=True)
    sample.rollout_log_probs = student_logprobs
    sample.teacher_topk_token_ids = teacher_topk_token_ids
    elapsed = time.perf_counter() - start
    stats["generated_tokens"] = len(generated_ids)
    stats["tok_per_s"] = len(generated_ids) / elapsed if elapsed > 0 else 0.0
    stats["draft_len_final"] = adaptive_draft_len
    record_adaptive_draft_state(stats, adaptive_state)
    finalize_tgsopd_critical_path_trace(
        sample,
        stats,
        critical_path_trace,
        completed_at_ms=time.perf_counter() * 1000.0,
    )
    finalize_zmq_draft_stats(stats)
    sample.metadata["tgsopd_zmq_draft_verify"] = dict(stats)
    logger.info(
        "[TGSOPD][zmq-draft] generated=%s draft_len=%s adaptive=%s-%s final=%s avg_draft=%.2f "
        "chunks=%s outer_student_http_calls=%s student_rid_chunks=%s sticky_header_chunks=%s "
        "student_route=%s direct_enabled=%s direct_chunks=%s router_chunks=%s router_fallback_chunks=%s "
        "direct_discovery_attempts=%s direct_discovery_errors=%s direct_empty_discovery=%s "
        "direct_discovery_ms=%.2f direct_discovery_ms_max=%.2f "
        "direct_post_errors=%s direct_fallback_posts=%s direct_worker_count=%s "
        "coalesce_enabled=%s coalesce_mode=%s coalesce_q_ms=%.2f coalesce_batch_avg=%.2f "
        "coalesce_batch_max=%s physical_http_calls=%s coalesce_errors=%s "
        "stateful_session_requested=%s stateful_session_enabled=%s stateful_session_mode=%s "
        "stateful_probe_attempts=%s stateful_probe_errors=%s stateful_create_attempts=%s stateful_create_errors=%s "
        "stateful_generate_chunks=%s stateful_generate_errors=%s stateful_fallback_chunks=%s "
        "stateful_reset_attempts=%s stateful_reset_errors=%s stateful_close_attempts=%s stateful_close_errors=%s "
        "stateful_probe_ms=%.2f stateful_create_ms=%.2f stateful_generate_ms=%.2f stateful_generate_ms_max=%.2f "
        "stateful_fallback_reason=%s "
        "accept_ratio=%.3f rejected_ratio=%.3f avg_accept=%.2f accepted_per_call=%.2f recovery=%s recovery_chunks=%s full_accept=%s "
        "student_ms=%.2f student_http_ms=%.2f student_http_ms_per_chunk=%.2f "
        "student_client_http_ms=%.2f student_client_http_ms_max=%.2f "
        "student_response_body_read_ms=%.2f student_response_body_read_ms_max=%.2f "
        "student_json_parse_ms=%.2f student_json_parse_ms_max=%.2f "
        "student_http_retry_count=%s student_http_retry_count_max=%s "
        "student_sglang_queue_ms=%.2f student_sglang_queue_ms_max=%.2f "
        "student_sglang_prefill_ms=%.2f student_sglang_prefill_ms_max=%.2f "
        "student_sglang_decode_ms=%.2f student_sglang_decode_ms_max=%.2f "
        "student_sglang_total_ms=%.2f student_sglang_total_ms_max=%.2f student_sglang_timing_chunks=%s "
        "pipeline_overlap_ms=%.2f pipeline_overlap_ms_max=%.2f pipeline_teacher_wait_ms=%.2f "
        "pipeline_teacher_wait_ms_max=%.2f pipeline_student_ms_per_chunk=%.2f "
        "pipeline_prefetch_eligible=%s pipeline_non_full=%s pipeline_eos=%s pipeline_overlap_ratio=%.3f "
        "one_step_prefetch=%s prefetch_mode=%s prefetch_streak=%s prefetch_streak_required=%s prefetch_gate_blocked=%s "
        "prefetch_recovery_reset=%s prefetch_submitted=%s prefetch_adopted=%s prefetch_discarded=%s "
        "prefetch_cancelled=%s prefetch_errors=%s prefetch_wait_ms=%.2f prefetch_wait_ms_max=%.2f "
        "student_parse_ms=%.2f student_logprob_parse_ms=%.2f "
        "teacher_ms=%.2f teacher_ms_per_chunk=%.2f teacher_http_ms=%.2f "
        "verifier_queue_ms=%.2f verifier_queue_ms_per_chunk=%.2f "
        "verifier_total_ms=%.2f coord_overhead_ms=%.2f recovery_ms=%.2f "
        "student_ms_max=%.2f student_http_ms_max=%.2f student_parse_ms_max=%.2f "
        "student_logprob_parse_ms_max=%.2f teacher_ms_max=%.2f teacher_http_ms_max=%.2f "
        "verifier_queue_ms_max=%.2f verifier_total_ms_max=%.2f coord_overhead_ms_max=%.2f "
        "teacher_ids_only_requested=%s teacher_ids_only_field_present=%s "
        "teacher_ids_only_missed=%s teacher_ids_only_field_name=%s "
        "teacher_fallback_input_top_logprobs_present=%s teacher_input_top_rows=%s "
        "teacher_input_top_last_row_len_max=%s teacher_output_top_logprobs_present=%s "
        "draft_adj=%s effective_adj=%s adj_inc=%s adj_dec=%s adj_cooldown=%s adj_clamped=%s cooldown=%s "
        "low_streak_max=%s high_streak_max=%s critical_path_done_ms=%.2f critical_path_tail_le2_ms=%.2f "
        "critical_path_active_start_min=%s critical_path_active_start_max=%s "
        "critical_path_active_end_min=%s critical_path_active_end_max=%s critical_path_tail_le2_chunks=%s "
        "critical_path_chunks=%s critical_path_recovery_chunks=%s critical_path_student_http_ms=%.2f "
        "critical_path_teacher_wait_ms=%.2f %s tok_per_s=%.2f",
        len(generated_ids),
        draft_len,
        stats["draft_len_min"],
        stats["draft_len_max"],
        stats["draft_len_final"],
        stats["avg_draft_len"],
        stats["chunks"],
        stats["outer_student_http_calls"],
        stats["student_rid_chunks"],
        stats["student_sticky_header_chunks"],
        stats["student_route_mode"],
        stats["student_direct_worker_enabled"],
        stats["student_direct_worker_chunks"],
        stats["student_router_chunks"],
        stats["student_router_fallback_chunks"],
        stats["student_direct_worker_discovery_attempts"],
        stats["student_direct_worker_discovery_errors"],
        stats["student_direct_worker_empty_discovery"],
        stats.get("student_direct_worker_discovery_ms_sum", 0.0),
        stats.get("student_direct_worker_discovery_ms_max", 0.0),
        stats["student_direct_worker_post_errors"],
        stats["student_direct_worker_fallback_posts"],
        stats["student_direct_worker_count"],
        stats["student_coalescer_enabled"],
        stats["student_coalescer_mode"],
        stats["student_coalescer_queue_ms_sum"],
        (
            float(stats["student_coalescer_flush_size_sum"]) / float(stats["student_coalescer_physical_http_calls"])
            if stats["student_coalescer_physical_http_calls"]
            else 0.0
        ),
        stats["student_coalescer_flush_size_max"],
        stats["student_coalescer_physical_http_calls"],
        stats["student_coalescer_errors"],
        stats["student_stateful_session_requested"],
        stats["student_stateful_session_enabled"],
        stats["student_stateful_session_mode"],
        stats["student_stateful_session_probe_attempts"],
        stats["student_stateful_session_probe_errors"],
        stats["student_stateful_session_create_attempts"],
        stats["student_stateful_session_create_errors"],
        stats["student_stateful_session_generate_chunks"],
        stats["student_stateful_session_generate_errors"],
        stats["student_stateful_session_fallback_chunks"],
        stats["student_stateful_session_reset_attempts"],
        stats["student_stateful_session_reset_errors"],
        stats["student_stateful_session_close_attempts"],
        stats["student_stateful_session_close_errors"],
        stats["student_stateful_session_probe_ms_sum"],
        stats["student_stateful_session_create_ms_sum"],
        stats["student_stateful_session_generate_ms_sum"],
        stats["student_stateful_session_generate_ms_max"],
        stats["student_stateful_session_fallback_reason"],
        stats["acceptance_ratio"],
        stats["rejected_ratio"],
        stats["avg_accept_len"],
        stats["accepted_tokens_per_student_http_call"],
        stats["recovery_tokens"],
        stats["recovery_chunks"],
        stats["full_accept_chunks"],
        stats["student_draft_ms_sum"],
        stats["student_http_ms_sum"],
        stats["student_http_ms_per_chunk"],
        stats.get("student_client_http_ms_sum", 0.0),
        stats.get("student_client_http_ms_max", 0.0),
        stats.get("student_response_body_read_ms_sum", 0.0),
        stats.get("student_response_body_read_ms_max", 0.0),
        stats.get("student_json_parse_ms_sum", 0.0),
        stats.get("student_json_parse_ms_max", 0.0),
        stats.get("student_http_retry_count_sum", 0),
        stats.get("student_http_retry_count_max", 0),
        stats.get("student_sglang_queue_ms_sum", 0.0),
        stats.get("student_sglang_queue_ms_max", 0.0),
        stats.get("student_sglang_prefill_ms_sum", 0.0),
        stats.get("student_sglang_prefill_ms_max", 0.0),
        stats.get("student_sglang_decode_ms_sum", 0.0),
        stats.get("student_sglang_decode_ms_max", 0.0),
        stats.get("student_sglang_total_ms_sum", 0.0),
        stats.get("student_sglang_total_ms_max", 0.0),
        stats.get("student_sglang_timing_chunks", 0),
        stats["pipeline_potential_overlap_ms_sum"],
        stats["pipeline_potential_overlap_ms_max"],
        stats["pipeline_teacher_wait_ms_sum"],
        stats["pipeline_teacher_wait_ms_max"],
        stats["pipeline_student_draft_ms_per_chunk"],
        stats["pipeline_full_accept_prefetch_eligible_chunks"],
        stats["pipeline_non_full_accept_chunks"],
        stats["pipeline_eos_after_accept_chunks"],
        stats["pipeline_overlap_opportunity_ratio"],
        stats["pipeline_one_step_prefetch_enabled"],
        stats["pipeline_prefetch_mode"],
        stats.get("pipeline_prefetch_full_accept_streak", 0),
        stats.get("pipeline_prefetch_full_accept_streak_required", 0),
        stats.get("pipeline_prefetch_gate_blocked_chunks", 0),
        stats.get("pipeline_prefetch_recovery_reset_chunks", 0),
        stats["pipeline_prefetch_submitted_chunks"],
        stats["pipeline_prefetch_adopted_chunks"],
        stats["pipeline_prefetch_discarded_chunks"],
        stats["pipeline_prefetch_cancelled_chunks"],
        stats["pipeline_prefetch_errors"],
        stats["pipeline_prefetch_wait_ms_sum"],
        stats["pipeline_prefetch_wait_ms_max"],
        stats["student_parse_ms_sum"],
        stats["student_logprob_parse_ms_sum"],
        stats["teacher_replay_ms_sum"],
        stats["teacher_replay_ms_per_chunk"],
        stats["teacher_http_ms_sum"],
        stats["verifier_queue_ms_sum"],
        stats["verifier_queue_ms_per_chunk"],
        stats["verifier_total_ms_sum"],
        stats["coord_overhead_ms_sum"],
        stats["recovery_ms_sum"],
        stats["student_draft_ms_max"],
        stats["student_http_ms_max"],
        stats["student_parse_ms_max"],
        stats["student_logprob_parse_ms_max"],
        stats["teacher_replay_ms_max"],
        stats["teacher_http_ms_max"],
        stats["verifier_queue_ms_max"],
        stats["verifier_total_ms_max"],
        stats["coord_overhead_ms_max"],
        stats["teacher_ids_only_requested_chunks"],
        stats["teacher_ids_only_field_present_chunks"],
        stats["teacher_ids_only_missed_chunks"],
        stats["teacher_ids_only_field_name"],
        stats["teacher_fallback_input_top_logprobs_present_chunks"],
        stats["teacher_input_top_rows_sum"],
        stats["teacher_input_top_last_row_len_max"],
        stats["teacher_output_top_logprobs_present_chunks"],
        stats["draft_len_last_adjustment"],
        stats["draft_len_last_effective_adjustment"],
        stats["draft_len_increase_total"],
        stats["draft_len_decrease_total"],
        stats["draft_len_cooldown_total"],
        stats["draft_len_clamped_total"],
        stats["draft_len_adjustment_cooldown_chunks"],
        stats["draft_len_low_accept_streak_max"],
        stats["draft_len_high_accept_streak_max"],
        stats.get("critical_path_sample_completion_ms", 0.0),
        stats.get("critical_path_tail_active_le_2_ms", 0.0),
        stats.get("critical_path_active_start_min", 0),
        stats.get("critical_path_active_start_max", 0),
        stats.get("critical_path_active_end_min", 0),
        stats.get("critical_path_active_end_max", 0),
        stats.get("critical_path_tail_le2_chunks", 0),
        stats.get("critical_path_chunks", 0),
        stats.get("critical_path_recovery_chunks", 0),
        stats.get("critical_path_student_http_ms_sum", 0.0),
        stats.get("critical_path_teacher_wait_ms_sum", 0.0),
        format_tgsopd_attribution_log_fields(stats),
        len(generated_ids) / elapsed if elapsed > 0 else 0.0,
    )
    return sample
