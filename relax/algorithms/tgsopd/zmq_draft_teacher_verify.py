# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Teacher-side verifier for TGSOPD ZMQ outer-http draft/verify."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx


def get_process_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def build_verifier_health_message(
    *,
    worker_id: str,
    queue_size: int,
    queue_maxsize: int,
    queued_total: int,
    processed_total: int,
    inflight: int,
    teacher_http_transport_errors: int = 0,
    teacher_http_status_errors: int = 0,
    verifier_errors_total: int = 0,
    teacher_http_last_error: str | None = None,
    rss_mb: float | None = None,
) -> dict[str, Any]:
    teacher_http_errors_total = int(teacher_http_transport_errors) + int(teacher_http_status_errors)
    message = (
        "[TGSOPD][zmq-draft-teacher] "
        f"event=health worker={worker_id} rss_mb={float(get_process_rss_mb() if rss_mb is None else rss_mb):.2f} "
        f"queue_size={int(queue_size)} queue_maxsize={int(queue_maxsize)} "
        f"queued_total={int(queued_total)} processed_total={int(processed_total)} "
        f"backlog={max(0, int(queued_total) - int(processed_total))} inflight={int(inflight)} "
        f"teacher_http_errors_total={teacher_http_errors_total} "
        f"teacher_http_transport_errors={int(teacher_http_transport_errors)} "
        f"teacher_http_status_errors={int(teacher_http_status_errors)} "
        f"verifier_errors_total={int(verifier_errors_total)}"
    )
    if teacher_http_last_error:
        message += f" teacher_http_last_error={str(teacher_http_last_error)[:300]}"
    return {"message": message, "args": (message,), "flush": True}


def _extract_input_top_logprobs_token_id_rows(meta: dict[str, Any]) -> tuple[Any, str | None]:
    if meta.get("input_top_logprobs_token_ids") is not None:
        return meta.get("input_top_logprobs_token_ids"), "input_top_logprobs_token_ids"
    if meta.get("input_top_logprobs_token_ids_only") is not None:
        return meta.get("input_top_logprobs_token_ids_only"), "input_top_logprobs_token_ids_only"
    return None, None


def extract_topk_rows_from_teacher_response(
    teacher_response: dict[str, Any],
    draft_len: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    meta = teacher_response.get("meta_info", {}) or {}
    input_top_logprobs_token_ids, _field_name = _extract_input_top_logprobs_token_id_rows(meta)
    if input_top_logprobs_token_ids is not None:
        rows = list((input_top_logprobs_token_ids or [])[-int(draft_len) :])
        topk_rows = []
        for pos_data in rows:
            if not pos_data:
                topk_rows.append([])
                continue
            topk_rows.append([int(token_id) for token_id in pos_data[:top_k]])
        return topk_rows, [[] for _ in topk_rows]

    input_top_logprobs = meta.get("input_top_logprobs", []) or []
    rows = list(input_top_logprobs[-int(draft_len) :])

    topk_rows: list[list[int]] = []
    logprob_rows: list[list[float]] = []
    for pos_data in rows:
        if not pos_data:
            topk_rows.append([])
            logprob_rows.append([])
            continue
        ids: list[int] = []
        logps: list[float] = []
        for item in pos_data[:top_k]:
            if isinstance(item, dict):
                token_id = item.get("token_id", item.get("id"))
                logprob = item.get("logprob", item.get("log_prob", 0.0))
            else:
                logprob = item[0]
                token_id = item[1]
            logps.append(float(logprob))
            ids.append(int(token_id))
        topk_rows.append(ids)
        logprob_rows.append(logps)
    return topk_rows, logprob_rows


def pull_student_draft_with_retry(
    channel: Any,
    retry_sleep_s: float = 0.1,
    *,
    log_timeout: bool = False,
) -> tuple[str, int, list[int], list[int], bool]:
    timeout_count = 0
    while True:
        try:
            return channel.pull_student_draft()
        except TimeoutError as exc:
            timeout_count += 1
            if log_timeout:
                print(
                    f"[TGSOPD][zmq-draft-teacher] event=pull_timeout "
                    f"worker={getattr(channel, 'worker_id', 'unknown')} "
                    f"count={timeout_count} error={str(exc)[:300]}",
                    flush=True,
                )
            if retry_sleep_s > 0:
                time.sleep(retry_sleep_s)


def build_teacher_http_limits_kwargs(concurrency: int) -> dict[str, int]:
    limit = max(1, int(concurrency))
    return {
        "max_connections": limit,
        "max_keepalive_connections": limit,
    }


def build_teacher_http_timeout(timeout_ms: int) -> httpx.Timeout:
    timeout_s = max(float(timeout_ms) / 1000.0, 0.001)
    return httpx.Timeout(timeout=timeout_s)


def build_verifier_startup_message(
    coord_endpoint: str,
    teacher_url: str,
    worker_id: str,
    top_k: int,
    timeout_ms: int,
    concurrency: int,
) -> dict[str, Any]:
    message = (
        "[TGSOPD][zmq-draft-teacher] started "
        f"coord={coord_endpoint} teacher={teacher_url} worker={worker_id} "
        f"top_k={top_k} timeout_ms={timeout_ms} concurrency={concurrency}"
    )
    return {"message": message, "args": (message,), "flush": True}


def build_verifier_draft_event_message(
    event: str,
    req_id: str,
    start_step: int,
    prefix_len: int,
    draft_len: int,
    queue_size: int,
    *,
    verifier_queue_ms: float | None = None,
    verifier_total_ms: float | None = None,
    teacher_http_ms: float | None = None,
    teacher_topk_rows: int | None = None,
    verifier_error: str | None = None,
) -> dict[str, Any]:
    message = (
        "[TGSOPD][zmq-draft-teacher] "
        f"event={event} req={req_id} start={start_step} "
        f"prefix_len={prefix_len} draft_len={draft_len} queue_size={queue_size}"
    )
    if verifier_queue_ms is not None:
        message += f" verifier_queue_ms={float(verifier_queue_ms):.2f}"
    if verifier_total_ms is not None:
        message += f" verifier_total_ms={float(verifier_total_ms):.2f}"
    if teacher_http_ms is not None:
        message += f" teacher_http_ms={float(teacher_http_ms):.2f}"
    if teacher_topk_rows is not None:
        message += f" teacher_topk_rows={int(teacher_topk_rows)}"
    if verifier_error:
        message += f" verifier_error={str(verifier_error)[:300]}"
    return {"message": message, "args": (message,), "flush": True}


def build_teacher_replay_payload(
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
    *,
    ids_only: bool = True,
) -> dict[str, Any]:
    payload = {
        "input_ids": list(prefix_ids) + list(draft_token_ids),
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
        },
        "return_logprob": True,
        "logprob_start_len": max(len(prefix_ids) - 1, 0),
        "top_logprobs_num": int(top_k),
    }
    if ids_only:
        payload["return_input_top_logprobs_token_ids_only"] = True
    return payload


def build_teacher_session_replay_payload(
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
    *,
    session_id: str,
    last_rid: str | None = None,
    rid: str | None = None,
    ids_only: bool = True,
) -> dict[str, Any]:
    """Build a session-aware teacher replay payload.

    First replay uses the full prefix+draft input and opens the session root.
    Subsequent replays point ``session_params.rid`` at the previous response and
    only send the new draft suffix, avoiding repeated large JSON payloads.
    """
    is_first = last_rid is None
    payload = build_teacher_replay_payload(
        prefix_ids=prefix_ids if is_first else [],
        draft_token_ids=draft_token_ids,
        top_k=top_k,
        ids_only=ids_only,
    )
    payload["logprob_start_len"] = max(len(prefix_ids) - 1, 0)
    # Do not append a sampled teacher token to the session chain: the response
    # RID must represent exactly prefix+candidate tokens so the next chunk can
    # append safely. Some SGLang versions may order tied top-K alternatives
    # differently from max_new_tokens=1 forced replay, so this mode stays opt-in.
    payload["sampling_params"]["max_new_tokens"] = 0
    payload["session_params"] = {"id": str(session_id), "replace": False}
    if last_rid is not None:
        payload["session_params"]["rid"] = str(last_rid)
    if rid is not None:
        payload["rid"] = str(rid)
    return payload


def extract_response_rid(response: dict[str, Any]) -> str | None:
    return (response.get("meta_info") or {}).get("id")


def build_teacher_session_state_for_request(
    req_id: str,
    prefix_len: int,
    draft_len: int,
    teacher_session_state: dict[str, Any],
) -> tuple[str, str | None, int, bool]:
    """Return candidate session state for the next teacher replay.

    Reuse a session only when the new prefix exactly follows the previous
    prefix+draft chain. Partial reject/recovery changes the next prefix length,
    so it must start a new session branch from the full prefix. The caller must
    commit the returned state only after replay succeeds.
    """
    generation_key = f"{req_id}:generation"
    expected_prefix_len = teacher_session_state.get(f"{req_id}:expected_prefix_len")
    can_append = expected_prefix_len == int(prefix_len)
    if can_append:
        generation = int(teacher_session_state.get(generation_key, 0) or 0)
        session_id = str(teacher_session_state.get(req_id) or f"{req_id}:teacher:{generation}")
        last_rid = teacher_session_state.get(f"{req_id}:last_rid")
        reset = False
    else:
        previous_generation = teacher_session_state.get(generation_key, -1)
        generation = int(previous_generation if previous_generation is not None else -1) + 1
        session_id = f"{req_id}:teacher:{generation}"
        last_rid = None
        reset = expected_prefix_len is not None
    return session_id, last_rid, generation, reset


def commit_teacher_session_state_for_request(
    req_id: str,
    *,
    session_id: str,
    generation: int,
    prefix_len: int,
    draft_len: int,
    response_rid: str,
    teacher_session_state: dict[str, Any],
) -> None:
    teacher_session_state[f"{req_id}:generation"] = int(generation)
    teacher_session_state[req_id] = str(session_id)
    teacher_session_state[f"{req_id}:expected_prefix_len"] = int(prefix_len) + int(draft_len)
    teacher_session_state[f"{req_id}:last_rid"] = str(response_rid)


def clear_teacher_session_state(req_id: str, teacher_session_state: dict[str, Any]) -> None:
    for key in (
        req_id,
        f"{req_id}:generation",
        f"{req_id}:last_rid",
        f"{req_id}:expected_prefix_len",
    ):
        teacher_session_state.pop(key, None)


def compute_teacher_json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


async def open_teacher_native_session(
    client: httpx.AsyncClient,
    teacher_url: str,
    *,
    session_id: str,
    capacity_of_str_len: int = 8192,
) -> None:
    response = await client.post(
        teacher_url.rstrip("/") + "/open_session",
        json={"session_id": str(session_id), "capacity_of_str_len": int(capacity_of_str_len)},
    )
    response.raise_for_status()


async def close_teacher_native_session(
    client: httpx.AsyncClient,
    teacher_url: str,
    *,
    session_id: str,
) -> None:
    try:
        response = await client.post(teacher_url.rstrip("/") + "/close_session", json={"session_id": str(session_id)})
        response.raise_for_status()
    except Exception:
        pass


async def clear_teacher_native_session_state(
    req_id: str,
    teacher_session_state: dict[str, Any],
    client: httpx.AsyncClient | None = None,
    teacher_url: str | None = None,
) -> None:
    session_id = teacher_session_state.get(req_id)
    if client is not None and teacher_url is not None and session_id:
        await close_teacher_native_session(client, teacher_url, session_id=str(session_id))
    clear_teacher_session_state(req_id, teacher_session_state)


async def post_teacher_generate(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    return_parse_ms: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], float]:
    response = await client.post(url, json=payload)
    response.raise_for_status()
    parse_start = time.perf_counter()
    response_json = response.json()
    parse_ms = (time.perf_counter() - parse_start) * 1000.0
    if return_parse_ms:
        return response_json, parse_ms
    return response_json


def extract_teacher_cache_metrics(teacher_response: dict[str, Any]) -> dict[str, int]:
    meta = teacher_response.get("meta_info", {}) or {}
    return {
        "cached_tokens": int(meta.get("cached_tokens", meta.get("cached_token_num", 0)) or 0),
        "prompt_tokens": int(meta.get("prompt_tokens", meta.get("prompt_token_num", 0)) or 0),
        "completion_tokens": int(meta.get("completion_tokens", meta.get("completion_token_num", 0)) or 0),
    }


def extract_teacher_ids_only_metrics(payload: dict[str, Any], teacher_response: dict[str, Any]) -> dict[str, Any]:
    meta = teacher_response.get("meta_info", {}) or {}
    input_top_logprobs_token_ids, ids_only_field_name = _extract_input_top_logprobs_token_id_rows(meta)
    input_top_logprobs = meta.get("input_top_logprobs")
    input_rows = input_top_logprobs_token_ids if input_top_logprobs_token_ids is not None else input_top_logprobs
    requested = bool(
        payload.get("return_input_top_logprobs_token_ids_only", False)
        or (payload.get("sampling_params") or {}).get("return_input_top_logprobs_token_ids_only", False)
    )
    last_row_len = 0
    if input_rows:
        last_row_len = len(input_rows[-1] or [])
    return {
        "teacher_ids_only_requested": requested,
        "teacher_ids_only_field_present": input_top_logprobs_token_ids is not None,
        "teacher_ids_only_field_name": ids_only_field_name or "",
        "teacher_ids_only_missed": requested and input_top_logprobs_token_ids is None,
        "teacher_fallback_input_top_logprobs_present": input_top_logprobs is not None,
        "teacher_input_top_rows": len(input_rows or []),
        "teacher_input_top_last_row_len": last_row_len,
        "teacher_output_top_logprobs_present": meta.get("output_top_logprobs") is not None,
    }


async def forced_replay_topk(
    client: httpx.AsyncClient,
    teacher_url: str,
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
    *,
    ids_only: bool = True,
) -> tuple[list[list[int]], list[list[float]], dict[str, Any]]:
    payload = build_teacher_replay_payload(prefix_ids, draft_token_ids, top_k, ids_only=ids_only)
    teacher_payload_bytes = compute_teacher_json_payload_size(payload)
    teacher_start = time.perf_counter()
    teacher_retry_count = 0
    teacher_response_parse_ms = 0.0
    while True:
        try:
            try:
                teacher_response, teacher_response_parse_ms = await post_teacher_generate(
                    client,
                    teacher_url.rstrip("/") + "/generate",
                    payload,
                    return_parse_ms=True,
                )
            except TypeError as exc:
                if "return_parse_ms" not in str(exc):
                    raise
                teacher_response = await post_teacher_generate(client, teacher_url.rstrip("/") + "/generate", payload)
                teacher_response_parse_ms = 0.0
            break
        except httpx.TransportError:
            teacher_retry_count += 1
            if teacher_retry_count > 3:
                raise
            await asyncio.sleep(0.05 * teacher_retry_count)
    teacher_http_ms = (time.perf_counter() - teacher_start) * 1000.0
    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(
        teacher_response, draft_len=len(draft_token_ids), top_k=top_k
    )
    metrics: dict[str, Any] = extract_teacher_cache_metrics(teacher_response)
    metrics.update(extract_teacher_ids_only_metrics(payload, teacher_response))
    metrics["teacher_http_ms"] = teacher_http_ms
    metrics["teacher_retry_count"] = teacher_retry_count
    metrics["teacher_payload_bytes"] = teacher_payload_bytes
    metrics["teacher_response_bytes"] = compute_teacher_json_payload_size(teacher_response)
    metrics["teacher_response_parse_ms"] = teacher_response_parse_ms
    metrics["teacher_forced_replay_input_len"] = len(payload["input_ids"])
    metrics["teacher_topk_rows"] = len(topk_rows)
    return topk_rows, logprob_rows, metrics


async def session_replay_topk(
    client: httpx.AsyncClient,
    teacher_url: str,
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
    *,
    session_id: str,
    last_rid: str | None = None,
    rid: str | None = None,
    ids_only: bool = True,
) -> tuple[list[list[int]], list[list[float]], dict[str, Any]]:
    payload = build_teacher_session_replay_payload(
        prefix_ids,
        draft_token_ids,
        top_k,
        session_id=session_id,
        last_rid=last_rid,
        rid=rid,
        ids_only=ids_only,
    )
    teacher_payload_bytes = compute_teacher_json_payload_size(payload)
    teacher_start = time.perf_counter()
    teacher_retry_count = 0
    teacher_response_parse_ms = 0.0
    opened_session = False
    if last_rid is None:
        await open_teacher_native_session(client, teacher_url, session_id=session_id)
        opened_session = True
    try:
        while True:
            try:
                try:
                    teacher_response, teacher_response_parse_ms = await post_teacher_generate(
                        client,
                        teacher_url.rstrip("/") + "/generate",
                        payload,
                        return_parse_ms=True,
                    )
                except TypeError as exc:
                    if "return_parse_ms" not in str(exc):
                        raise
                    teacher_response = await post_teacher_generate(client, teacher_url.rstrip("/") + "/generate", payload)
                    teacher_response_parse_ms = 0.0
                break
            except httpx.TransportError:
                teacher_retry_count += 1
                if teacher_retry_count > 3:
                    raise
                await asyncio.sleep(0.05 * teacher_retry_count)
        teacher_http_ms = (time.perf_counter() - teacher_start) * 1000.0
        topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(
            teacher_response, draft_len=len(draft_token_ids), top_k=top_k
        )
        response_rid = extract_response_rid(teacher_response)
        if response_rid is None:
            raise RuntimeError("teacher session replay response missing meta_info.id")
    except Exception:
        if opened_session:
            await close_teacher_native_session(client, teacher_url, session_id=session_id)
        raise
    metrics: dict[str, Any] = extract_teacher_cache_metrics(teacher_response)
    metrics.update(extract_teacher_ids_only_metrics(payload, teacher_response))
    metrics["teacher_http_ms"] = teacher_http_ms
    metrics["teacher_retry_count"] = teacher_retry_count
    metrics["teacher_payload_bytes"] = teacher_payload_bytes
    metrics["teacher_response_bytes"] = compute_teacher_json_payload_size(teacher_response)
    metrics["teacher_response_parse_ms"] = teacher_response_parse_ms
    metrics["teacher_forced_replay_input_len"] = len(payload["input_ids"])
    metrics["teacher_topk_rows"] = len(topk_rows)
    metrics["teacher_session_enabled"] = True
    metrics["teacher_session_id"] = str(session_id)
    metrics["teacher_session_last_rid"] = last_rid
    metrics["teacher_session_response_rid"] = response_rid
    return topk_rows, logprob_rows, metrics


async def forced_replay_topk_with_consistency_check(
    client: httpx.AsyncClient,
    teacher_url: str,
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
) -> tuple[list[list[int]], list[list[float]], dict[str, Any]]:
    topk_rows, logprob_rows, metrics = await forced_replay_topk(
        client,
        teacher_url,
        prefix_ids,
        draft_token_ids,
        top_k,
        ids_only=True,
    )
    fallback_topk_rows, fallback_logprob_rows, fallback_metrics = await forced_replay_topk(
        client,
        teacher_url,
        prefix_ids,
        draft_token_ids,
        top_k,
        ids_only=False,
    )
    rows_match = topk_rows == fallback_topk_rows
    metrics["teacher_ids_only_consistency_checked"] = True
    metrics["teacher_ids_only_consistency_match"] = rows_match
    metrics["teacher_ids_only_fallback_http_ms"] = fallback_metrics.get("teacher_http_ms", 0.0)
    if not rows_match:
        metrics["teacher_ids_only_consistency_mismatch"] = True
        return fallback_topk_rows, fallback_logprob_rows, metrics
    return topk_rows, logprob_rows, metrics


def update_verifier_error_stats(stats: dict[str, Any] | None, exc: Exception) -> None:
    if stats is None:
        return
    stats["verifier_errors_total"] = int(stats.get("verifier_errors_total", 0) or 0) + 1
    last_error = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, httpx.HTTPStatusError):
        stats["teacher_http_status_errors"] = int(stats.get("teacher_http_status_errors", 0) or 0) + 1
        stats["teacher_http_last_error"] = last_error[:300]
    elif isinstance(exc, httpx.TransportError):
        stats["teacher_http_transport_errors"] = int(stats.get("teacher_http_transport_errors", 0) or 0) + 1
        stats["teacher_http_last_error"] = last_error[:300]


def is_fail_fast_teacher_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.HTTPStatusError)):
        return True
    error_text = f"{type(exc).__name__}: {exc}".lower()
    oom_keywords = (
        "out of memory",
        "cuda oom",
        "cuda out of memory",
        "outofmemoryerror",
        "runtimeerror: cuda",
    )
    return any(keyword in error_text for keyword in oom_keywords)


async def process_teacher_draft_request(
    ch: Any,
    client: httpx.AsyncClient,
    teacher_url: str,
    req_id: str,
    start_step: int,
    prefix_ids: list[int],
    draft_token_ids: list[int],
    top_k: int,
    queued_at: float,
    ids_only: bool = True,
    consistency_check: bool = False,
    event_queue_size: int | None = None,
    teacher_session_state: dict[str, Any] | None = None,
    teacher_session_mode: str = "off",
    verifier_stats: dict[str, Any] | None = None,
    fail_fast_teacher_errors: bool = False,
) -> None:
    verifier_start = time.perf_counter()
    verifier_queue_ms = (verifier_start - queued_at) * 1000.0
    print(
        *build_verifier_draft_event_message(
            event="processing",
            req_id=req_id,
            start_step=start_step,
            prefix_len=len(prefix_ids),
            draft_len=len(draft_token_ids),
            queue_size=0 if event_queue_size is None else int(event_queue_size),
            verifier_queue_ms=verifier_queue_ms,
        )["args"],
        flush=True,
    )
    try:
        if teacher_session_mode != "off" and teacher_session_state is not None and not consistency_check:
            session_id, last_rid, generation, reset = build_teacher_session_state_for_request(
                req_id,
                prefix_len=len(prefix_ids),
                draft_len=len(draft_token_ids),
                teacher_session_state=teacher_session_state,
            )
            if reset:
                await clear_teacher_native_session_state(req_id, teacher_session_state, client, teacher_url)
            topk_rows, logprob_rows, metrics = await session_replay_topk(
                client,
                teacher_url,
                prefix_ids=prefix_ids,
                draft_token_ids=draft_token_ids,
                top_k=top_k,
                session_id=session_id,
                last_rid=last_rid,
                rid=f"{session_id}:verify:{int(start_step)}",
                ids_only=ids_only,
            )
            response_rid = metrics.get("teacher_session_response_rid")
            commit_teacher_session_state_for_request(
                req_id,
                session_id=session_id,
                generation=generation,
                prefix_len=len(prefix_ids),
                draft_len=len(draft_token_ids),
                response_rid=str(response_rid),
                teacher_session_state=teacher_session_state,
            )
            metrics["teacher_session_reset"] = reset
        elif consistency_check:
            topk_rows, logprob_rows, metrics = await forced_replay_topk_with_consistency_check(
                client,
                teacher_url,
                prefix_ids=prefix_ids,
                draft_token_ids=draft_token_ids,
                top_k=top_k,
            )
        else:
            topk_rows, logprob_rows, metrics = await forced_replay_topk(
                client,
                teacher_url,
                prefix_ids=prefix_ids,
                draft_token_ids=draft_token_ids,
                top_k=top_k,
                ids_only=ids_only,
            )
    except Exception as exc:
        update_verifier_error_stats(verifier_stats, exc)
        if fail_fast_teacher_errors and is_fail_fast_teacher_error(exc):
            print(
                f"[TGSOPD][zmq-draft-teacher] event=fatal_teacher_error req={req_id} "
                f"error={type(exc).__name__}: {str(exc)[:300]}",
                flush=True,
            )
            raise
        topk_rows = []
        logprob_rows = []
        metrics = {"verifier_error": f"{type(exc).__name__}: {exc}"}
        if isinstance(exc, httpx.HTTPStatusError):
            metrics["teacher_http_status_error"] = True
        elif isinstance(exc, httpx.TransportError):
            metrics["teacher_http_transport_error"] = True
    metrics["verifier_queue_ms"] = verifier_queue_ms
    metrics["verifier_total_ms"] = (time.perf_counter() - verifier_start) * 1000.0
    await asyncio.to_thread(ch.exchange_draft, req_id, start_step, topk_rows, logprob_rows, metrics)
    event = "error" if metrics.get("verifier_error") else "sent"
    print(
        *build_verifier_draft_event_message(
            event=event,
            req_id=req_id,
            start_step=start_step,
            prefix_len=len(prefix_ids),
            draft_len=len(draft_token_ids),
            queue_size=0 if event_queue_size is None else int(event_queue_size),
            verifier_queue_ms=metrics.get("verifier_queue_ms", verifier_queue_ms),
            verifier_total_ms=metrics.get("verifier_total_ms", 0.0),
            teacher_http_ms=metrics.get("teacher_http_ms", 0.0),
            teacher_topk_rows=metrics.get("teacher_topk_rows", len(topk_rows)),
            verifier_error=metrics.get("verifier_error"),
        )["args"],
        flush=True,
    )


def main() -> None:
    import argparse
    import uuid

    from relax.algorithms.tgsopd.channel import TeacherChannel

    parser = argparse.ArgumentParser(description="TGSOPD ZMQ draft teacher verifier")
    parser.add_argument("--coord-endpoint", required=True)
    parser.add_argument("--teacher-url", required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--pull-timeout-ms", type=int, default=5000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--pullers", type=int, default=None)
    parser.add_argument("--disable-ids-only", action="store_true")
    parser.add_argument("--ids-only-consistency-check", action="store_true")
    parser.add_argument("--teacher-session-mode", choices=("off", "sglang-native"), default="off")
    parser.add_argument("--health-log-interval-s", type=float, default=30.0)
    parser.add_argument("--fail-fast-teacher-errors", action="store_true")
    args = parser.parse_args()

    async def _loop() -> None:
        worker_id = f"zmq_draft_tch_{uuid.uuid4().hex[:8]}"
        ch = TeacherChannel(
            args.coord_endpoint,
            worker_id=worker_id,
            timeout_ms=args.timeout_ms,
        )
        ch.connect()
        pull_timeout_ms = min(int(args.timeout_ms), max(1000, int(args.pull_timeout_ms)))
        teacher_http_timeout_ms = int(args.timeout_ms)
        print(
            *build_verifier_startup_message(
                coord_endpoint=args.coord_endpoint,
                teacher_url=args.teacher_url,
                worker_id=worker_id,
                top_k=args.top_k,
                timeout_ms=args.timeout_ms,
                concurrency=args.concurrency,
            )["args"],
            flush=True,
        )
        try:
            pull_channel = TeacherChannel(
                args.coord_endpoint,
                worker_id=f"{worker_id}_pull",
                timeout_ms=pull_timeout_ms,
            )
            pull_channel.connect()
            exchange_channels: list[TeacherChannel] = []
            exchange_count = max(1, int(args.concurrency))
            for worker_index in range(exchange_count):
                worker_ch = TeacherChannel(
                    args.coord_endpoint,
                    worker_id=f"{worker_id}_{worker_index}",
                    timeout_ms=args.timeout_ms,
                )
                worker_ch.connect()
                exchange_channels.append(worker_ch)
            draft_queue: asyncio.Queue[tuple[str, int, list[int], list[int], bool, float]] = asyncio.Queue(
                maxsize=exchange_count
            )
            teacher_session_state: dict[str, str | None] = {}
            verifier_stats: dict[str, Any] = {
                "queued_total": 0,
                "processed_total": 0,
                "inflight": 0,
                "teacher_http_transport_errors": 0,
                "teacher_http_status_errors": 0,
                "verifier_errors_total": 0,
                "teacher_http_last_error": "",
            }

            async def _health_logger() -> None:
                interval_s = float(args.health_log_interval_s)
                if interval_s <= 0:
                    return
                while True:
                    await asyncio.sleep(interval_s)
                    print(
                        *build_verifier_health_message(
                            worker_id=worker_id,
                            queue_size=draft_queue.qsize(),
                            queue_maxsize=draft_queue.maxsize,
                            queued_total=verifier_stats.get("queued_total", 0),
                            processed_total=verifier_stats.get("processed_total", 0),
                            inflight=verifier_stats.get("inflight", 0),
                            teacher_http_transport_errors=verifier_stats.get("teacher_http_transport_errors", 0),
                            teacher_http_status_errors=verifier_stats.get("teacher_http_status_errors", 0),
                            verifier_errors_total=verifier_stats.get("verifier_errors_total", 0),
                            teacher_http_last_error=verifier_stats.get("teacher_http_last_error") or None,
                        )["args"],
                        flush=True,
                    )

            async def _puller() -> None:
                while True:
                    req_id, start_step, prefix_ids, draft_token_ids, is_abort = await asyncio.to_thread(
                        pull_student_draft_with_retry,
                        pull_channel,
                        0.1,
                        log_timeout=True,
                    )
                    queued_at = time.perf_counter()
                    if is_abort:
                        await clear_teacher_native_session_state(req_id, teacher_session_state, client, args.teacher_url)
                        print(
                            *build_verifier_draft_event_message(
                                event="abort",
                                req_id=req_id,
                                start_step=start_step,
                                prefix_len=len(prefix_ids),
                                draft_len=len(draft_token_ids),
                                queue_size=draft_queue.qsize(),
                            )["args"],
                            flush=True,
                        )
                        continue
                    print(
                        *build_verifier_draft_event_message(
                            event="pulled",
                            req_id=req_id,
                            start_step=start_step,
                            prefix_len=len(prefix_ids),
                            draft_len=len(draft_token_ids),
                            queue_size=draft_queue.qsize(),
                        )["args"],
                        flush=True,
                    )
                    await draft_queue.put((req_id, start_step, prefix_ids, draft_token_ids, is_abort, queued_at))
                    verifier_stats["queued_total"] = int(verifier_stats.get("queued_total", 0) or 0) + 1

            async def _worker(client: httpx.AsyncClient, worker_ch: TeacherChannel) -> None:
                while True:
                    req_id, start_step, prefix_ids, draft_token_ids, _is_abort, queued_at = await draft_queue.get()
                    verifier_stats["inflight"] = int(verifier_stats.get("inflight", 0) or 0) + 1
                    try:
                        await process_teacher_draft_request(
                            ch=worker_ch,
                            client=client,
                            teacher_url=args.teacher_url,
                            req_id=req_id,
                            start_step=start_step,
                            prefix_ids=prefix_ids,
                            draft_token_ids=draft_token_ids,
                            top_k=args.top_k,
                            queued_at=queued_at,
                            ids_only=not args.disable_ids_only,
                            consistency_check=args.ids_only_consistency_check,
                            event_queue_size=draft_queue.qsize(),
                            teacher_session_state=teacher_session_state,
                            teacher_session_mode=args.teacher_session_mode,
                            verifier_stats=verifier_stats,
                            fail_fast_teacher_errors=args.fail_fast_teacher_errors,
                        )
                    finally:
                        verifier_stats["inflight"] = max(0, int(verifier_stats.get("inflight", 0) or 0) - 1)
                        verifier_stats["processed_total"] = int(verifier_stats.get("processed_total", 0) or 0) + 1
                        draft_queue.task_done()

            limits = httpx.Limits(**build_teacher_http_limits_kwargs(args.concurrency))
            async with httpx.AsyncClient(
                timeout=build_teacher_http_timeout(teacher_http_timeout_ms), limits=limits
            ) as client:
                puller = asyncio.create_task(_puller())
                health_logger = asyncio.create_task(_health_logger())
                workers = [asyncio.create_task(_worker(client, worker_ch)) for worker_ch in exchange_channels]
                await asyncio.gather(puller, health_logger, *workers)
        finally:
            for worker_ch in locals().get("exchange_channels", []):
                worker_ch.close()
            if "pull_channel" in locals():
                pull_channel.close()
            ch.close()

    asyncio.run(_loop())


if __name__ == "__main__":
    main()
