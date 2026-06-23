# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Teacher-side verifier for TGSOPD ZMQ outer-http draft/verify."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx


def extract_topk_rows_from_teacher_response(
    teacher_response: dict[str, Any],
    draft_len: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    meta = teacher_response.get("meta_info", {}) or {}
    input_top_logprobs_token_ids = meta.get("input_top_logprobs_token_ids")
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
            logps.append(float(item[0]))
            ids.append(int(item[1]))
        topk_rows.append(ids)
        logprob_rows.append(logps)
    return topk_rows, logprob_rows


def pull_student_draft_with_retry(
    channel: Any, retry_sleep_s: float = 0.1
) -> tuple[str, int, list[int], list[int], bool]:
    while True:
        try:
            return channel.pull_student_draft()
        except TimeoutError:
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
) -> dict[str, Any]:
    message = (
        "[TGSOPD][zmq-draft-teacher] "
        f"event={event} req={req_id} start={start_step} "
        f"prefix_len={prefix_len} draft_len={draft_len} queue_size={queue_size}"
    )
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


def compute_teacher_json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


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
    input_top_logprobs_token_ids = meta.get("input_top_logprobs_token_ids")
    input_top_logprobs = meta.get("input_top_logprobs")
    input_rows = input_top_logprobs_token_ids if input_top_logprobs_token_ids is not None else input_top_logprobs
    last_row_len = 0
    if input_rows:
        last_row_len = len(input_rows[-1] or [])
    return {
        "teacher_ids_only_requested": bool(payload.get("return_input_top_logprobs_token_ids_only", False)),
        "teacher_ids_only_field_present": input_top_logprobs_token_ids is not None,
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
    teacher_http_ms = (time.perf_counter() - teacher_start) * 1000.0
    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(
        teacher_response, draft_len=len(draft_token_ids), top_k=top_k
    )
    metrics: dict[str, Any] = extract_teacher_cache_metrics(teacher_response)
    metrics.update(extract_teacher_ids_only_metrics(payload, teacher_response))
    metrics["teacher_http_ms"] = teacher_http_ms
    metrics["teacher_payload_bytes"] = teacher_payload_bytes
    metrics["teacher_response_bytes"] = compute_teacher_json_payload_size(teacher_response)
    metrics["teacher_response_parse_ms"] = teacher_response_parse_ms
    metrics["teacher_forced_replay_input_len"] = len(payload["input_ids"])
    metrics["teacher_topk_rows"] = len(topk_rows)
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
) -> None:
    verifier_start = time.perf_counter()
    verifier_queue_ms = (verifier_start - queued_at) * 1000.0
    try:
        if consistency_check:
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
        topk_rows = []
        logprob_rows = []
        metrics = {"verifier_error": f"{type(exc).__name__}: {exc}"}
    metrics["verifier_queue_ms"] = verifier_queue_ms
    metrics["verifier_total_ms"] = (time.perf_counter() - verifier_start) * 1000.0
    await asyncio.to_thread(ch.exchange_draft, req_id, start_step, topk_rows, logprob_rows, metrics)


def main() -> None:
    import argparse
    import uuid

    from relax.algorithms.tgsopd.channel import TeacherChannel

    parser = argparse.ArgumentParser(description="TGSOPD ZMQ draft teacher verifier")
    parser.add_argument("--coord-endpoint", required=True)
    parser.add_argument("--teacher-url", required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--disable-ids-only", action="store_true")
    parser.add_argument("--ids-only-consistency-check", action="store_true")
    args = parser.parse_args()

    async def _loop() -> None:
        worker_id = f"zmq_draft_tch_{uuid.uuid4().hex[:8]}"
        ch = TeacherChannel(
            args.coord_endpoint,
            worker_id=worker_id,
            timeout_ms=args.timeout_ms,
        )
        ch.connect()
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
            queue: asyncio.Queue[tuple[str, int, list[int], list[int], float]] = asyncio.Queue(
                maxsize=max(1, int(args.concurrency) * 2)
            )

            async def _producer() -> None:
                while True:
                    req_id, start_step, prefix_ids, draft_token_ids, is_abort = await asyncio.to_thread(
                        pull_student_draft_with_retry, ch
                    )
                    if is_abort:
                        print(
                            *build_verifier_draft_event_message(
                                event="abort",
                                req_id=req_id,
                                start_step=start_step,
                                prefix_len=len(prefix_ids),
                                draft_len=len(draft_token_ids),
                                queue_size=queue.qsize(),
                            )["args"],
                            flush=True,
                        )
                        continue
                    await queue.put((req_id, start_step, prefix_ids, draft_token_ids, time.perf_counter()))
                    print(
                        *build_verifier_draft_event_message(
                            event="pulled",
                            req_id=req_id,
                            start_step=start_step,
                            prefix_len=len(prefix_ids),
                            draft_len=len(draft_token_ids),
                            queue_size=queue.qsize(),
                        )["args"],
                        flush=True,
                    )

            async def _worker(client: httpx.AsyncClient) -> None:
                while True:
                    req_id, start_step, prefix_ids, draft_token_ids, queued_at = await queue.get()
                    try:
                        await process_teacher_draft_request(
                            ch=ch,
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
                        )
                    finally:
                        queue.task_done()

            limits = httpx.Limits(**build_teacher_http_limits_kwargs(args.concurrency))
            async with httpx.AsyncClient(timeout=build_teacher_http_timeout(args.timeout_ms), limits=limits) as client:
                workers = [asyncio.create_task(_worker(client)) for _ in range(max(1, int(args.concurrency)))]
                producer = asyncio.create_task(_producer())
                await asyncio.gather(producer, *workers)
        finally:
            ch.close()

    asyncio.run(_loop())


if __name__ == "__main__":
    main()
