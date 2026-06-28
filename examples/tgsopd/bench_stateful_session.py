# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any

_RELAX_DIR = Path(__file__).resolve().parents[2]
if str(_RELAX_DIR) not in sys.path:
    sys.path.insert(0, str(_RELAX_DIR))

import httpx

from relax.algorithms.tgsopd.sglang_native_session import (
    build_session_draft_payload,
    close_native_session,
    extract_output_ids_and_logprobs,
    normalize_generate_response,
    open_native_session,
)
from relax.algorithms.tgsopd.stateful_session import (
    _json_payload_size,
    build_stateless_generate_payload,
    build_tgsopd_session_generate_payload,
    close_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    measure_stateful_session_once,
    measure_stateless_generate_once,
    reset_tgsopd_stateful_session,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark SGLang stateless generate vs TGSOPD stateful session.")
    parser.add_argument("--worker-url", required=True, help="SGLang worker URL, e.g. http://127.0.0.1:30000")
    parser.add_argument("--input-ids", required=True, help="Comma-separated prompt token ids")
    parser.add_argument("--draft-len", type=int, default=32, help="Number of tokens to draft per request")
    parser.add_argument("--chunks", type=int, default=1, help="Number of sequential chunks per repetition")
    parser.add_argument(
        "--modes",
        default="stateless,stateful",
        help="Comma-separated modes: stateless,stateful,sglang-native",
    )
    parser.add_argument(
        "--partial-reject-at",
        type=int,
        default=-1,
        help="0-based chunk index where stateful/native session should reset after a simulated partial reject; -1 disables",
    )
    parser.add_argument(
        "--accept-tokens",
        type=int,
        default=0,
        help="Number of drafted tokens to append before a simulated recovery token on partial reject",
    )
    parser.add_argument("--recovery-token-id", type=int, default=None, help="Recovery token id for partial reject simulation")
    parser.add_argument("--repeat", type=int, default=3, help="Number of repetitions for each mode")
    parser.add_argument("--timeout-ms", type=int, default=30000, help="HTTP request timeout in milliseconds")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p")
    parser.add_argument("--top-k", type=int, default=-1, help="Sampling top_k")
    return parser.parse_args(argv)


def parse_input_ids(input_ids: str) -> list[int]:
    return [int(x.strip()) for x in input_ids.split(",") if x.strip()]


def parse_modes(modes: str) -> list[str]:
    aliases = {
        "stateless_generate": "stateless",
        "stateful_session": "stateful",
        "native": "sglang-native",
        "sglang_native": "sglang-native",
    }
    parsed = []
    for item in modes.split(","):
        mode = item.strip().lower()
        if not mode:
            continue
        mode = aliases.get(mode, mode)
        if mode not in {"stateless", "stateful", "sglang-native"}:
            raise ValueError(f"Unsupported benchmark mode: {item}")
        if mode not in parsed:
            parsed.append(mode)
    return parsed or ["stateless", "stateful"]


def _append_generated_tokens(prefix_ids: list[int], output_ids: list[int]) -> None:
    prefix_ids.extend(int(token_id) for token_id in output_ids)


def _simulate_partial_reject_prefix(
    prefix_ids: list[int],
    output_ids: list[int],
    *,
    accept_tokens: int,
    recovery_token_id: int | None,
) -> None:
    if not output_ids:
        return
    accepted = [int(token_id) for token_id in output_ids[: max(0, int(accept_tokens))]]
    prefix_ids.extend(accepted)
    if recovery_token_id is None:
        prefix_ids.append(int(output_ids[min(len(output_ids) - 1, len(accepted))]))
    else:
        prefix_ids.append(int(recovery_token_id))


async def measure_stateless_sequence(
    *,
    worker_url: str,
    post_fn: Any,
    prefix_ids: list[int],
    chunks: int,
    draft_len: int,
    sampling_params: dict[str, Any],
    partial_reject_at: int = -1,
    accept_tokens: int = 0,
    recovery_token_id: int | None = None,
) -> dict[str, Any]:
    current_prefix = list(prefix_ids)
    chunk_results = []
    fallback_count = 0
    reset_count = 0
    for chunk_index in range(max(1, int(chunks))):
        payload = build_stateless_generate_payload(
            prefix_ids=current_prefix,
            current_draft_len=draft_len,
            sampling_params=sampling_params,
        )
        start = asyncio.get_running_loop().time()
        response = await post_fn(f"{worker_url.rstrip('/')}/generate", payload, headers=None)
        latency_ms = (asyncio.get_running_loop().time() - start) * 1000.0
        output_ids = [int(token_id) for token_id in response.get("output_ids") or []]
        result = {
            "ok": True,
            "mode": "stateless_generate",
            "latency_ms": latency_ms,
            "payload_bytes": _json_payload_size(payload),
            "response_bytes": _json_payload_size(response),
            "returned_tokens": len(output_ids),
            "output_ids": output_ids,
            "prompt_tokens": (response.get("meta_info") or {}).get("prompt_tokens"),
            "cached_tokens": (response.get("meta_info") or {}).get("cached_tokens"),
        }
        result["chunk_index"] = chunk_index
        result["input_tokens"] = len(current_prefix)
        chunk_results.append(result)
        if not result.get("ok"):
            return _summarize_sequence_result("stateless_generate", chunk_results, fallback_count, reset_count)
        output_ids = [int(token_id) for token_id in result.get("output_ids", [])]
        if chunk_index == int(partial_reject_at):
            _simulate_partial_reject_prefix(
                current_prefix,
                output_ids,
                accept_tokens=accept_tokens,
                recovery_token_id=recovery_token_id,
            )
        else:
            _append_generated_tokens(current_prefix, output_ids)
    return _summarize_sequence_result("stateless_generate", chunk_results, fallback_count, reset_count)


async def measure_stateful_sequence(
    *,
    worker_url: str,
    post_fn: Any,
    session_id: str,
    prefix_ids: list[int],
    chunks: int,
    draft_len: int,
    sampling_params: dict[str, Any],
    partial_reject_at: int = -1,
    accept_tokens: int = 0,
    recovery_token_id: int | None = None,
) -> dict[str, Any]:
    current_prefix = list(prefix_ids)
    chunk_results = []
    fallback_count = 0
    reset_count = 0
    client = None
    try:
        client = await create_tgsopd_stateful_session(worker_url, post_fn, session_id=session_id)
        for chunk_index in range(max(1, int(chunks))):
            payload_for_size = build_tgsopd_session_generate_payload(
                session_id=client.session_id,
                prefix_ids=current_prefix,
                current_draft_len=draft_len,
                sampling_params=sampling_params,
                fallback_to_generate=True,
            )
            start = asyncio.get_running_loop().time()
            output = await generate_tgsopd_stateful_session(
                client,
                post_fn,
                prefix_ids=current_prefix,
                current_draft_len=draft_len,
                sampling_params=sampling_params,
            )
            latency_ms = (asyncio.get_running_loop().time() - start) * 1000.0
            output_ids = [int(token_id) for token_id in output.get("output_ids") or []]
            chunk_result = {
                "ok": True,
                "mode": "stateful_session",
                "chunk_index": chunk_index,
                "latency_ms": latency_ms,
                "payload_bytes": _json_payload_size(payload_for_size),
                "response_bytes": _json_payload_size(output),
                "returned_tokens": len(output_ids),
                "output_ids": output_ids,
                "input_tokens": len(current_prefix),
                "prompt_tokens": (output.get("meta_info") or {}).get("prompt_tokens"),
                "cached_tokens": (output.get("meta_info") or {}).get("cached_tokens"),
            }
            chunk_results.append(chunk_result)
            if chunk_index == int(partial_reject_at):
                reset_count += 1
                if not await reset_tgsopd_stateful_session(client, post_fn):
                    fallback_count += 1
                _simulate_partial_reject_prefix(
                    current_prefix,
                    output_ids,
                    accept_tokens=accept_tokens,
                    recovery_token_id=recovery_token_id,
                )
            else:
                _append_generated_tokens(current_prefix, output_ids)
        return _summarize_sequence_result("stateful_session", chunk_results, fallback_count, reset_count)
    except Exception as exc:
        chunk_results.append({"ok": False, "mode": "stateful_session", "latency_ms": 0.0, "error": str(exc)})
        return _summarize_sequence_result("stateful_session", chunk_results, fallback_count, reset_count)
    finally:
        if client is not None:
            try:
                await close_tgsopd_stateful_session(client, post_fn)
            except Exception:
                pass


def _summarize_sequence_result(
    mode: str,
    chunk_results: list[dict[str, Any]],
    fallback_count: int,
    reset_count: int,
) -> dict[str, Any]:
    ok_results = [result for result in chunk_results if result.get("ok")]
    return {
        "ok": len(ok_results) == len(chunk_results),
        "mode": mode,
        "latency_ms": sum(float(result.get("latency_ms", 0.0) or 0.0) for result in chunk_results),
        "payload_bytes": sum(int(result.get("payload_bytes", 0) or 0) for result in ok_results),
        "response_bytes": sum(int(result.get("response_bytes", 0) or 0) for result in ok_results),
        "returned_tokens": sum(int(result.get("returned_tokens", 0) or 0) for result in ok_results),
        "prompt_tokens": sum(
            int(result["prompt_tokens"]) for result in ok_results if result.get("prompt_tokens") is not None
        ),
        "cached_tokens": sum(
            int(result["cached_tokens"]) for result in ok_results if result.get("cached_tokens") is not None
        ),
        "chunks": len(chunk_results),
        "reset_count": int(reset_count),
        "fallback_count": int(fallback_count),
        "errors": [str(result["error"]) for result in chunk_results if not result.get("ok") and result.get("error")],
        "chunk_results": chunk_results,
    }


async def measure_sglang_native_sequence(
    *,
    worker_url: str,
    post_fn: Any,
    session_id: str,
    prefix_ids: list[int],
    chunks: int,
    draft_len: int,
    sampling_params: dict[str, Any],
    partial_reject_at: int = -1,
    accept_tokens: int = 0,
    recovery_token_id: int | None = None,
) -> dict[str, Any]:
    current_prefix = list(prefix_ids)
    chunk_results = []
    fallback_count = 0
    reset_count = 0
    last_rid = None
    opened = False
    try:
        await open_native_session(worker_url, post_fn, session_id=session_id)
        opened = True
        for chunk_index in range(max(1, int(chunks))):
            rid = f"{session_id}:chunk-{chunk_index}"
            payload = build_session_draft_payload(
                is_first=last_rid is None,
                session_id=session_id,
                last_rid=last_rid,
                prefix_ids=current_prefix,
                draft_len=draft_len,
                sampling_params=sampling_params,
                rid=rid,
                append_input_ids=None,
            )
            start = asyncio.get_running_loop().time()
            response = await post_fn(worker_url.rstrip("/") + "/generate", payload, headers=None)
            response_obj = normalize_generate_response(response)
            latency_ms = (asyncio.get_running_loop().time() - start) * 1000.0
            output_ids, _logprobs = extract_output_ids_and_logprobs(response)
            chunk_results.append(
                {
                    "ok": True,
                    "mode": "sglang_native_session",
                    "chunk_index": chunk_index,
                    "latency_ms": latency_ms,
                    "payload_bytes": _json_payload_size(payload),
                    "response_bytes": _json_payload_size(response),
                    "returned_tokens": len(output_ids),
                    "output_ids": output_ids,
                    "input_tokens": len(current_prefix),
                    "prompt_tokens": (response_obj.get("meta_info") or {}).get("prompt_tokens"),
                    "cached_tokens": (response_obj.get("meta_info") or {}).get("cached_tokens"),
                }
            )
            last_rid = (response_obj.get("meta_info") or {}).get("id") or rid
            if chunk_index == int(partial_reject_at):
                reset_count += 1
                await close_native_session(worker_url, post_fn, session_id=session_id)
                opened = False
                last_rid = None
                _simulate_partial_reject_prefix(
                    current_prefix,
                    output_ids,
                    accept_tokens=accept_tokens,
                    recovery_token_id=recovery_token_id,
                )
                if chunk_index + 1 < max(1, int(chunks)):
                    await open_native_session(worker_url, post_fn, session_id=session_id)
                    opened = True
            else:
                _append_generated_tokens(current_prefix, output_ids)
        return _summarize_sequence_result("sglang_native_session", chunk_results, fallback_count, reset_count)
    except Exception as exc:
        chunk_results.append({"ok": False, "mode": "sglang_native_session", "latency_ms": 0.0, "error": str(exc)})
        return _summarize_sequence_result("sglang_native_session", chunk_results, fallback_count, reset_count)
    finally:
        if opened:
            await close_native_session(worker_url, post_fn, session_id=session_id)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _average_metric(results: list[dict[str, Any]], key: str) -> float | None:
    values = [float(result[key]) for result in results if result.get(key) is not None]
    return statistics.fmean(values) if values else None


def summarize(results: list[dict[str, Any]], mode: str | None = None) -> dict[str, Any]:
    selected = [result for result in results if mode is None or result.get("mode") == mode]
    ok_results = [result for result in selected if result.get("ok")]
    latencies = [float(result["latency_ms"]) for result in ok_results]
    errors = [str(result["error"]) for result in selected if not result.get("ok") and result.get("error")]
    prompt_tokens_avg = _average_metric(ok_results, "prompt_tokens")
    cached_tokens_avg = _average_metric(ok_results, "cached_tokens")
    return {
        "count": len(selected),
        "ok_count": len(ok_results),
        "latency_ms_avg": statistics.fmean(latencies) if latencies else None,
        "latency_ms_min": min(latencies) if latencies else None,
        "latency_ms_max": max(latencies) if latencies else None,
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p90": _percentile(latencies, 0.90),
        "payload_bytes_avg": _average_metric(ok_results, "payload_bytes"),
        "response_bytes_avg": _average_metric(ok_results, "response_bytes"),
        "prompt_tokens_avg": prompt_tokens_avg,
        "cached_tokens_avg": cached_tokens_avg,
        "cached_token_ratio_avg": cached_tokens_avg / prompt_tokens_avg if prompt_tokens_avg else None,
        "fallback_count": sum(int(result.get("fallback_count", 0) or 0) for result in selected),
        "reset_count": sum(int(result.get("reset_count", 0) or 0) for result in selected),
        "chunks_avg": _average_metric(ok_results, "chunks"),
        "input_tokens_avg": _average_metric(ok_results, "input_tokens"),
        "errors": errors,
    }


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    prefix_ids = parse_input_ids(args.input_ids)
    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }

    async with httpx.AsyncClient(timeout=args.timeout_ms / 1000.0) as client:
        async def post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

        stateless_results = []
        stateful_results = []
        native_results = []
        modes = parse_modes(args.modes)
        for index in range(args.repeat):
            if args.chunks <= 1 and args.partial_reject_at < 0 and "stateless" in modes:
                stateless_results.append(
                    await measure_stateless_generate_once(
                        worker_url=args.worker_url,
                        post_fn=post_json,
                        prefix_ids=prefix_ids,
                        current_draft_len=args.draft_len,
                        sampling_params=sampling_params,
                    )
                )
            elif "stateless" in modes:
                stateless_results.append(
                    await measure_stateless_sequence(
                        worker_url=args.worker_url,
                        post_fn=post_json,
                        prefix_ids=prefix_ids,
                        chunks=args.chunks,
                        draft_len=args.draft_len,
                        sampling_params=sampling_params,
                        partial_reject_at=args.partial_reject_at,
                        accept_tokens=args.accept_tokens,
                        recovery_token_id=args.recovery_token_id,
                    )
                )
            if args.chunks <= 1 and args.partial_reject_at < 0 and "stateful" in modes:
                stateful_results.append(
                    await measure_stateful_session_once(
                        worker_url=args.worker_url,
                        post_fn=post_json,
                        session_id=f"bench-{uuid.uuid4().hex}-{index}",
                        prefix_ids=prefix_ids,
                        current_draft_len=args.draft_len,
                        sampling_params=sampling_params,
                    )
                )
            elif "stateful" in modes:
                stateful_results.append(
                    await measure_stateful_sequence(
                        worker_url=args.worker_url,
                        post_fn=post_json,
                        session_id=f"bench-{uuid.uuid4().hex}-{index}",
                        prefix_ids=prefix_ids,
                        chunks=args.chunks,
                        draft_len=args.draft_len,
                        sampling_params=sampling_params,
                        partial_reject_at=args.partial_reject_at,
                        accept_tokens=args.accept_tokens,
                        recovery_token_id=args.recovery_token_id,
                    )
                )
            if "sglang-native" in modes:
                native_results.append(
                    await measure_sglang_native_sequence(
                        worker_url=args.worker_url,
                        post_fn=post_json,
                        session_id=f"bench-{uuid.uuid4().hex}-{index}",
                        prefix_ids=prefix_ids,
                        chunks=args.chunks,
                        draft_len=args.draft_len,
                        sampling_params=sampling_params,
                        partial_reject_at=args.partial_reject_at,
                        accept_tokens=args.accept_tokens,
                        recovery_token_id=args.recovery_token_id,
                    )
                )

    return {
        "worker_url": args.worker_url,
        "input_tokens": len(prefix_ids),
        "draft_len": args.draft_len,
        "chunks": args.chunks,
        "modes": modes,
        "partial_reject_at": args.partial_reject_at,
        "accept_tokens": args.accept_tokens,
        "recovery_token_id": args.recovery_token_id,
        "repeat": args.repeat,
        "stateless_generate": {
            "summary": summarize(stateless_results, "stateless_generate"),
            "results": stateless_results,
        },
        "stateful_session": {
            "summary": summarize(stateful_results, "stateful_session"),
            "results": stateful_results,
        },
        "sglang_native_session": {
            "summary": summarize(native_results, "sglang_native_session"),
            "results": native_results,
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = asyncio.run(async_main(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
