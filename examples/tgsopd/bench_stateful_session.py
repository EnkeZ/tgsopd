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

from relax.algorithms.tgsopd.stateful_session import measure_stateful_session_once, measure_stateless_generate_once


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark SGLang stateless generate vs TGSOPD stateful session.")
    parser.add_argument("--worker-url", required=True, help="SGLang worker URL, e.g. http://127.0.0.1:30000")
    parser.add_argument("--input-ids", required=True, help="Comma-separated prompt token ids")
    parser.add_argument("--draft-len", type=int, default=32, help="Number of tokens to draft per request")
    parser.add_argument("--repeat", type=int, default=3, help="Number of repetitions for each mode")
    parser.add_argument("--timeout-ms", type=int, default=30000, help="HTTP request timeout in milliseconds")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p")
    parser.add_argument("--top-k", type=int, default=-1, help="Sampling top_k")
    return parser.parse_args(argv)


def parse_input_ids(input_ids: str) -> list[int]:
    return [int(x.strip()) for x in input_ids.split(",") if x.strip()]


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
        for index in range(args.repeat):
            stateless_results.append(
                await measure_stateless_generate_once(
                    worker_url=args.worker_url,
                    post_fn=post_json,
                    prefix_ids=prefix_ids,
                    current_draft_len=args.draft_len,
                    sampling_params=sampling_params,
                )
            )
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

    return {
        "worker_url": args.worker_url,
        "input_tokens": len(prefix_ids),
        "draft_len": args.draft_len,
        "repeat": args.repeat,
        "stateless_generate": {
            "summary": summarize(stateless_results),
            "results": stateless_results,
        },
        "stateful_session": {
            "summary": summarize(stateful_results),
            "results": stateful_results,
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = asyncio.run(async_main(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
