# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path


_PREFILL_RE = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?"
    r"#running-req: (\d+), #queue-req: (\d+)"
)
_DECODE_RE = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+).*?#queue-req: (\d+)")
_REPEATED_RE = re.compile(r"\[repeated (\d+)x across cluster\]")


def _line_multiplier(line: str) -> int:
    match = _REPEATED_RE.search(line)
    if match is None:
        return 1
    return int(match.group(1)) + 1


def analyze_files(paths: list[Path]) -> dict[str, collections.Counter[int]]:
    counters: dict[str, collections.Counter[int]] = {
        "prefill_new_seq": collections.Counter(),
        "prefill_running_req": collections.Counter(),
        "prefill_queue_req": collections.Counter(),
        "decode_running_req": collections.Counter(),
        "decode_queue_req": collections.Counter(),
    }
    for path in paths:
        with path.open(errors="ignore") as handle:
            for line in handle:
                multiplier = _line_multiplier(line)
                prefill = _PREFILL_RE.search(line)
                if prefill is not None:
                    new_seq, _new_token, _cached_token, running_req, queue_req = map(int, prefill.groups())
                    counters["prefill_new_seq"][new_seq] += multiplier
                    counters["prefill_running_req"][running_req] += multiplier
                    counters["prefill_queue_req"][queue_req] += multiplier
                    continue
                decode = _DECODE_RE.search(line)
                if decode is not None:
                    running_req, _token, queue_req = map(int, decode.groups())
                    counters["decode_running_req"][running_req] += multiplier
                    counters["decode_queue_req"][queue_req] += multiplier
    return counters


def _format_counter(counter: collections.Counter[int]) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{key}:{counter[key]}" for key in sorted(counter))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize SGLang prefill/decode batching from Relax logs.")
    parser.add_argument("logs", nargs="+", type=Path, help="Log files to parse")
    args = parser.parse_args()

    counters = analyze_files(args.logs)
    prefill_total = sum(counters["prefill_new_seq"].values())
    decode_total = sum(counters["decode_running_req"].values())
    print(f"prefill_total={prefill_total}")
    print(f"prefill_new_seq={_format_counter(counters['prefill_new_seq'])}")
    print(f"prefill_running_req={_format_counter(counters['prefill_running_req'])}")
    print(f"prefill_queue_req={_format_counter(counters['prefill_queue_req'])}")
    print(f"decode_total={decode_total}")
    print(f"decode_running_req={_format_counter(counters['decode_running_req'])}")
    print(f"decode_queue_req={_format_counter(counters['decode_queue_req'])}")


if __name__ == "__main__":
    main()
