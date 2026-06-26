# TGSOPD Native Scheduler Paired Decode — Design Spec

**Date:** 2026-06-25
**Status:** draft

## Problem

Paired decode (teacher top-K → student constrained sample, per token) needs ~128 HTTP
round-trips per sample (64 tokens × teacher + student). Each HTTP request carries ~1s
fixed overhead (Req construction, scheduler enqueue, batch formation, response
serialization). Step time is ~145s; 87% is rollout wait. Router bypass and adaptive
draft tuning each saved <1%.

Root cause is architectural: the paired loop lives **outside** the SGLang process.
No client-side optimization can eliminate per-step Req lifecycle costs.

## Solution

Move the teacher-student loop **inside** the student SGLang scheduler. One
`/generate` request with `max_new_tokens=64` stays alive in the scheduler's
`running_batch` for all 64 decode steps. At each step, `process_batch_result`
synchronously calls teacher (localhost HTTP, ~50ms), caches the top-K result
in `Req.sampling_params.custom_params`, and lets the scheduler continue to the
next forward. `TGSOPDStaticTopKLogitProcessor` (already built) reads the
cached top-K and masks logits.

Expected improvement: 145s → ~15-20s (eliminate student HTTP overhead entirely,
reduce teacher overhead from full HTTP lifecycle to thin localhost call).

## Architecture

### Before (current)

```
Relax Python process
  for step in range(64):
    teacher_resp = HTTP POST http://teacher:30010/generate  ← full lifecycle
    top_k = parse(teacher_resp)
    student_resp = HTTP POST http://student_router/generate  ← full lifecycle
    token = parse(student_resp)
  → 128 HTTP requests, ~1s each, ~145s total
```

### After (native)

```
Relax Python process
  student_resp = HTTP POST http://student_router/generate
    {max_new_tokens: 64, custom_params: {tgsopd_paired: true, teacher_url: ...}}
  → 1 HTTP request

Inside student SGLang scheduler:
  for step in range(64):
    forward(prompt + accepted_tokens) → logits
    custom_logit_processor: mask to top-K (cached from teacher)
    sample → token
    teacher_resp = requests.post(teacher_url, {input_ids: prefix+token, ...})
    top_k = parse(teacher_resp)
    cache in req.custom_params for next step
  → 64 teacher HTTP calls (localhost, ~50ms each), 0 student HTTP calls
  → ~5-8s teacher overhead + ~3s forward = ~8-12s total
```

### Components

```
┌─────────────────────────────────────────────────────┐
│ Relax Python                                         │
│  paired_decode_native_backend.py                     │
│  - Builds ONE /generate payload with paired flag     │
│  - Sends to student router                           │
│  - Waits for complete response                       │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP (once)
┌──────────────────────▼──────────────────────────────┐
│ Student SGLang scheduler (patched)                   │
│  sglang_scheduler_patch.py                           │
│  - apply_paired_scheduler_patch():                   │
│    Patches Scheduler.process_batch_result_decode      │
│    For paired reqs: call teacher, cache top-K,        │
│    keep req alive in running_batch                    │
│                                                      │
│  Teacher HTTP client:                                 │
│    requests.Session on scheduler, keep-alive          │
│    POST http://teacher:30010/generate                 │
│    ~50ms per call (localhost)                         │
│                                                      │
│  TGSOPDStaticTopKLogitProcessor (existing)            │
│    Reads tgsopd_allowed_token_ids from custom_params   │
│    Masks logits → -inf for non-top-K tokens           │
└─────────────────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Synchronous teacher call in `process_batch_result_decode`

**Choice:** `requests.post` (sync) instead of `httpx` (async).

**Why:** Scheduler's `event_loop_normal` is synchronous. Async would require
`asyncio.run()` wrapping or a thread pool, adding complexity. During rollout
generation the GPU batch is typically size 1, so blocking the scheduler for
50ms is acceptable. Teacher runs on a different GPU, so no resource contention.

**Risk:** If multiple paired requests share a batch, teacher calls serialize.
Mitigation: batch size 1 per engine during rollout; colocated Actor training
pauses during rollout anyway.

### 2. Reusing TGSOPDStaticTopKLogitProcessor

**Choice:** No new CustomLogitProcessor.

**Why:** The existing `TGSOPDStaticTopKLogitProcessor` already reads
`custom_params["tgsopd_allowed_token_ids"]` and masks logits. It's called once
per forward call. If we update `req.sampling_params.custom_params` between
forwards, the next LP call will see the new allowed tokens. This is already
verified working in unit tests.

### 3. No scheduler architecture change

**Choice:** Monkey-patch, not scheduler subclass.

**Why:** SGLang's scheduler is not designed for extension. A monkey-patch on
`process_batch_result_decode` and a new Req attribute (`_tgsopd_paired`) is
the same pattern already used in `sglang_req_patch.py` for `Req.__init__`.
Keeps the patch self-contained and easy to disable.

### 4. Teacher URL passed via custom_params

**Choice:** `custom_params.tgsopd_teacher_url` instead of a global config.

**Why:** Teacher URL can vary per experiment (different ports, hosts). Passing
it per-request avoids global state and makes the scheduler patch stateless.

### 5. Top-K caching in Req.custom_params

The scheduler patch writes teacher top-K into `req.sampling_params.custom_params`:

```python
req.sampling_params.custom_params["tgsopd_allowed_token_ids"] = top_k_ids
req.sampling_params.custom_params["eos_token_id"] = eos_token_id
```

`TGSOPDStaticTopKLogitProcessor` reads these exact keys. No new protocol needed.

## Files

| File | Action | Responsibility |
|------|--------|---------------|
| `relax/algorithms/tgsopd/sglang_scheduler_patch.py` | **NEW** | `apply_paired_scheduler_patch()` — monkey-patches `process_batch_result_decode` for paired reqs; creates teacher HTTP session |
| `relax/backends/sglang/sglang_engine.py` | MODIFY | Call `apply_paired_scheduler_patch()` after `apply_patch()` |
| `relax/algorithms/tgsopd/paired_decode_native_backend.py` | **NEW** | Backend that sends ONE `/generate` with paired flag |
| `relax/algorithms/tgsopd/sglang_req_patch.py` | MODIFY | Add paired request detection helper |
| `tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py` | **NEW** | Unit tests for scheduler patch |
| `tests/algorithms/tgsopd/test_paired_decode_native_backend.py` | **NEW** | Unit tests for native backend |

## Scheduler Patch Pseudocode

```python
def apply_paired_scheduler_patch():
    from sglang.srt.managers.scheduler import Scheduler
    import requests

    _orig_process_batch_result_decode = Scheduler.process_batch_result_decode

    def _patched_process_batch_result_decode(self, batch, result):
        # Call original first (updates output_ids, checks EOS, etc.)
        _orig_process_batch_result_decode(self, batch, result)

        # Initialize teacher session on scheduler (once)
        if not hasattr(self, '_tgsopd_teacher_session'):
            self._tgsopd_teacher_session = requests.Session()

        for req in batch.reqs:
            if not _is_paired_request(req):
                continue
            if req.finished():
                continue

            # Build teacher payload
            prefix_ids = req.origin_input_ids + req.output_ids
            teacher_payload = {
                "input_ids": prefix_ids,
                "sampling_params": {
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                    "top_k": 1,
                },
                "return_logprob": True,
                "logprob_start_len": len(prefix_ids) - 1,
                "top_logprobs_num": req.sampling_params.custom_params["tgsopd_top_k"],
            }

            # Sync teacher call
            teacher_url = req.sampling_params.custom_params["tgsopd_teacher_url"]
            resp = self._tgsopd_teacher_session.post(
                teacher_url, json=teacher_payload, timeout=5
            )
            resp.raise_for_status()
            teacher_output = resp.json()

            # Extract top-K
            top_k_ids, top_k_logprobs = _extract_teacher_topk_from_response(
                teacher_output, req.sampling_params.custom_params["tgsopd_top_k"]
            )

            # Cache for next forward
            req.sampling_params.custom_params["tgsopd_allowed_token_ids"] = top_k_ids

            # Keep alive: reset finished state so scheduler continues
            req._tgsopd_paired_step += 1
            if req._tgsopd_paired_step < req.sampling_params.max_new_tokens:
                req.finished_reason = None  # not actually finished yet

    Scheduler.process_batch_result_decode = _patched_process_batch_result_decode
```

## Data Flow (detailed)

```
1. Relax sends /generate:
   {
     "input_ids": [prompt...],
     "sampling_params": {
       "max_new_tokens": 64,
       "custom_params": {
         "tgsopd_paired": true,
         "tgsopd_teacher_url": "http://127.0.0.1:30010/generate",
         "tgsopd_top_k": 16,
         "tgsopd_req_id": "req-1",
         "eos_token_id": 99,
         "tgsopd_allowed_token_ids": [...]  // initial top-K for step 0
       }
     },
     "custom_logit_processor": "TGSOPDStaticTopKLogitProcessor...",
     "rid": "req-1"
   }

2. Scheduler: handle_generate_request → Req created → waiting_queue
3. Scheduler: get_next_batch → batch with this Req → run_batch (prefill)
   → forward → sample (LP masks to initial top-K) → token_0
4. Scheduler: process_batch_result_decode (patched):
   - output_ids = [token_0]
   - teacher call with input_ids = [prompt, token_0]
   - teacher returns top-K_1
   - custom_params["tgsopd_allowed_token_ids"] = top-K_1
   - req NOT finished → stays in running_batch
5. Scheduler: next iteration → get_next_batch → same Req still running
   → run_batch (decode, KV cache hit) → forward → sample (LP masks to top-K_1)
   → token_1
6. ... repeat 64 times ...
7. After step 63: EOS or max_tokens → req marked finished
   → response sent back to Relax
8. Relax: parse complete response, update Sample
```

## Testing Strategy

### Unit tests (no GPU needed)

1. `test_process_batch_result_decode_keeps_paired_req_alive`:
   - Mock scheduler, mock batch with one paired req, mock teacher response
   - Verify req stays in batch after process_batch_result_decode
   - Verify custom_params is updated with top-K

2. `test_process_batch_result_decode_finishes_on_eos`:
   - Paired req generates EOS token → req marked finished

3. `test_process_batch_result_decode_calls_teacher_with_correct_payload`:
   - Verify teacher payload format (input_ids, sampling_params, top_logprobs_num)

4. `test_paired_native_backend_sends_one_request`:
   - Verify backend sends exactly one /generate with max_new_tokens=64

### Integration smoke (GPU needed)

1. Use existing smoke preset with native backend
2. Verify: tokenizer preflight passed, paired decode loop runs, step completes
3. Compare step_time vs HTTP baseline (145.64s)

## Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| Syncing teacher call in scheduler blocks other requests | Batch size 1 during rollout; colocated actor pauses during rollout anyway |
| Scheduler monkey-patch breaks on SGLang upgrade | Patch is self-contained (~100 lines); same pattern as existing Req.__init__ patch |
| Teacher unavailable → scheduler hangs | requests.post timeout=5s; on error, abort paired request gracefully |
| req.finished_reason reset causes scheduler state corruption | Test thoroughly in unit tests with mocked scheduler state |
| custom_params not re-read between forward steps | Verify with unit test; if needed, explicitly update sampling_info in batch |

## Success Criteria

1. ✅ Unit tests pass (no GPU)
2. ✅ Smoke run completes with `perf/step_time` comparable or better than HTTP baseline
3. ✅ Target: `perf/step_time` < 30s (current: 145s)
4. ✅ Metadata shows `backend: "native_scheduler_paired"`
