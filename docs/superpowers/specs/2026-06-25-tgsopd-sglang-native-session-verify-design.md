# TGSOPD SGLang-Native Session-First Paired Decode — Design Spec

**Date:** 2026-06-25
**Status:** draft (brainstorming)

## Problem

Attribution data (2026-06-23) shows per-sample draft32 cost:

| Component | Total per sample | Per chunk |
|-----------|:----------------:|:---------:|
| **Student HTTP** | **2.53s** | 165ms |
| Teacher HTTP | 0.65s | 60ms |
| Chunks | 16 | — |
| Recovery chunks | 9 | — |

Student is 80% of HTTP cost. Each chunk sends **full `input_ids`** (growing from prompt_len to prompt_len+256), triggering a full **prefill** of the entire sequence even though the prefix hasn't changed. The existing `phase1_fallback_only` session wrapper does not fix this: internally it still calls `/generate` with full input_ids, losing KV cache across chunks.

**Root cause:** Student draft chunks are stateless `/generate` calls. SGLang has native session infrastructure (`Session`, `SessionController`, `SessionAwareCache` with `SessionSlot`) that **already** supports KV-resident streaming sessions, but TGSOPD doesn't use it for the draft path.

## Solution

Two independent SGLang server-side endpoints, both leveraging SGLang's native `Session` + `SessionAwareCache`:

### Phase 1B: Student `/tgsopd/draft` — KV-resident chunked draft

One session per sample. Chunks append new tokens only (not full prefix). SGLang's `Session.create_req()` already handles concatenation (`origin_input_ids = last_req.origin_input_ids + last_req.output_ids + new_input_ids`). `SessionAwareCache` preserves KV pool state between turns.

```
Before (stateless):
  chunk 1: POST /generate {input_ids: [prompt]}
  chunk 2: POST /generate {input_ids: [prompt + output_1]}      ← full prefill
  chunk 3: POST /generate {input_ids: [prompt + output_1..2]}   ← full prefill

After (session):
  POST /open_session {session_id, capacity_of_str_len}
  chunk 1: POST /generate {session_params: {id, rid}, input_ids: [prompt]}
  chunk 2: POST /generate {session_params: {id, rid=chunk1_rid}, input_ids: []}  ← KV hit, decode only
  chunk 3: POST /generate {session_params: {id, rid=chunk2_rid}, input_ids: []}  ← KV hit, decode only
  POST /close_session
```

Expected per-chunk student latency: 165ms → **~10-20ms** (pure decode, no prefill).

### Phase 2: Teacher `/tgsopd/verify` — session-based compact verification

One session per sample on teacher side. Each call sends only candidate token ids (not full prefix+draft). Teacher forward only the new positions (decode), returns per-position top-K.

```
Before (forced replay):
  POST /generate {input_ids: [prefix + draft_1..32], return_logprob: True, top_logprobs_num: 16}
  → full forward of prefix+32 tokens → parse output_top_logprobs → extract accept_len

After (verify):
  POST /open_session {session_id}
  POST /tgsopd/verify {session_id, candidate_token_ids: [32 tokens], top_k: 16}
  → forward only 32 new tokens (KV cache hit on prefix) → return {accept_len, topk_per_position}
  POST /close_session
```

Expected per-chunk teacher latency: 60ms → **~5-10ms**.

## Architecture

Both phases live as **SGLang server-side patches** — custom HTTP endpoints registered on the existing SGLang FastAPI app. No scheduler monkey-patching. They reuse SGLang's `Session`, `SessionController`, `SessionAwareCache`, `TokenizedGenerateReqInput`, and `Req` infrastructure.

```
Student SGLang server (existing rollout engine):
  ┌─────────────────────────────────────────┐
  │ /tgsopd/draft  (new endpoint)           │
  │   → open_session if first call          │
  │   → build session_params                │
  │   → delegate to /generate with session  │
  │   → parse response, return tokens       │
  │   → close_session on EOS or max_tokens  │
  └─────────────────────────────────────────┘

Teacher SGLang server (existing verifier):
  ┌─────────────────────────────────────────┐
  │ /tgsopd/verify  (new endpoint)          │
  │   → open_session if first call          │
  │   → accept candidate tokens one-by-one  │
  │   → return per-position top-K           │
  │   → close_session on EOS or max_tokens  │
  └─────────────────────────────────────────┘
```

## Key Design Decisions

### 1. Phase 1B wraps SGLang native `/generate` with session_params

**Not** a new forward path. We use the standard `/generate` endpoint + `session_params`. TGSOPD client sends `session_params: {id, rid, replace: false}` and empty `input_ids` for append chunks. SGLang's `Session.create_req()` handles everything: input concatenation, KV inheritance via `SessionAwareCache`, and child Req creation.

**Why this over a custom endpoint:** Zero scheduler changes. The session-aware cache already handles KV pool preservation across child reqs. The only new code is the Relax-side client that manages session lifecycle (open, draft chunks, close on finish/recovery).

### 2. Phase 2 adds a lightweight `/tgsopd/verify` endpoint on teacher

Accepts `{session_id, candidate_token_ids: list[int], top_k: int}`. Internally: create a session, submit a `/generate` for the candidate tokens, return extracted top-K per position and accept/reject decision.

**Shared code path with existing forced replay:** The underlying forward is still `/generate` with `return_logprob` + `top_logprobs_num` — but the **input** is only the new tokens (not prefix+draft), so prefill is minimal.

### 3. Recovery via session close + reopen

When teacher rejects a chunk mid-way (recovery), the student session must be reset. Close the session (releasing KV pool), reopen, and full-prefill the corrected prefix. Recovery is the uncommon case (~9/16 chunks); accept the penalty.

### 4. SGLang `SessionAwareCache` is the KV persistence mechanism

`SessionAwareCache` already:
- Wraps `RadixCache` or `MHAProxyCache`
- Has `SessionSlot` per streaming session holding `req_pool_idx` and `kv_committed_len`
- On session close → releases KV pool via `release_session()`

We do not modify cache internals. The session API is the public interface.

## Data Flow

### Phase 1B (Student Draft)

```
Relax TGSOPD draft client:
  1. POST /open_session {session_id, capacity_of_str_len=8192}
  2. For each draft chunk:
     if first chunk:
       POST /generate {session_params: {id, rid: new_rid}, input_ids: [draft_prompt]}
     else:
       POST /generate {session_params: {id, rid: last_chunk_rid}, input_ids: []}
     → parse output_ids, logprobs
     → if teacher accepts all: commit, continue to next chunk
     → if teacher rejects: close_session, reopen with corrected prefix
  3. POST /close_session {session_id}

SGLang scheduler (no changes):
  - SessionController.open() → create Session
  - Session.create_req() → concatenate input_ids, create child Req with SessionSlot
  - Model forward: KV hit on cached prefix, decode only new tokens
  - SessionAwareCache: preserve KV pool between turns
  - SessionController.close() → release KV
```

### Phase 2 (Teacher Verify)

```
Relax TGSOPD teacher verifier:
  1. POST /open_session {session_id, capacity_of_str_len=8192}
  2. POST /tgsopd/verify:
     {
       session_id,
       candidate_token_ids: [t1, t2, ..., t32],
       top_k: 16
     }
  3. Teacher endpoint:
     → for each position i in candidate_token_ids:
         submit /generate with session_params (append token i)
         → forward 1 token (KV cache hit) → return top-K logprobs
     → aggregate: accept_len, per-position top-K ids
     → return {accept_len, recovery_token_id, topk_token_ids: [[...], ...]}
  4. POST /close_session {session_id}
```

### Combined (Phase 1B + Phase 2)

```
Relax pipeline (per sample):
  1. Open student session
  2. Open teacher session
  3. For each draft chunk:
     a. Student session generate (draft N tokens) → KV hit, ~10ms
     b. Teacher verify (draft tokens) → KV hit, ~5ms
     c. If full accept → commit both sessions, next chunk
     d. If reject mid-way → close both, reopen with corrected prefix
  4. Close both sessions
```

## Files

### Relax-side (Phase 1B client)

| File | Action | Responsibility |
|------|--------|---------------|
| `relax/algorithms/tgsopd/sglang_session_client.py` | **NEW** | Client wrapper: open/close/draft/generate using SGLang native session API |
| `relax/algorithms/tgsopd/zmq_draft_verify_generate.py` | MODIFY | Replace stateless `/generate` with session-aware draft calls |
| `tests/algorithms/tgsopd/test_sglang_session_client.py` | **NEW** | Unit tests for session lifecycle, payload format, KV semantics |

### SGLang-side (Phase 2 endpoint)

| File | Action | Responsibility |
|------|--------|---------------|
| `relax/algorithms/tgsopd/sglang_verify_endpoint.py` | **NEW** | Register `/tgsopd/verify` on teacher SGLang app; handles session lifecycle internally |
| `relax/backends/sglang/sglang_engine.py` | MODIFY | Call register function for teacher engine |
| `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py` | MODIFY | Switch verifier to call `/tgsopd/verify` instead of `/generate` |
| `tests/algorithms/tgsopd/test_sglang_verify_endpoint.py` | **NEW** | Unit tests for verify endpoint logic |

## Testing Strategy

### Phase 1B — Unit tests (no GPU)

1. `test_session_client_builds_correct_first_chunk_payload`: session open + first generate with session_params
2. `test_session_client_appends_empty_input_ids_for_subsequent_chunks`: rid points to previous req
3. `test_session_client_closes_session_on_sample_done`
4. `test_session_client_reopens_on_recovery`

### Phase 1B — Integration smoke (GPU)

1. Use existing benchmark profile + session-aware draft
2. Verify: chunks still complete, step_time unchanged or improved
3. Attribution fields confirm fewer prefill tokens

### Phase 2 — Unit tests (no GPU)

1. `test_verify_endpoint_accepts_all_candidates`: mock forward, return full accept
2. `test_verify_endpoint_rejects_at_position_N`: mid-chunk reject
3. `test_verify_endpoint_handles_session_lifecycle`: open/close on verify calls

### Phase 2 — Integration (GPU needed)

1. Smoke with teacher verify endpoint + student draft32
2. Compare teacher latencies vs forced replay

## Success Criteria

### Phase 1B

1. Student session survives across full-accept chunks (KV cache hit confirmed in scheduler logs)
2. Per-chunk student latency drops from ~165ms toward ~10-20ms (decode-only)
3. Recovery path works (close + re-open session)
4. No correctness regression (same accepted tokens, same logprobs)

### Phase 2

1. Teacher verify returns correct accept_len for full-accept drafts
2. Per-chunk teacher latency drops from ~60ms toward ~5-10ms
3. Mid-chunk reject returns correct recovery position and token
4. Session lifecycle clean (no KV leak)

### Combined

1. `perf/step_time` < 15s (current benchmark draft32: 15.06s) — target ~10s or lower
2. `chunks` and `recovery_chunks` unchanged (correctness)
3. `student_http_ms_per_chunk` significantly reduced
4. `teacher_ms_per_chunk` significantly reduced
