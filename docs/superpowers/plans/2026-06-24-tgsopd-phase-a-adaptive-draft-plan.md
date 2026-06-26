# TGSOPD Phase A Adaptive Draft Optimization Plan

**Goal:** 优先降低 TGSOPD long-response / large-batch 下的 chunk/recovery 数量与 per-chunk student direct-worker HTTP 固定成本，而不是继续推进 fallback-only stateful wrapper。

**Evidence:** 隔离 SGLang fallback source microbench 已验证当前 `/tgsopd_session_*` fallback-only 不加速：short prompt stateful p50 比 stateless 慢约 5.73ms，long prompt stateful p50 比 stateless 慢约 5.23ms；payload 还多约 84.67 bytes。此前 attribution 指向主要瓶颈是 chunks/recovery 过多与每 chunk student direct-worker HTTP 固定成本。

---

## Direction ranking

1. **Phase A: 减少 chunks/recovery 次数（当前主线）**
   - 实现 per-sample adaptive draft length。
   - 目标是提高 accepted tokens per student HTTP call，降低 chunks per sample。
   - 优先在现有 `accepted_per_call` adaptive policy 上增强，不做大架构重构。

2. **Phase B: 降低 per-chunk HTTP / serving 固定成本**
   - 验证 rollout path 是否复用 persistent HTTP client / keep-alive。
   - 增加 minimal response mode 或 direct-worker hot-path 瘦身。
   - 之后再考虑 server-side paired loop。

3. **Phase C: 真正 KV-resident / scheduler-level session feasibility spike**
   - 先 isolated 验证 SGLang OpenSession append path 能否真实降低 `#new-token` 与 latency。
   - 若可行，再桥接 `/tgsopd_session_*` 到 scheduler session。
   - 若不可行，再考虑 TGSOPD 专用 scheduler request；不要直接重构 scheduler。

---

## Phase A implementation plan

### Task A1: Locate current adaptive draft path and preserve existing behavior

**Primary files:**
- `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- `relax/algorithms/tgsopd/arguments.py` only if new CLI flags are required
- `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Known existing functions:**
- `update_adaptive_draft_len_with_state(...)`
- `resolve_zmq_adaptive_draft_policy(args, draft_len)`
- `resolve_zmq_adaptive_draft_strategy(args)`
- `record_adaptive_draft_state(stats, state)`
- `record_zmq_draft_chunk(...)`
- `finalize_zmq_draft_stats(stats)`

**Rule:** Prefer enhancing existing `accepted_per_call` behavior over adding a new policy name, unless tests show the current behavior cannot express the desired strategy.

### Task A2: Add RED tests for Phase A adaptive policy

Add tests covering conservative, per-sample draft length adaptation:

- high accepted-per-call / full-accept streak increases one step only;
- recovery immediately backs off one step;
- low accepted-per-call backs off toward min;
- latency backoff blocks increase;
- adaptive state records enough counters for later attribution.

Run targeted pytest and verify the new test fails for the expected reason before production changes.

### Task A3: Implement minimal adaptive policy enhancement

Expected draft length ladder:

```text
start = args.tgsopd_zmq_draft_len
min = args.tgsopd_zmq_draft_adaptive_min_len
max = args.tgsopd_zmq_draft_adaptive_max_len
step = args.tgsopd_zmq_draft_adaptive_step

if recovered:
    next_len = max(min, current_len - step)
elif accepted_per_call >= target for enough consecutive chunks and latency not high:
    next_len = min(max, current_len + step)
elif accepted_per_call is clearly below target floor:
    next_len = max(min, current_len - step)
else:
    keep current_len
```

Keep changes local to `update_adaptive_draft_len_with_state(...)` and stats recording unless tests require otherwise.

### Task A4: Add / verify metrics needed for benchmark interpretation

Ensure stats or metadata expose:

- `draft_len_avg`, `draft_len_min`, `draft_len_max`
- `chunks`
- `outer_student_http_calls`
- `accepted_tokens_per_student_http_call`
- `recovery_chunks`, `recovery_tokens`
- adaptive current/min/max/step/policy/target
- direct-worker route counts and student HTTP latency attribution

If these already exist, do not duplicate them; only add missing compact scalars needed for logs.

### Task A5: Run focused verification

Run at minimum:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py -q
pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py -q
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py relax/algorithms/tgsopd/arguments.py
```

If `arguments.py` is not changed, still compile the modified file.

### Task A6: Benchmark after local verification

Use the existing project benchmark flow only after tests pass. Compare against recent baseline using:

- step time / warm step time;
- chunks per sample;
- accepted tokens per student HTTP call;
- recovery chunks/tokens;
- student direct-worker HTTP latency;
- straggler summary and tail metrics.

Success means chunks per sample decreases and accepted-per-call increases without recovery exploding, with step time improving.

---

## Guardrails

- Do not use full Relax `start_all.sh` for isolated serving API microbench; use isolated SGLang server for serving-only questions.
- Do not treat fallback-only `/tgsopd_session_*` as a performance win; it is only API shape / metadata compatibility until true scheduler-level session exists.
- Avoid blind sweeps. Change one policy dimension at a time and validate with attribution metrics.
- Do not commit unless explicitly asked.
