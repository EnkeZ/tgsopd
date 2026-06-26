# TGSOPD Ready-Queue Coalescing Design

## Goal

尽可能缩短 non-colocate TGSOPD 的 warm `step_time`，优先降低 `perf/train_wait_time`。当前证据显示 student draft `/generate` 请求粒度过碎，SGLang prefill 几乎全是 singleton，因此第一阶段目标是在保留 direct-worker 低延迟和 sticky/cache 的前提下，让 ready chunks 形成 per-worker micro-batch。

## Baseline Evidence

基准运行：`raysubmit_Whem5KiQPhqKyXXp`，日志 `logs/tgsopd/qwen3-1p7B-tgsopd-2026-06-26-09:41:26.log`。

关键配置：

- `colocate=False`
- `fully_async=False`
- `tgsopd-mode=legacy-zmq`
- `tgsopd-zmq-draft-mode=outer-http`
- `tgsopd-zmq-draft-direct-worker=True`
- `rollout-max-response-len=256`
- `rollout-batch-size=6`
- `global-batch-size=6`
- `num-rollout=4`

warm step 1-3 均值：

- `perf/step_time≈9.30s`
- `perf/train_wait_time≈7.65s`
- `perf/train_time≈1.47s`
- `perf/update_weights_time≈0.18s`
- `perf/wait_time_ratio≈0.82`

SGLang batching 证据：

- prefill effective count 171；`#new-seq=1` 170 次，`#new-seq=3` 1 次。
- decode effective count 60；`#running-req=1` 43 次，`#running-req=4` 15 次。
- `#queue-req=0` 全部。

TGSOPD sample 证据：

- `direct_worker_count=2`
- `router_fallback_chunks=0`
- `coalesce_enabled=False`
- `chunks≈7`
- `student_http_ms_per_chunk≈165-200ms`
- `critical_path_student_http_ms≈1.2-1.5s/sample`
- `critical_path_teacher_wait_ms≈0.5-0.7s/sample`

## Root Cause Hypothesis

6 个 samples 确实以 asyncio tasks 并发推进，但当前 student draft path 是 per-sample per-chunk 独立 HTTP `/generate`。SGLang scheduler 没有稳定看到多个 ready chunks 同时进入 prefill；因此 GPU 高吞吐能力没有转化为低 step latency。

现有 `StudentDraftCoalescer` 已有 batch mode，但 lane key 是 `(url, routing_key)`。direct-worker 模式下不同 sample 的 `X-SMG-Routing-Key` 通常不同，即使它们落到同一个 worker URL，也会被拆进不同 lane，无法跨 sample batch。这是当前 direct-worker + coalescer 难以形成 batch 的关键设计限制。

## Design Decision

第一阶段实现 **direct-worker on + per-worker ready-queue coalescing**。

设计要点：

1. 保留 direct-worker，不先切回 router。
2. coalescer 新增 lane grouping 策略：
   - 默认保留现有 `(url, routing_key)` 行为，避免影响其他场景。
   - 新增 `url`/`worker` lane key 模式，用于 direct-worker 实验。
   - `url` 模式下同一个 worker URL 的 ready chunks 可进入同一 lane，即使 routing key 不同。
3. 不要求同一个 chunk stage 才能 batch；任何 ready chunk 只要同 worker URL 且 endpoint 参数兼容，就可被 micro-batch。
4. 初始实验使用低等待窗口：`window_ms=1-3`，`max_batch_size=2/3`。
5. batch mode 继续使用 per-item payload：
   - `input_ids: list[list[int]]`
   - `sampling_params: list[dict]`
   - `return_logprob: list[bool]`
   - `rid: list[str]`
6. batch response 按 `rid` 拆回各 pending request；如果 batched post 或 response shape 不支持，则 fallback 到 single posts，并记录错误。

## Configuration

新增 CLI/env 配置：

- CLI：`--tgsopd-zmq-draft-coalesce-lane-key`
- Env：`TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY`
- Choices：`routing`, `url`
- Default：`routing`

含义：

- `routing`：现有行为，lane key 为 `(url, routing_key)`。
- `url`：per-worker ready queue，lane key 为 `(url, None)`；适合 direct-worker coalescing 实验。

实验启动建议：

```bash
TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT=1 \
TGSOPD_ZMQ_DRAFT_COALESCE_MODE=batch \
TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY=url \
TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE=2 \
TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS=2 \
TGSOPD_ZMQ_DRAFT_COALESCE_MAX_INFLIGHT=4 \
bash examples/tgsopd/start_all.sh
```

## Experiment Matrix

### A. Baseline

- `direct_worker=on`
- `coalescing=off`
- Uses existing run as baseline; rerun only if environment changed.

### B. Primary Experiment

- `direct_worker=on`
- `coalescing=on`
- `coalesce_mode=batch`
- `coalesce_lane_key=url`
- `max_batch_size=2`
- `window_ms=2`

Success criteria:

- `Prefill #new-seq=1` share decreases.
- `Prefill #new-seq=2/3` appears regularly.
- `coalesce_batch_avg > 1.2` initially; target `>1.5`.
- `student_http_ms_per_chunk` decreases by at least 10%.
- `perf/train_wait_time` and `perf/step_time` decrease.

### C. Primary Experiment Variant

- Same as B but `max_batch_size=3`.
- Run only if B reduces `student_http_ms_per_chunk` without increasing teacher queue or tail.

### D. Direct-Off Contrast

- `direct_worker=off`
- `coalescing=off`
- Purpose: measure router natural batching and direct-worker trade-off.
- Do not promote to mainline unless `step_time` improves despite router/cache overhead.

### E. Direct-Off Global Coalescing

- Defer until B/C/D results show value.
- Higher risk due to router overhead and sticky/cache loss.

## Metrics to Collect

Step-level:

- `perf/step_time`
- `perf/train_wait_time`
- `perf/train_get_data_time`
- `perf/train_time`
- `perf/update_weights_time`
- `perf/wait_time_ratio`

Student path:

- `student_http_ms_per_chunk`
- `student_http_ms_max`
- `critical_path_student_http_ms`
- `critical_path_done_ms`
- `chunks`
- `recovery_chunks`
- `tok_per_s`

Coalescer:

- `coalesce_enabled`
- `coalesce_mode`
- `coalesce_q_ms`
- `coalesce_batch_avg`
- `coalesce_batch_max`
- `physical_http_calls`
- `coalesce_errors`

SGLang:

- `Prefill batch #new-seq` histogram
- `Decode batch #running-req` histogram
- `#queue-req`
- `#cached-token`

Teacher/control path:

- `teacher_ms`
- `teacher_http_ms`
- `verifier_queue_ms`
- `coord_overhead_ms`
- `critical_path_teacher_wait_ms`
- `critical_path_tail_le2_ms`

## Risks and Guards

1. Batched request shape may not be supported by the active SGLang endpoint.
   - Guard: existing batch mode falls back to single posts on post/shape failure.
   - Required metric: `coalesce_errors`.

2. Larger batch may improve throughput but worsen latency.
   - Guard: start with `max_batch_size=2`, `window_ms=2`.
   - Stop if `student_http_ms_per_chunk` rises or `step_time` rises.

3. Student speedup may move bottleneck to teacher verifier.
   - Guard: track `verifier_queue_ms`, `coord_overhead_ms`, `critical_path_teacher_wait_ms`.
   - Stop increasing batch size if teacher queue grows enough to cancel student gains.

4. Using URL lane key may mix different routing keys.
   - This is intended only after route has already resolved to a concrete direct worker URL.
   - It keeps worker stickiness but no longer isolates by `X-SMG-Routing-Key` within that worker.

5. Direct-off may increase router overhead or reduce cache hits.
   - Treat direct-off as contrast experiment, not first implementation target.

## Acceptance Criteria

Implementation-level:

- Existing coalescer tests continue to pass.
- New tests prove `lane_key_mode=url` batches different routing keys when URL matches.
- New tests prove different URLs stay isolated in `lane_key_mode=url`.
- New tests prove default `lane_key_mode=routing` preserves current routing-key isolation.

Experiment-level:

- Primary experiment B completes at least warm steps 1-3.
- Report includes baseline vs experiment table for step metrics, student metrics, coalescer metrics, and SGLang batch histograms.
- Mainline recommendation is based on `step_time`, not on token throughput alone.
