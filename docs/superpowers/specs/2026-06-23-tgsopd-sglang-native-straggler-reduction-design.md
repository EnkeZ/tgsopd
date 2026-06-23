# TGSOPD SGLang-native Straggler Reduction Design

## 背景

Active-fix benchmark 已确认 TGSOPD rollout-batch-level active trace 生效：active samples 会从 rollout batch 初始值递减到尾部 1–2 个 samples。新的 tail 指标说明长尾确实存在，但平均 `tail_le2` 不是主耗时项。当前主要瓶颈是 rollout 供数慢导致训练侧等待，sample-level 根因集中在 straggler samples 的 critical path 过长。

已观测到的关键现象：

- warm `perf/step_time` 约 17.78s。
- warm `perf/train_wait_time` 约 9.25s。
- `critical_path_student_http_ms` 均值约 2.56s/sample，高于 teacher wait。
- `critical_path_teacher_wait_ms` 均值约 0.94s/sample。
- `critical_path_chunks` 均值约 15.8，最大 30。
- `critical_path_recovery_chunks` 均值约 7.9，最大 25。
- `critical_path_done_ms` 最大约 6.3s。
- `critical_path_tail_le2_ms` 均值约 186ms，最大约 1.96s。

结论：整体确实被 straggler samples 拖慢，但 straggler 的根因主要是 sample 内部多 chunk、多 recovery、每 chunk student direct-worker HTTP/serving 固定成本累积，而不是最后 active<=2 阶段平均占比很大。

## 目标

本设计目标是建立一条贴合 SGLang 的 TGSOPD 优化路线：

1. 先补齐 SGLang-native runtime attribution，把 student/teacher/cache/routing/straggler 开销拆清楚。
2. 同时验证短期低侵入优化和中期 session-first 主线。
3. 尽量原生利用 SGLang 的 RadixAttention/prefix cache、direct worker、routing key、request/session API、custom endpoint、custom logit processor、streaming 与 scheduler/overlap 能力。
4. 只把 vLLM/ORCA 作为系统设计原则参考，不照搬 vLLM 的实现。

## 非目标

本轮不做以下事项：

- 不把 Relax rollout 改成完整 continuous batching / active request pool。
- 不重写 SGLang scheduler。
- 不引入大规模 speculative decoding/EAGLE 作为当前主线。
- 不进行大范围参数 sweep。
- 不默认启用 HiCache 或 DP attention；这些只在后续指标证明适合当前 workload 时评估。
- 不改变训练算法的 batch/advantage/TransferQueue 语义。

## 设计原则

### SGLang 优先

TGSOPD 当前路径要逐步从外部 chunk HTTP 驱动，转向 SGLang runtime 可以理解的 request/session 生命周期。vLLM 的 continuous batching、prefix/KV cache、scheduler priority、preemption、chunked prefill、disaggregated prefill-decode 只作为原则参考；实际实现应优先复用 SGLang 的原生机制。

### 先 attribution，后优化

每次优化前必须能解释当前耗时来自哪里。不能只看到 `student_http_ms` 大就直接判断 HTTP 是唯一瓶颈；需要拆分 payload、routing、worker locality、cache、scheduler/queue、model forward、response serialization、JSON parse、ZMQ wait、recovery reset 等开销。

### 优先压 straggler critical path

优化排序按当前 benchmark 证据确定：

1. student per-chunk path。
2. chunks/recovery variance。
3. teacher verify path。
4. active<=2 tail-specific behavior。

## Phase 0：SGLang-native attribution

Phase 0 只增加指标，不改变默认行为。它的产物是能解释每个 slow sample 的 runtime breakdown。

### Student direct-worker attribution

每个 student draft chunk 记录以下字段：

- `student_route_mode`：`router`、`direct_worker`、`router_fallback`、`stateful_session`。
- `student_worker_hash`：selected worker 的稳定 hash。
- `student_direct_worker_fallback_reason`：fallback 原因。
- `student_payload_bytes`：请求体大小。
- `student_response_bytes`：响应体大小。
- `student_input_ids_len`：发送给 SGLang 的 input ids 长度。
- `student_draft_len`：本 chunk 请求的 max_new_tokens / draft_len。
- `student_returned_tokens`：实际返回 token 数。
- `student_return_logprob_enabled`：是否请求 logprob。
- `student_http_wall_ms`：HTTP 调用 wall time。
- `student_response_parse_ms`：客户端解析 response 的时间。
- `student_coalescer_queue_ms`、`student_coalescer_flush_size`、`student_physical_http_calls`：仅在 coalescer 开启时记录。
- `student_cached_prompt_tokens`、`student_prompt_tokens`：如果 SGLang response/meta 可获取则记录；不可获取时先不填，用 worker/routing/input_len 作为 proxy。

这些字段用于判断 `student_http_ms` 高的原因是模型 decode、payload/JSON、worker queue、direct worker fallback、cache miss，还是 chunk 数过多导致固定成本累积。

### Teacher verify attribution

每个 teacher forced replay / verify request 记录以下字段：

- `teacher_verifier_queue_ms`。
- `teacher_http_wall_ms`。
- `teacher_response_parse_ms`。
- `teacher_payload_bytes`。
- `teacher_response_bytes`。
- `teacher_topk_rows`。
- `teacher_forced_replay_input_len`。
- `teacher_worker_hash`，如果可获取。
- `teacher_cached_prompt_tokens`、`teacher_prompt_tokens`，如果可获取。
- `teacher_ids_only_enabled`。

这些字段用于判断 teacher path 是否需要进一步做 SGLang-native verify endpoint，还是保持 forced replay 并优化 response shape 即可。

### Cache and routing locality attribution

每个 sample 聚合以下字段：

- `student_same_sample_same_worker_ratio`。
- `teacher_same_sample_same_worker_ratio`。
- `route_key` 或 route key hash。
- `rid_pattern`。
- `direct_worker_enabled`。
- `router_fallback_count`。
- `radix_cache_enabled`，如果配置或 response 可获取。
- `cached_token_ratio_proxy`，由可用 cache metrics 或稳定 worker/input prefix proxy 计算。

这些字段用于判断同一个 sample 的连续 chunks 是否稳定命中同一 worker 和相同 prefix cache locality。

### Straggler summary

每个 sample 完成时输出 summary：

- `sample_done_ms`。
- `chunks`。
- `recovery_chunks`。
- `full_accept_chunks`。
- `accepted_tokens_per_call`。
- `student_http_ms_sum`。
- `teacher_wait_ms_sum`。
- `response_parse_ms_sum`。
- `payload_bytes_sum`。
- `response_bytes_sum`。
- `cost_per_progress_token`。
- `slowest_chunk_id`。
- `slowest_chunk_worker_hash`。
- `slowest_chunk_route_mode`。
- `slowest_chunk_draft_len`。
- `slowest_chunk_recovered`。
- `active_start_min`、`active_start_max`、`active_end_min`、`active_end_max`。
- `tail_le2_ms`。

`cost_per_progress_token` 定义为：

```text
(student_http_ms_sum + teacher_wait_ms_sum + response_parse_ms_sum + recovery_ms_sum) / max(1, accepted_tokens + recovery_tokens)
```

## Phase 1A：短期 SGLang-friendly 优化候选

Phase 1A 不默认实现所有优化。Phase 0 指标完成后，选择最能解释当前瓶颈的一项先做。

### Compact ids-only response

如果 Phase 0 证明 payload/response/parse 成本显著，则优先做 compact response：

- student draft response 尽量只返回 output token ids、必要 logprob、finish reason。
- teacher verify response 尽量只返回 top-K token ids，后续可演进为直接返回 accept_len + recovery_token。
- 不返回 decoded text。
- 不返回 verbose OpenAI-style logprob object，除非训练侧或 correctness check 明确需要。
- 保留现有 `rollout_log_probs` 长度校验要求，不破坏训练数据完整性。

### Cost-aware adaptive draft controller

如果 Phase 0 证明 chunks/recovery 方差是主要 straggler 来源，则优化 adaptive draft controller。

目标函数从 acceptance ratio 改为 cost per progress token：

```text
cost_per_progress_token = (student_http_ms + teacher_wait_ms + parse_ms + recovery_ms) / progressed_tokens
```

第一版 controller 使用三态：

- `EXPLORE`：在少量候选 draft_len 之间试探。
- `STABLE`：固定当前 cost 较低的 draft_len，避免每 chunk 抖动。
- `RECOVERY_GUARD`：连续 early reject/recovery 时短暂降低 draft_len；cooldown 后必须重新 probe，避免永久塌缩到 min draft length。

### Tail and straggler priority

如果 Phase 0 证明 tail max 或 straggler wait 主要来自 teacher/coordinator queue，则做 priority-aware coordinator/verifier 调度。

进入 straggler mode 的条件包括：

- `active_samples <= 2`。
- sample elapsed 明显高于 batch median。
- `recovery_chunks` 或 recovery ratio 高。
- chunks 高。
- remaining tokens 少且即将完成。

straggler mode 行为包括：

- teacher verify queue 优先。
- draft_len 使用 conservative policy。
- 禁用高风险 optimistic prefetch。
- direct-worker fallback 更快暴露并记录。

### Cache-aware route validation

如果 Phase 0 证明 worker locality 或 prefix cache locality 不稳定，则优先修 routing/cache：

- 确认 direct worker sticky 是否稳定。
- 对比 router、direct worker sticky、可用时的 SGLang Model Gateway/cache-aware routing。
- 保持 same sample 到 same worker 的稳定性。
- 避免 prompt serialization 或 rid/key 差异破坏 prefix cache。

## Phase 1B：Session-first microbench

Phase 1B 与 Phase 1A 并行，但先做 microbench，不直接替换完整训练路径。

### 要验证的问题

当前 stateless direct-worker path 每个 chunk 都发送 full `input_ids` 并调用 `/generate`。Session-first path 应验证是否能变成：

```text
open session once -> step session many times -> recover/reset when needed -> close session
```

### Microbench baseline

Baseline 使用当前 direct-worker stateless generate：

- 每 chunk 传 full input ids。
- 每 chunk 调 `/generate`。
- 记录 per chunk latency、payload bytes、response bytes、tokens/sec、fallback count。

### Microbench candidate

Candidate 使用现有或新增的 TGSOPD stateful session endpoint：

- `/tgsopd_session_create`。
- `/tgsopd_session_generate`。
- `/tgsopd_session_reset` 或 fallback stateless。
- `/tgsopd_session_close`。

第一版只要求 full-accept path 正确且更快：

- full accept：session 继续推进。
- reject/recovery：reset session 或 fallback stateless。
- sample 完成：close session。

验收标准是：

```text
stateful_session_step_ms < stateless_generate_ms
```

并且 full-accept path token ids/logprobs 与 baseline 对齐。

### Phase 1B live microbench 结果（2026-06-23）

在 live Relax benchmark 运行中抓取 rollout worker 后，stateful session microbench 已完成一次成功验证：

- worker：`http://10.247.238.239:15162`。
- wrapper 结果：`microbench_rc=0`，`benchmark_rc=0`。
- microbench 配置：`input_tokens=4`，`draft_len=32`，`repeat=3`。
- stateless `/generate`：`ok_count=3/3`，平均 `190.72ms`，最小 `131.03ms`，最大 `309.91ms`，无 errors。
- stateful session：`ok_count=3/3`，平均 `141.88ms`，最小 `139.06ms`，最大 `144.28ms`，无 errors。
- stateful endpoint 404、Triton CPU pointer crash、`RemoteProtocolError`、`ValueError` 在最终成功路径中均未复现。

结论：Phase 1B 的 narrow live-worker microbench 满足 `stateful_session_step_ms < stateless_generate_ms`，说明 session-first 路线值得继续推进。但当前实现仍是 `phase1_fallback_only`：Relax 每个 chunk 仍发送 full `input_ids`，SGLang endpoint 内部仍 fallback 到普通 `generate_request`，尚未做到 KV-resident session cursor 或增量 append/commit。因此下一阶段不能直接宣称完整 rollout 性能问题已解决，应继续以 warm-step、chunks/recovery、student per-chunk latency 作为真实验收指标。

### 后续 session recovery

只有当 full-accept session path 有收益时，才继续实现：

- session accept prefix。
- session append recovery token。
- session continue。
- 避免 rejected chunk 后整段 reset。

## Phase 2：SGLang-native teacher verify primitive

Phase 2 是长期方向，不进入第一轮实施范围。目标是让 teacher worker 暴露 compact TGSOPD verify primitive：

```text
/tgsopd_verify
```

输入：

```json
{
  "session_id": "...",
  "candidate_token_ids": [1, 2, 3]
}
```

输出：

```json
{
  "accept_len": 2,
  "recovery_token_id": 123,
  "topk_token_ids": [[...], [...], [...]]
}
```

这样 teacher worker 可以原生复用 KV/session，减少 forced replay HTTP response、top_logprobs JSON 和 Python top-K parsing。

## Phase 3：Continuous rollout / active pool

Phase 3 只作为未来方向。当前不改变 Relax 训练侧 batch 语义。后续如果确认训练算法和 TransferQueue 可以接受 streaming samples，再设计：

- rolling active request pool。
- 完成样本进入 streaming buffer。
- slow sample late buffer。
- active pool replacement。
- trainer 消费 enough samples 而不是固定输入 batch 全完成。

## 验证计划

### 单元测试

- Attribution helper 对 malformed metadata、missing fields、non-numeric values 保持健壮。
- Straggler summary 能正确聚合 per-chunk 字段。
- Cost per progress token 的分母至少为 1，避免除零。
- Session microbench 工具在 endpoint 不可用时明确报告 fallback/unsupported，不静默成功。

### Targeted integration tests

- 当前 TGSOPD tail async tests 继续通过。
- ZMQ draft critical path trace tests 继续通过。
- 新增 compact/attribution fields 不破坏现有 stats key。

### Benchmark validation

第一轮 benchmark 不要求所有优化都变快；它必须产出可解释 breakdown：

- student path breakdown。
- teacher path breakdown。
- route/cache locality summary。
- straggler summary。
- stateful vs stateless microbench 对比。

如果 Phase 1A 实现某个短期优化，则验证：

- warm `step_time`。
- warm `train_wait_time`。
- `critical_path_done_ms` max/p90。
- `critical_path_student_http_ms` mean/p90/max。
- `chunks` max/p90。
- `recovery_chunks` max/p90。
- `tail_le2_ms` max。

## 风险与缓解

### 指标开销影响性能

缓解：默认只记录 compact scalar；大字段、per-chunk lists 或 verbose JSON 通过诊断开关启用。

### SGLang cache metrics 不可直接获取

缓解：先记录 worker locality、input length、route key、fallback count 等 proxy；后续需要时再 patch SGLang endpoint 返回 cache metrics。

### Compact response 破坏训练 logprob

缓解：compact path 先只用于 teacher top-K 或非训练必需字段；student rollout logprobs 保持训练侧校验。任何压缩都必须通过 `rollout_log_probs` 长度检查。

### Adaptive controller 再次塌缩

缓解：第一版使用三态 controller、cooldown、forced re-probe，禁止永久停留在 min draft length。

### Session-first correctness 风险

缓解：先 microbench；第一版只支持 full-accept adoption；reject/recovery 走 reset 或 stateless fallback；只有数据证明收益后再实现 native recovery。

### Scope creep

缓解：第一轮实施只包含 Phase 0、Phase 1B microbench，以及 Phase 1A 中由 Phase 0 数据选出的一个短期优化。Phase 2/3 只作为后续架构方向记录。

## 实施边界

第一轮 implementation plan 应覆盖：

1. Phase 0 attribution 字段、聚合和日志输出。
2. Phase 1B stateful session microbench/validation path。
3. 一个 Phase 1A 短期优化 slot 的选择机制与最小实现；默认根据 Phase 0 数据决定具体选择。

第一轮 implementation plan 不应覆盖：

- 完整 teacher native verify endpoint。
- 完整 continuous rollout pool。
- 大规模 SGLang scheduler 改造。
- 多种 draft policy 的 sweep。
