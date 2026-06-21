# TGSOPD outer-http draft/verify 架构优化路线

本文记录 `legacy-zmq + outer-http draft/verify` 在大 batch / 长 response 场景下的阶段二到阶段五优化结论。当前重点是减少 student `/generate` request lifecycle 长尾，而不是继续做参数 sweep。

## 当前瓶颈判断

已有 4096 + batch24 验证显示：

- teacher verifier queue 很低，teacher replay 延迟稳定。
- 长尾主要来自 student rollout SGLang `/generate`：`student_http_ms_per_chunk` 和 `student_http_ms_max` 在 tail samples 上明显放大。
- 因此优先优化 student draft request 调度、router/transport 开销和 rollout step barrier，而不是 teacher verifier 并发参数。

## 阶段二：student draft microbatch coalescer MVP

已落地最低风险 MVP：

- 新增 `relax/algorithms/tgsopd/zmq_draft_student_coalescer.py`。
- 在 engine/process 内对 student draft requests 做短窗口聚合、按 `(url, routing_key)` 分 lane、按 `max_inflight` 限流。
- MVP 仍是 `single` 模式：flush 后每个 logical chunk 仍原样单独 POST。
- 不修改 payload、headers、`rid`、`sampling_params.custom_params`。
- 不修改 `StudentChannel.exchange_draft(...)` 和 teacher verifier contract。
- 默认关闭，通过以下 opt-in 开启：

```bash
TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT=1
TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS=5
TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE=8
TGSOPD_ZMQ_DRAFT_COALESCE_MAX_INFLIGHT=8
TGSOPD_ZMQ_DRAFT_COALESCE_MODE=single
```

新增指标：

- `student_coalescer_enabled`
- `student_coalescer_mode`
- `student_coalescer_queue_ms_sum`
- `student_coalescer_queue_ms_max`
- `student_coalescer_flush_size_sum`
- `student_coalescer_flush_size_max`
- `student_coalescer_physical_http_calls`
- `student_coalescer_errors`

语义约定：

- `outer_student_http_calls` 保持 logical chunks 口径。
- `single` MVP 下 `student_coalescer_physical_http_calls == outer_student_http_calls`。
- 未来 true batched `/generate` backend 才允许 `physical_http_calls < outer_student_http_calls`。

已验证：

```bash
PYTHONPATH=. pytest tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py -v
PYTHONPATH=. pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py -q
PYTHONPATH=. pytest tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py -q
PYTHONPATH=. pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
git diff --check
```

## 阶段三：teacher verifier pipeline verify 评估

结论：本轮不直接实现 full optimistic pipeline verify，只记录设计并保留后续 gated 实现空间。

当前同步边界：

- `generate_zmq_draft_verify_tgsopd()` 每个 chunk 都严格执行 student draft → `StudentChannel.exchange_draft(...)` → teacher verify result → accept/recovery → 下一 chunk。
- `StudentChannel` 内部已有后台 recv 和 route key，但公开 API 仍是 send + wait。
- `zmq_draft_teacher_verify.py` 已有 producer + bounded queue + worker pool，teacher verifier 侧已经具备跨 request 并发能力。
- coordinator 已能按 `req_id/start_step` 管理 pending/inflight student draft，但当前 student loop 未发起同一 request 的 future-step draft。

最小安全切入点：

1. 先在 `StudentChannel` 拆出非阻塞 `submit_draft(...)` / `wait_draft(...)` API，保持行为等价。
2. 再增加默认关闭的 one-step optimistic prefetch。
3. 只允许基于 full-accept 假设的 optimistic prefix：`chunk_prefix + candidate_token_ids`。
4. 只有当前 chunk `accept_len == len(candidate_token_ids)` 且未 EOS、未达 `max_new_tokens` 时，才能采用 speculative next result。
5. 任意 reject、recovery、EOS、timeout 都必须丢弃 speculative student/teacher result。

主要风险：

- partial accept 时 optimistic prefix 错误，teacher replay top-K 不能复用。
- speculative work 会污染 committed stats、adaptive draft length 和 cache metrics，必须分开统计。
- stale future-step reply 需要 generation epoch / discard 语义，避免晚到结果影响已截断 request。
- 一旦 optimistic teacher HTTP 发出，通常无法取消；accept ratio 不高时会放大 teacher 负载。
- speculative retry 的 `rid` 必须避免与真实 retry 冲突。

建议下一步：先做 channel API 等价重构和测试，不直接改主路径；等 coalescer/direct-worker 指标稳定后，再评估 one-step full-accept optimistic pipeline。

## 阶段四：lower-overhead local student transport 评估

结论：优先做 direct worker / router bypass probe；暂缓 Ray actor data-plane、UDS 主路径和 in-process queue。

### 方案优先级

1. **Direct worker / router bypass**
   - 低侵入，最可能验证 router/proxy 一跳是否是 student HTTP 长尾来源。
   - 只作用于 outer-http draft path。
   - 通过 worker URL list + `select_sticky_worker_url(worker_urls, req_id)` 保证同一 request sticky。
   - 需要 opt-in，默认仍走 router。

2. **UDS**
   - 只适合同节点 direct local worker。
   - 需要确认当前 SGLang server 是否可用 Unix domain socket 启动。
   - 先做 standalone microbench，不接主训练。

3. **Ray actor handle**
   - 当前 `SGLangEngine` Ray actor 只是启动和管理 SGLang HTTP server process，没有稳定 `generate()` data-plane 方法。
   - Ray actor 更适合用于 worker URL/health/control-plane，不建议 per-draft generate 走 Ray RPC。

4. **In-process / local queue**
   - 需要进入 SGLang scheduler/internal request queue，侵入性高且升级脆弱。
   - 暂不推荐，除非 direct worker/UDS 后仍确认 HTTP/request lifecycle 是绝对主瓶颈。

### direct worker probe 实现

已新增默认关闭的 opt-in resolver：

```bash
TGSOPD_ZMQ_DRAFT_DIRECT_WORKER=1
# 或 CLI:
--tgsopd-zmq-draft-direct-worker
```

实现语义：

- 只作用于 legacy-ZMQ outer-http student draft `/generate` path。
- 默认仍走 rollout router `/generate`。
- 开启后从 router discovery worker URLs：
  - slime / legacy router：`/list_workers`
  - new router：`/workers`
- 通过 `select_sticky_worker_url(worker_urls, req_id)` 为同一 request 选择稳定 worker，并直接 POST 到 `worker_url + "/generate"`。
- 不修改 payload、headers、`rid`、`sampling_params.custom_params` 或 teacher verifier contract。
- discovery 失败、worker list 为空或 direct POST 失败时回退 router `/generate`。

新增观测指标：

- `student_route_mode`
- `student_direct_worker_enabled`
- `student_direct_worker_chunks`
- `student_router_chunks`
- `student_router_fallback_chunks`
- `student_direct_worker_discovery_attempts`
- `student_direct_worker_discovery_errors`
- `student_direct_worker_empty_discovery`
- `student_direct_worker_post_errors`
- `student_direct_worker_fallback_posts`
- `student_direct_worker_count`

原有关键观测指标仍需同时关注：

- `student_http_ms_per_chunk`
- `student_http_ms_max`
- `student_coalescer_queue_ms_sum`
- `student_coalescer_flush_size_max`
- `accepted_tokens_per_student_http_call`
- `tok_per_s`
- timeout / abort / fallback 数量

成败判断：

- 若 direct worker 明显降低 `student_http_ms_per_chunk` 或 tail max，再补 worker health fallback、URL refresh 和 PD/elastic guard。
- 若收益不明显，瓶颈更可能在 SGLang generate admission/JSON/logprob parsing/continuous batching，而不是 router 一跳。

## 阶段五：streaming rollout / partial batch train 评估

结论：本轮不实现真正 partial batch train 主路径。Relax 已经有部分 streaming 基础，但训练 step 仍以 `train_{rollout_id}` partition 为边界；直接拆 barrier 会引入 policy staleness 和 on-policy 语义风险。

当前 barrier：

- `Rollout._async_run()` 每步 await `rollout_manager.generate(rollout_id=local_step)` 完整结束后才推进 step。
- `generate_rollout_async()` 内部会边生成边 background transfer，但函数末尾仍 `await asyncio.gather(*transfer_tasks)`。
- TransferQueue partition 是 step 级：`train_{rollout_id}`。
- actor_fwd/reference/actor train 都以同一个 `train_{rollout_id}` 消费。
- fully_async 权重更新仍在 step 末尾，rollout 侧通过 production/consumption status 控制 pause/update。

可行路线：

1. **方案 A：partial rollout feed，step train 不变**
   - 利用现有 background transfer，让 actor_fwd/reference/advantage/actor train 更早开始消费。
   - 不改 partition schema，不改 step 末权重同步。
   - 风险最低，适合作为验证当前 streaming 基础是否已生效的实验。

2. **方案 B：step 内 sub-batch train，权重仍 step 末同步**
   - actor 在 `train_{rollout_id}` 内按 substep 消费和训练。
   - 不让 rollout engine 在同一 rollout_id 中途切权重。
   - 需要确认 Megatron train loop、advantage/group completeness、metrics 是否支持。

3. **方案 C：真正 partial batch train**
   - 需要新增 `partial_batch_id`、`policy_version`、per-partial consumption/clear、weight update guard。
   - 会改 controller、rollout、TransferQueue、actor_fwd/reference/advantage/actor 多层语义。
   - 不适合作为本轮实现。

主要风险：

- 同一 partition 混合不同 rollout policy version。
- `true_on_policy_mode` 的条件会被 partial batch 破坏。
- `partial_rollout` 在现有参数校验中已被标注为 partial off-policy 行为。
- TGSOPD 叠加 teacher/draft/verify 后，student rollout policy、teacher log_probs、old log_probs 和训练 batch 对齐要求更高。

建议下一步：先验证现有 `generate_rollout_async()` partial transfer 是否能让下游更早消费；若要改代码，只做方案 B 的 gated 原型，不做方案 C。

## Benchmark 结论（2026-06-21）

### triton + coalescer single

`single` coalescer 在 benchmark 中验证为调度/instrumentation 能力，而不是性能优化：

- `coalesce_batch_avg=1.00`。
- `physical_http_calls == outer_student_http_calls`。
- queue wait 会增加 tail latency。

因此不继续做 coalescer 参数 sweep；如果要减少 request lifecycle，需要 true batched `/generate` 或更低开销 transport。

### triton + direct worker / router bypass

有效 benchmark：

```bash
SMOKE=1 \
TGSOPD_SMOKE_PROFILE=benchmark \
SGLANG_ATTENTION_BACKEND=triton \
TGSOPD_ZMQ_DRAFT_DIRECT_WORKER=1 \
MAX_RESP_LENGTH=4096 \
MINI_BATCH_SIZE=24 \
GLOBAL_BATCH_SIZE=24 \
N_SAMPLES_PER_PROMPT=1 \
NUM_ROLLOUT=2 \
bash examples/tgsopd/start_all.sh
```

验证结果：

- Ray job succeeded。
- 启动参数确认 `tgsopd_zmq_draft_direct_worker=True`。
- `student_route=direct_worker`。
- `direct_worker_count=3`。
- `router_fallback_chunks=0`。
- `direct_discovery_errors=0`。
- `direct_post_errors=0`。
- `direct_fallback_posts=0`。

4096 response samples 的观测：

- `student_http_ms_per_chunk` 平均约 `347.99ms`，范围 `258.34ms` 到 `432.65ms`。
- `student_http_ms_max` 平均约 `5313.38ms`，但 step 1 warm path 已降到 `626.92ms` 到 `1317.55ms`，明显低于 step 0 的约 `10.4s` cold/tail max。
- `tok_per_s` 平均约 `73.77`，范围 `62.56` 到 `87.06`。
- step 1 `perf/step_time=81.03s`，rollout generation 约 `68s`。

同 profile router baseline（关闭 `TGSOPD_ZMQ_DRAFT_DIRECT_WORKER`）也已完成：

- Router baseline Ray job succeeded。
- `tgsopd_zmq_draft_direct_worker=False`。
- `student_route=router`。
- `router_chunks > 0`，`direct_chunks=0`。

对比结论：

| 指标 | direct worker | router baseline | 结论 |
| --- | ---: | ---: | --- |
| step 1 `perf/step_time` | `81.03s` | `93.14s` | direct worker 快约 `12.1s`，约 `13%` |
| 平均 step time | `153.37s` | `158.54s` | direct worker 更快 |
| `student_http_ms_per_chunk` 平均 | `347.99ms` | `379.15ms` | 降低约 `8.2%` |
| `student_http_ms_max` 平均 | `5313.38ms` | `6125.14ms` | 降低约 `13.3%` |
| `tok_per_s` 平均 | `73.77` | `69.84` | 提升约 `5.6%` |
| step 1 train wait | `69.62s` | `81.78s` | 快约 `12.2s` |

结论：direct worker probe 已证明 correctness、route 稳定性和性能收益；在同 profile 长 response / 大 batch 下，direct worker / router bypass 比 router/fixed draft32 baseline 更快。它是当前阶段四最有效的低侵入 transport 优化。

## 下一步推荐顺序

1. 保留 direct worker 为默认关闭的 opt-in；如后续多次同 profile benchmark 仍稳定收益，再考虑在特定 benchmark profile 中默认打开。
2. 若继续增强 direct worker，优先补 worker health refresh、PD/elastic guard 和 worker list refresh。
3. teacher pipeline verify 仅先做 channel `submit/wait` 等价重构，不启用 optimistic prefetch。
4. streaming rollout 先做现有 partial transfer 观测，不拆 `train_{rollout_id}` barrier。
