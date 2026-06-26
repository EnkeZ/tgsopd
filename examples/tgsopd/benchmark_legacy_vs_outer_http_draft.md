# TGSOPD benchmark：legacy ZMQ strict vs outer-http draft32

本文记录四卡拓扑下 `legacy ZMQ strict per-token` 与当前推荐 `outer-http draft32` fast path 的 benchmark 对比。

## 结论

默认 SGLang + `legacy-zmq` outer-http draft32 + sticky routing 是当前四卡拓扑下的 TGSOPD fast path。下表 fast path 结果使用 benchmark preset 显式启用 lifecycle fast path；正式训练默认不启用这些 lifecycle opt-ins，以稳定优先。相比 legacy strict per-token，当前观测到约 `5.67×`～`5.88×` step-time 加速。

| Mode                        | Step time excl. step0 | Train wait excl. step0 | Tail-4 step time | Tail-4 train wait |
| --------------------------- | --------------------: | ---------------------: | ---------------: | ----------------: |
| legacy ZMQ strict per-token |            `109.151s` |              `95.963s` |       `110.131s` |         `96.846s` |
| outer-http draft32          |             `19.263s` |              `10.593s` |        `18.730s` |         `10.191s` |

Speedup：

- excluding step0：`109.151 / 19.263 ≈ 5.67×`
- tail-4：`110.131 / 18.730 ≈ 5.88×`

## Benchmark topology

默认 benchmark 对齐 tokenizer-compatible 的 Qwen 组合：student=`/hpc_stor01/models/Qwen/Qwen3-1.7B`，teacher=`/hpc_stor01/models/Qwen/Qwen3-4B`。

`TGSOPD_SMOKE_PROFILE=benchmark` 对应四卡拓扑：

```bash
NUM_GPUS=4
STUDENT_GPUS=3
TEACHER_GPU_ID=3
MINI_BATCH_SIZE=6
GLOBAL_BATCH_SIZE=6
N_SAMPLES_PER_PROMPT=1
MAX_RESP_LENGTH=256
NUM_ROLLOUT=6
```

该拓扑用于对比 legacy strict 与 outer-http draft32；`benchmark` preset 会启用 outer-http draft32、sticky routing，并显式启用三项 lifecycle fast path，以便复现历史速度对比。正式 `train` profile 不默认启用 lifecycle fast path。

## Baseline：legacy ZMQ strict per-token

Ray job：`raysubmit_NcupDHnDFSYuMsKL`

关键配置：

```bash
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B
TGSOPD_MODE=legacy-zmq
TGSOPD_ZMQ_DRAFT_VERIFY=0
TGSOPD_SMOKE_PROFILE=benchmark
```

结果：

- excluding step0 average：
  - `step_time=109.151s`
  - `train_wait=95.963s`
- tail-4 average：
  - `step_time=110.131s`
  - `train_wait=96.846s`

观测现象：

- 多次出现 `batch_exchange timeout after 10000ms`。
- 存在 forced EOS、teacher drain timeout 和 abort。
- 该路径保留为 correctness/compatibility baseline，但不是当前性能主线。

## Fast path：outer-http draft32

Ray job：`raysubmit_d5Qs1dVn6vRLNwvT`

关键配置：

```bash
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B
TGSOPD_MODE=legacy-zmq
TGSOPD_ZMQ_DRAFT_VERIFY=1
TGSOPD_ZMQ_DRAFT_MODE=outer-http
TGSOPD_ZMQ_DRAFT_LEN=32
TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=1
SGLANG_ROUTER_POLICY=consistent_hashing
# benchmark lifecycle fast path（正式训练默认不启用）
TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY=0
TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY=1
TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY=0
TGSOPD_SMOKE_PROFILE=benchmark
```

结果：

- excluding step0 average：
  - `step_time=19.263s`
  - `train_wait=10.593s`
- tail-4 average：
  - `step_time=18.730s`
  - `train_wait=10.191s`

Draft tail-4 指标：

- `accept_ratio=0.624`
- `chunks=13.750`
- `outer_student_http_calls=13.750`
- `sticky_header_chunks=13.750`
- `teacher_ids_only_requested=0`
- `teacher_fallback_input_top_logprobs_present=13.750`
- `tok_per_s=43.538`

## Interpretation

- `outer-http draft32` 仍属于 `legacy-zmq` 拓扑，不依赖 native actor-local student engine。
- 该路径通过 chunked student draft + teacher forced replay/top-K verify 减少 per-token ZMQ 往返，同时使用 `consistent_hashing` 提升 student draft chunk 的 sticky routing 稳定性。
- outer-http draft path 默认使用保守 stateful adaptive draft length，初始值为 draft32，默认边界为 24–48；如需复现固定 draft32，可设置 `TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32`。
- 当前推荐默认禁用 ids-only forced replay fast path：`TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=1`。本次 fast path 指标来自完整 `input_top_logprobs` fallback 语义。
- legacy strict per-token 应继续保留用于语义对照和兼容性验证，但四卡 benchmark 中明显不健康，不应作为性能主线。

## Recommended command shape

```bash
TGSOPD_RUN_PROFILE=benchmark \
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=1 \
NUM_ROLLOUT=8 \
bash examples/tgsopd/start_all.sh
```
