# TGSOPD（Teacher Guided Sample On-Policy Distillation）

> 学生 rollout 在每一步采样时，只能从教师在相同 prefix 下的 top-K 候选 token 中按学生 logits 采样，从而同时保留教师约束和学生探索。

## 当前默认正式训练

直接执行 `bash examples/tgsopd/start_all.sh` 时，默认正式训练使用当前已验证最快的 `tail-aware two_speed colocate（当前最快正式训练主线）`：

- `legacy-zmq + outer-http draft/verify`
- `TGSOPD_ZMQ_DRAFT_LEN=32`，adaptive 边界保留 `24..48`
- risk attribution 默认开启，risk scheduler 默认为 `two_speed`
- tail-aware scheduler 默认开启
- 4 卡 colocate：训练 GPU 0..2，teacher GPU 3
- native chunk paired 不是默认正式训练，只能通过 benchmark preset 显式 opt-in

启动脚本会在 teacher 启动前校验训练 GPU 与 teacher GPU 是否冲突；teacher SGLang 或 verifier 失败时会通过 fail-fast / watcher 尽快终止训练，避免长时间卡住。

## 与普通 OPD 的区别

| 维度          | OPD-sglang（事后）                | TGSOPD-sglang（同步）                             |
| ------------- | --------------------------------- | ------------------------------------------------- |
| 教师介入时机  | 学生完整 rollout 后，请求教师打分 | 学生 decode 过程中由教师 top-K 约束采样           |
| 学生采样空间  | 全 vocab                          | 教师 top-K 内                                     |
| 教师 KV cache | 每次请求通常从头 forward          | 与学生同步推进，cache 保持热                      |
| 适用场景      | 通用蒸馏                          | 降低 on-policy 分布偏置，避免长 response 末端漂移 |

## 当前保留的两条路径

本目录只保留 `TGSOPD_MODE=legacy-zmq`。历史实验路径已经移除或不再作为主线维护。

### 1. strict per-token（兼容主线）

默认路径使用 ZMQ coordinator、student/teacher custom logit processor 和 teacher fanout：

```bash
SMOKE=1 \
TGSOPD_MODE=legacy-zmq \
TGSOPD_ZMQ_DRAFT_VERIFY=0 \
bash examples/tgsopd/start_all.sh
```

该路径在每个 decode step 进行一次学生 token / 教师 top-K 配对，语义最直接，适合作为 correctness baseline。

### 2. outer-http draft/verify（risk/tail-aware two_speed 的底层 fast path）

该路径仍运行在 `legacy-zmq` 拓扑上，但把学生侧 per-token 交换改为 chunked draft/verify：学生通过 rollout SGLang router 的 `/generate` 生成 draft chunk，teacher verifier sidecar 对 chunk 做 forced replay/top-K 验证，失败时截断 Python token list，并用新 prefix 发起下一次 chunk 请求。它是 risk-aware / tail-aware two_speed 的底层 fast path；当前最快正式训练会在此基础上叠加 risk attribution、`two_speed` scheduler、tail-aware scheduler，并采用 4 卡 colocate 拓扑。

推荐配置：

```bash
TGSOPD_RUN_PROFILE=train \
TGSOPD_MODE=legacy-zmq \
TGSOPD_ZMQ_DRAFT_VERIFY=1 \
TGSOPD_ZMQ_DRAFT_MODE=outer-http \
TGSOPD_ZMQ_DRAFT_LEN=32 \
SGLANG_ROUTER_POLICY=consistent_hashing \
bash examples/tgsopd/start_all.sh
```

正式训练默认稳定优先：不默认跳过 `wake_up` 阶段 `clear_memory()`，也不默认把 process group destroy 后等待时间压到 0。三项 lifecycle fast path 只建议在 benchmark / 压测中显式启用。

关键点：

- `TGSOPD_ZMQ_DRAFT_MODE` 只支持 `outer-http`。
- `SGLANG_ROUTER_POLICY=consistent_hashing` 用于提升 chunk 请求 sticky routing 命中率。
- `TGSOPD_ZMQ_DRAFT_LEN=32` 是初始 draft 长度；默认启用保守 stateful adaptive 控制器，边界为 `TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=24`、`TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=48`、`TGSOPD_ZMQ_DRAFT_ADAPTIVE_STEP=4`。如需复现固定 draft32，可设置 `TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32`。
- teacher verifier sidecar 由启动脚本自动拉起；重新启动前会清理 stale verifier，避免旧 verifier 抢 draft pull 导致 step0 timeout。

## 最近正式训练速度对比

以下为近期同一 4 卡正式训练拓扑下的 step0 对照：student=Qwen3-1.7B，teacher=Qwen3-4B，max response 2048；actor/student/rollout 使用 GPU 0..2，teacher 使用 GPU 3。不同日志的硬件/后台状态可能带来小幅波动，因此表中数字用于模式排序和量级参考。

| 模式 | 用途 | step0 rollout | step0 rollout→actor | 结论 |
| --- | --- | ---: | ---: | --- |
| strict per-token | correctness baseline | 约 200 min/step 量级 | - | 语义最直接，但长 response 正式训练太慢，不作为性能默认 |
| fixed/adaptive draft32 | draft/verify 基础 fast path | 明显快于 strict | - | 是 risk/tail-aware 的底层 chunked draft/verify 路径 |
| risk-aware two_speed colocate | 长 response fast path 对照 | 约 967s | 约 1080s | 稳定可用 |
| tail-aware two_speed colocate | 当前最快正式训练主线 | 约 871–879s | 约 979–988s | 当前默认；比 risk-aware rollout 快约 9% |

四卡 benchmark 对比见 [legacy ZMQ strict vs outer-http draft32](benchmark_legacy_vs_outer_http_draft.md)。benchmark 默认使用 tokenizer-compatible 的 Qwen3-1.7B student + Qwen3-4B teacher，并保留 `legacy ZMQ strict per-token` 与 `outer-http draft32` 两条对照路径。历史结果中，默认 SGLang + outer-http draft32 + sticky routing 在 benchmark lifecycle fast path 下，相比 legacy strict per-token 约 `5.67×`～`5.88×` 更快。

## 一键启动

```bash
cd /workspace/Relax
bash examples/tgsopd/start_all.sh
```

常用模式命令：

```bash
# 默认最快正式训练：tail-aware two_speed colocate（训练 GPU 0..2，teacher GPU 3）
bash examples/tgsopd/start_all.sh

# strict per-token baseline（correctness / 对照，不是性能主线）
TGSOPD_ZMQ_DRAFT_VERIFY=0 bash examples/tgsopd/start_all.sh

# fixed draft32 对照
TGSOPD_ZMQ_DRAFT_ADAPTIVE_MIN_LEN=32 TGSOPD_ZMQ_DRAFT_ADAPTIVE_MAX_LEN=32 bash examples/tgsopd/start_all.sh

# risk-aware two_speed（关闭 tail-aware）
TGSOPD_ZMQ_DRAFT_TAIL_AWARE=0 bash examples/tgsopd/start_all.sh

# tail-aware two_speed（显式写法，等价默认）
TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 bash examples/tgsopd/start_all.sh

# no-colocate fallback：rollout/student 2 卡 + actor 1 卡 + teacher 1 卡
TGSOPD_NO_COLOCATE=1 STUDENT_GPUS=2 ACTOR_GPUS=1 ROLLOUT_GPUS=2 bash examples/tgsopd/start_all.sh

# benchmark tail-aware 对照
TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh

# native chunk paired 显式 opt-in（不是默认正式训练）
TGSOPD_RUN_PROFILE=benchmark TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh
```

常用 profile：

```bash
# 极速冒烟：1+1 卡，小 batch，跳过 eval
TGSOPD_RUN_PROFILE=smoke bash examples/tgsopd/start_all.sh

# 四卡 benchmark：3 学生 + 1 教师，outer-http draft32，默认 6 step，可覆盖 NUM_ROLLOUT
TGSOPD_RUN_PROFILE=benchmark NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh

# 四卡 native chunk paired fast benchmark：teacher session + ids-only，student session 默认关闭
TGSOPD_RUN_PROFILE=benchmark TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh

# 四卡 strict per-token benchmark：同一 Qwen3-1.7B / Qwen3-4B 模型组合下的 legacy 对照
TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_VERIFY=0 NUM_ROLLOUT=8 bash examples/tgsopd/start_all.sh

# 四卡正式训练：tail-aware two_speed colocate，actor/student/rollout 共用训练 GPU 0..2，teacher GPU 3
bash examples/tgsopd/start_all.sh

# 如需显式写出 profile，也等价于默认正式训练
TGSOPD_RUN_PROFILE=train bash examples/tgsopd/start_all.sh

# 正式训练使用 flashinfer（要求用户目录/镜像内 flashinfer 三件套版本对齐）
SGLANG_ATTENTION_BACKEND=flashinfer bash examples/tgsopd/start_all.sh

# strict per-token baseline（只用于 correctness / 对照，不是性能主线）
TGSOPD_RUN_PROFILE=benchmark TGSOPD_ZMQ_DRAFT_VERIFY=0 bash examples/tgsopd/start_all.sh
```

`TGSOPD_RUN_PROFILE=train` 默认使用当前最快正式训练主线：`tail-aware two_speed colocate`，底层仍是 `legacy-zmq` + `outer-http draft/verify` + `consistent_hashing`。`benchmark` preset 默认保留 lifecycle-fast-path benchmark 配置，用于复现历史性能对比；正式训练默认稳定优先，不默认启用三项 lifecycle fast path。

`TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast` 是 benchmark 下的显式 opt-in preset，会在同一四卡拓扑和 lifecycle fast path 上启用 native chunk paired 推荐组合：`TGSOPD_NATIVE_CHUNK_PAIRED=1`、teacher verifier `--teacher-session-mode sglang-native`、ids-only teacher top-K response（`TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0`），并保持 `TGSOPD_NATIVE_CHUNK_STUDENT_SESSION=off`。该 preset 用于复现 teacher session + ids-only 的快速路径，不改变默认 `train` / `benchmark` 行为。

当前 outer-http draft/verify custom generation 只覆盖训练 rollout 路径，依赖训练 sample 的 draft chunk metadata、teacher verifier sidecar 与 ZMQ coordinator 合约；evaluation 侧没有这套 metadata/sidecar contract。因此 fast path profile 默认 `SKIP_ALL_EVAL=1`，不传 `eval-interval` / `eval-prompt-data`，避免误入 eval 后报 `ZMQ draft/verify TGSOPD custom generation does not support evaluation`。如需正式 eval，应先实现 eval fallback 或单独跑非 draft/verify eval。

`start_all.sh` 会完成：

1. 检查模型、数据和 Megatron-LM 路径。
2. 解析 Ray / coordinator / teacher / Serve 端口。
3. 清理上一轮残留 Ray Serve、coordinator、teacher、SGLang 进程。
4. 启动 coordinator、teacher SGLang server，以及训练 job。

常用 smoke：

```bash
TGSOPD_RUN_PROFILE=smoke bash examples/tgsopd/start_all.sh
TGSOPD_RUN_PROFILE=smoke SGLANG_ATTENTION_BACKEND=fa3 bash examples/tgsopd/start_all.sh
TGSOPD_RUN_PROFILE=smoke MAX_RESP_LENGTH=128 bash examples/tgsopd/start_all.sh
```

四卡 backend benchmark 使用 `TGSOPD_RUN_PROFILE=benchmark`；benchmark preset 已内置 Qwen3-1.7B student + Qwen3-4B teacher、outer-http draft32、sticky routing 和 lifecycle fast path。常用时只需覆盖步数和后端：

```bash
TGSOPD_RUN_PROFILE=benchmark \
NUM_ROLLOUT=8 \
SGLANG_ATTENTION_BACKEND=flashinfer \
bash examples/tgsopd/start_all.sh
```

如需复现 native chunk paired 快速路径，使用显式 preset：

```bash
TGSOPD_RUN_PROFILE=benchmark \
TGSOPD_SMOKE_PROFILE=native-chunk-paired-fast \
NUM_ROLLOUT=8 \
bash examples/tgsopd/start_all.sh
```

该 preset 默认启用 teacher `sglang-native` session 与 ids-only teacher top-K response，student native session 仍保持关闭。若当前环境默认 SGLang 不支持 ids-only response，应同时指定 `TEACHER_SGLANG_PYTHONPATH` 指向已带 ids-only patch 的 SGLang Python 树。

`SGLANG_ATTENTION_BACKEND=flashinfer` 会在 smoke preset 中默认设置 `SGLANG_IS_FLASHINFER_AVAILABLE=true` 和 `FLASHINFER_DISABLE_VERSION_CHECK=0`，要求当前 Python 环境的 `flashinfer`、`flashinfer_cubin` 与 `flashinfer_jit_cache` 版本已对齐。若只想跑稳定 baseline，把 backend 改成 `triton` 即可：

```bash
TGSOPD_RUN_PROFILE=benchmark \
NUM_ROLLOUT=8 \
SGLANG_ATTENTION_BACKEND=triton \
bash examples/tgsopd/start_all.sh
```

## 常用环境变量

| 变量                      | 作用                                                       |
| ------------------------- | ---------------------------------------------------------- |
| `STUDENT_MODEL`           | 学生模型路径                                               |
| `TEACHER_MODEL`           | 教师模型路径                                               |
| `PROMPT_SET`              | 训练 prompt 数据                                           |
| `EVAL_PROMPT_SET`         | eval prompt 数据                                           |
| `NUM_GPUS`                | Ray 本地 GPU 总数                                          |
| `STUDENT_GPUS`            | 学生 actor/rollout 使用 GPU 数                             |
| `TEACHER_GPU_ID`          | 教师 SGLang server 使用 GPU                                |
| `TEACHER_PORT`            | 教师 SGLang server 端口                                    |
| `TGSOPD_COORD_PORT`       | coordinator 端口                                           |
| `TGSOPD_COORD_ENDPOINT`   | coordinator advertise endpoint                             |
| `TGSOPD_STEP_TIMEOUT_MS`  | 单步 ZMQ exchange 超时                                     |
| `TGSOPD_ZMQ_DRAFT_VERIFY` | 是否启用 outer-http draft/verify                           |
| `TGSOPD_ZMQ_DRAFT_LEN`    | draft chunk 长度                                           |
| `SGLANG_ROUTER_POLICY`    | SGLang router policy，draft path 推荐 `consistent_hashing` |

示例：

```bash
MODEL_DIR=/hpc_stor01/models/Qwen \
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
PROMPT_SET=/workspace/dapo-math-17k/dapo-math-17k.jsonl \
SMOKE=1 \
bash examples/tgsopd/start_all.sh
```

## 日志

默认日志目录由 `TGSOPD_LOG_DIR` 控制，通常为 `${MODEL_DIR}/logs/tgsopd`。

```bash
tail -f ${TGSOPD_LOG_DIR}/tgsopd_coord_*.log
tail -f ${TGSOPD_LOG_DIR}/tgsopd_teacher_*.log
tail -f ${TGSOPD_LOG_DIR}/qwen3-1p7B-tgsopd-*.log
```

健康信号：

- coordinator 的 `paired_steps` 持续增长。
- `active_requests` 接近当前 rollout batch。
- outer-http draft path 日志中出现 `[TGSOPD][zmq-draft]` summary，且 `sticky_header_chunks` 与 `outer_student_http_calls` 口径一致。
- 不应持续出现 `batch_exchange timeout`、`ABORT` 或 step0 timeout。

## 调试模式：外部启动 coordinator / teacher

如果需要手动调试 helper 进程，可设置：

```bash
KEEP_EXTERNAL_PROCESSES=1 \
SKIP_AUTO_COORDINATOR=1 \
SKIP_AUTO_TEACHER=1 \
bash examples/tgsopd/start_all.sh
```

手动 coordinator 示例：

```bash
/usr/bin/python3 examples/tgsopd/start_coordinator.py \
    --endpoint tcp://0.0.0.0:29555
```

手动 teacher SGLang 示例：

```bash
TGSOPD_COORD_ENDPOINT=tcp://127.0.0.1:29555 \
TGSOPD_ROLE=teacher \
/usr/bin/python3 -m sglang.launch_server \
    --model-path /hpc_stor01/models/Qwen/Qwen3-4B \
    --enable-custom-logit-processor \
    --tp-size 1 \
    --port 30010
```

## Profiling

legacy LP profiling 默认关闭，可按需开启：

```bash
TGSOPD_LEGACY_LP_PROFILE_INTERVAL=100 \
SMOKE=1 TGSOPD_MODE=legacy-zmq bash examples/tgsopd/start_all.sh
```

这会打印：

- `[TGSOPD][student-lp][profile]`：row collection、ZMQ wait、top-K mask 时间。
- `[TGSOPD][teacher-lp][profile]`：teacher `log_softmax/topk/cpu().tolist()`、ZMQ exchange、forced-logit rewrite 时间。

## Lifecycle/offload opt-ins

正式训练默认稳定优先，不默认设置以下三项 lifecycle fast path。也就是说默认会在 `wake_up()` 执行 `clear_memory()`，并沿用 process group destroy 的代码默认等待，降低 Ray actor / NCCL socket 生命周期抖动风险。

如果只是在 benchmark / 压测中复现最快路径，可显式启用：

```bash
TGSOPD_ZMQ_SLEEP_DESTROY_PROCESS_GROUPS_DELAY=0
TGSOPD_ZMQ_SKIP_WAKE_UP_CLEAR_MEMORY=1
TGSOPD_ZMQ_UPDATE_DESTROY_PROCESS_GROUPS_DELAY=0
```

这些 opt-in 只应在 `use_tgsopd && tgsopd_mode == legacy-zmq` 下生效，不改变普通训练默认行为。`delay=0` 表示仍执行 destroy，只跳过额外 post-destroy sleep；不要跳过 update 阶段的 destroy 本身。若正式长 response 训练出现 Ray `ActorUnavailableError`、`Socket closed` 或大量 stale worker RPC，优先确认没有在外部环境中显式设置这三项变量。
