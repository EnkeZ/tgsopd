# TGSOPD (Teacher Guided Sample On-Policy Distillation)

> 学生 rollout 在每一步采样时，必须从教师在相同 prefix 下的 top-K 候选 token 中根据自己的 logits 进行采样，从而同时获得：
> - 教师信号的可靠性（学生不能采到教师认为概率极低的 token）
> - 学生自主探索性（top-K 内仍按学生分布采样）
> - 教师 rollout 节点的资源利用率（教师与学生 step-by-step 同步推进，KV cache 始终热）

## 与普通 OPD（事后教师打分）的本质差异

| 维度 | OPD-sglang（事后）| **TGSOPD-sglang（同步）** |
|---|---|---|
| 教师介入时机 | 学生完整 rollout 后，HTTP 发请求让教师"打分" | **每个 decode step 前**，教师 top-K mask 学生采样 logits |
| 学生采样空间 | 全 vocab（自由） | **教师 top-K 内**（mode-covering 强制约束） |
| 教师 KV cache 命中率 | 0%（每次从头 forward） | **接近 100%**（教师与学生 step-by-step 同步推进） |
| 适用场景 | 通用蒸馏 | **解决 on-policy 分布偏置过拟合**，长 response 末端不漂移 |

机制图见 [`/loukang_data/opd/OPD/RELAX_TGSOPD_DESIGN.md`](../../../opd/OPD/RELAX_TGSOPD_DESIGN.md) §2.1。

---

## TGSOPD modes

`TGSOPD_MODE=legacy-zmq` is the default. It uses the existing ZMQ coordinator, student/teacher custom logit processors, and teacher fanout request.

`TGSOPD_MODE=native-sglang` is the experimental native SGLang path. It requires `/workspace/sglang-tgsopd` and sets `PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH`. This mode skips the legacy coordinator and teacher fanout startup. During early development it may fail with a clear native-support error; it must not silently fall back to legacy behavior.

### Native SGLang Engine paired decode route (M4)

`TGSOPD_MODE=native-sglang` currently targets the strict paired-decode mainline. The smoke path uses the reusable SGLang Engine paired decode API from `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py` through Relax's custom generation hook:

```text
relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd
```

This path keeps the strict invariant: every accepted student token is sampled under the teacher top-K for the same prefix. It uses Triton/PyTorch backends first to avoid FlashInfer environment issues:

```text
attention_backend=triton
sampling_backend=pytorch
moe_runner_backend=triton
fp8_gemm_runner_backend=triton
```

For large-teacher/small-student settings, teacher decode can still be the bottleneck. The future optimization direction is speculative/MTP-style TGSOPD: student drafts multiple tokens, teacher verifies a chunk, and only the accepted prefix is kept. That is not the current M4 implementation target.

#### Native student draft-replay mode (experimental)

`TGSOPD_MODE=native-sglang` also supports `TGSOPD_NATIVE_DECODE_MODE=student-draft-replay`. In this mode the student acts as the draft model: it generates a short candidate chunk, the teacher scores `prefix + draft` in one forced-replay prefill/logprob request, and the runner accepts the longest prefix whose tokens are in the teacher top-K. If the first rejected token appears, the rejected suffix is discarded and one strict TGSOPD recovery token is sampled from the teacher top-K.

Example:

```bash
SMOKE=1 \
TGSOPD_MODE=native-sglang \
TGSOPD_NATIVE_DECODE_MODE=student-draft-replay \
TGSOPD_NATIVE_STUDENT_DRAFT_LEN=4 \
bash examples/tgsopd/start_all.sh
```

This mode is intended to reduce teacher verification overhead for large teachers by replacing multiple teacher decode calls with one teacher prefill/scoring call per draft chunk.

Smoke examples:

```bash
SMOKE=1 TGSOPD_MODE=legacy-zmq bash examples/tgsopd/start_all.sh
SMOKE=1 TGSOPD_MODE=native-sglang bash examples/tgsopd/start_all.sh
```

Verify the active SGLang import path:

```bash
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python - <<'PY'
import sglang
print(sglang.__file__)
print(getattr(sglang, '__version__', None))
PY
```

---

## 🚀 推荐用法：一行命令启动（默认）

```bash
cd /root/Relax
bash examples/tgsopd/start_all.sh
```

**就这么简单。** [`start_all.sh`](start_all.sh) 会：
1. 检查模型 / 数据集路径是否存在（缺啥提示啥）
2. 显示后台日志位置
3. 调用 [`run-qwen3-1p7B-tgsopd-sglang.sh`](run-qwen3-1p7B-tgsopd-sglang.sh)，它会**自动后台启动**协调器 + 教师 SGLang server，不用手动开多个 Terminal。

### 自定义模型路径

默认模型/数据都在 `/root` 下（容器镜像约定）。如果路径不一样，用环境变量覆盖：

```bash
MODEL_DIR=/loukang_data/opd/checkpoints \
TEACHER_MODEL=/loukang_data/opd/checkpoints/lllyx/Qwen3-4B-Base-GRPO \
STUDENT_MODEL=/loukang_data/opd/checkpoints/lllyx/Qwen3-1.7B-SFT \
PROMPT_SET=/loukang_data/datasets/dapo-math-17k.jsonl \
    bash examples/tgsopd/start_all.sh
```

### 后台日志位置

| 进程 | 日志路径 |
|---|---|
| TGSOPD 协调器 | `/tmp/tgsopd_coord_<时间戳>.log` |
| 教师 SGLang server | `/tmp/tgsopd_teacher_<时间戳>.log` |
| Relax 训练 | `qwen3-1.7B-tgsopd-<时间戳>.log`（前台输出 + tee） |

实时观察：
```bash
tail -f /tmp/tgsopd_coord_*.log    # 协调器：每 5 秒打 paired_steps / aborts / active_requests
tail -f /tmp/tgsopd_teacher_*.log  # 教师 SGLang server 启动 + 处理请求日志
```

### 关键环境变量（可选覆盖）

```bash
# 教师 SGLang 配置
TEACHER_MODEL=/path/to/teacher TEACHER_PORT=30010 TEACHER_TP=2 \
    bash examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh

# 协调器 endpoint
TGSOPD_COORD_ENDPOINT=tcp://0.0.0.0:5555 \
    bash examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

---

## 🛠️ 调试模式：手动外部启动协调器 / 教师（可选）

> ⚠️ **如果你只是想跑训练，请走"推荐用法"，不要看这一节。**
>
> 这一节只适用于"我想前台看协调器实时配对日志 / 我要调试某个 SGLang 异常"等开发场景。

### 问题背景

[`scripts/entrypoint/local.sh:44-53`](../../scripts/entrypoint/local.sh:44-53) 在 source 时会无差别清理所有 ray / python / sglang 进程：

```bash
pkill -9 sglang
ray stop --force
pkill -9 ray
pkill -9 python
```

→ 如果你在 Terminal 1+2 手动启了协调器 / 教师 SGLang，再在 Terminal 3 跑训练脚本，**这两个会被 kill 掉、ray 会被重启**。

### 解决方案：`KEEP_EXTERNAL_PROCESSES=1`

设置这个环境变量，跳过 `local.sh` 的清理与 ray 启动：

**Terminal 1（前台跑协调器）**：
```bash
cd /root/Relax
/usr/bin/python3 examples/tgsopd/start_coordinator.py \
    --endpoint ipc:///tmp/tgsopd.sock
```

**Terminal 2（前台跑教师 SGLang server）**：
```bash
TGSOPD_COORD_ENDPOINT=ipc:///tmp/tgsopd.sock \
TGSOPD_ROLE=teacher \
/usr/bin/python3 -m sglang.launch_server \
    --model-path /root/Qwen3-4B \
    --enable-custom-logit-processor \
    --tp-size 2 \
    --port 30010 \
    --mem-fraction-static 0.6
```

**Terminal 3（必须自己先启 ray，然后跑训练）**：
```bash
ray start --head --num-gpus 8 --disable-usage-stats \
    --dashboard-host=0.0.0.0 --dashboard-port=8265

cd /root/Relax
KEEP_EXTERNAL_PROCESSES=1 \
SKIP_AUTO_COORDINATOR=1 \
SKIP_AUTO_TEACHER=1 \
TGSOPD_COORD_ENDPOINT=ipc:///tmp/tgsopd.sock \
TEACHER_PORT=30010 \
    bash examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

> `KEEP_EXTERNAL_PROCESSES=1` 会让训练脚本跳过 source `local.sh`（不 pkill、不重启 ray）；
> `SKIP_AUTO_COORDINATOR=1` / `SKIP_AUTO_TEACHER=1` 防止脚本再次后台启动（避免重复）。

---

## 关键参数说明

| 参数 | 说明 |
|---|---|
| `--use-tgsopd` | 总开关 |
| `--tgsopd-top-k 32` | 教师 top-K 候选集大小（学生采样空间） |
| `--tgsopd-coord-endpoint` | ZMQ ROUTER endpoint（教师/学生/协调器三方一致） |
| `--tgsopd-teacher-router-url` | 教师 SGLang router base URL |
| `--tgsopd-teacher-temperature 1.0` | 教师 logits 温度（影响 top-K 划分） |
| `--tgsopd-step-timeout-ms 30000` | 单步同步超时（兜底为强制 EOS） |
| `--opd-kl-coef 1.0` | **复用 OPD KL loss**：教师 logprob 写到 `sample.teacher_log_probs` 后由 `apply_opd_kl_to_advantages` 算 KL |
| `--opd-log-prob-top-k 32` | 应与 `--tgsopd-top-k` 一致 |

---

## 监控指标

启动后看几个关键指标：

| 指标 | 健康范围 | 异常对策 |
|---|---|---|
| `tgsopd_coord/paired_steps` | 累计单调上升 | 不增 → 协调器死锁 / endpoint 错 |
| `tgsopd_coord/aborts` | 应 ≈ 已完成 request 数 | 远超 paired_steps → 教师 hang，加 GPU/TP |
| `tgsopd_coord/active_requests` | 稳态 ≈ batch_size | 持续走高 → 教师跟不上 |
| `actor/entropy` | 缓慢下降 | 断崖式下跌 → 学生 collapse |
| `val-topk/overlap_ratio` | 应 → 1.0 | 长期偏低 → 教师/学生 tokenizer 不一致 |
| `critic/rewards/mean` | 缓慢下降到平稳 | 持续涨且 val-acc 下降 → 过拟合 |

详细解读见 [`TGSOPD_METRICS.md`](../../../opd/OPD/TGSOPD_METRICS.md)。

---

## 与现有 OPD-sglang 的代码复用关系

| 模块 | OPD-sglang | TGSOPD-sglang | 复用程度 |
|---|---|---|---|
| 教师 SGLang server 启动 | 训练脚本内 `nohup` 启 | 同（脚本内 auto-launch） | 100% |
| 学生 SGLang server 启动 | Relax 自动 | 同（加 LP hook）| 改 1 行 |
| 教师 logprob 拿取 | 学生 rollout 完后 HTTP fetch | **fanout 并发拿** | 改 1 处 generate |
| `teacher_log_probs` 字段 | `sample.teacher_log_probs` | 同（fanout 自动写入） | 100% |
| OPD KL loss | `apply_opd_kl_to_advantages` | **直接复用** | 100% |

---

## 调试技巧

### 1. 协调器无 stats 变化（paired_steps 不增）

可能原因：
- env var `TGSOPD_COORD_ENDPOINT` 没传到 SGLang 子进程
- 教师 server 启动时漏了 `--enable-custom-logit-processor`
- 学生 / 教师 endpoint 不一致

调试：
```bash
tail -f /tmp/tgsopd_coord_*.log
# 应该看到 "HELLO from <identity> role=student" 和 "role=teacher" 两次
# 5 秒一次的 stats 行里 workers 字段应该有 stu_* 和 tch_* 两类 entry
```

### 2. `paired_steps` 增长但 `val-acc` 不变

可能是 `extract_teacher_data_to_sample` 没拿到 `input_token_logprobs`，触发 fallback。
看 `sample.metadata['tgsopd_teacher_fallback']`，或者训练日志里 `[TGSOPD][fanout] teacher data fallback: ...` warning。

### 3. 训练慢 / `wait_prev_gen` 高

教师 forward 太慢（教师模型太大 / TP 太小）。增大 `TEACHER_TP` 或减小教师模型。
fanout 并发本身基本不增加学生 rollout 耗时（asyncio.gather）。

### 4. 重跑前清理残留进程

```bash
pkill -9 -f start_coordinator.py
pkill -9 -f "sglang.launch_server.*30010"
ray stop --force
```

---

## 实施进度（Step 1-5）

| Step | 内容 | 状态 |
|---|---|---|
| 1 | 协调器 + 通信通道（[`relax/algorithms/tgsopd/coordinator.py`](../../relax/algorithms/tgsopd/coordinator.py)，[`channel.py`](../../relax/algorithms/tgsopd/channel.py)） | ✅ |
| 2 | 学生 / 教师 SGLang `CustomLogitProcessor`（[`student_logit_processor.py`](../../relax/algorithms/tgsopd/student_logit_processor.py)，[`teacher_logit_processor.py`](../../relax/algorithms/tgsopd/teacher_logit_processor.py)） | ✅ |
| 3 | SGLang server 启动 hook + 学生 Rollout payload 注入（[`sglang_integration.py`](../../relax/algorithms/tgsopd/sglang_integration.py)） | ✅ |
| 4 | 教师 fanout 集成（[`teacher_fanout.py`](../../relax/algorithms/tgsopd/teacher_fanout.py)） | ✅ |
| 5 | 端到端启动脚本 + KL loss 复用（本目录） | ✅ |
| 4.5 | 托管式 TeacherRollout component（可选优化） | TODO |
| 6 | 监控指标完善 + 调参 | TODO |
