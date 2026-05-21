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

## 启动顺序（3 个进程）

### Terminal 1：启动 TGSOPD 协调器（ZMQ ROUTER）

```bash
cd /root/Relax
/usr/bin/python3 examples/tgsopd/start_coordinator.py \
    --endpoint ipc:///tmp/tgsopd.sock
# 启动后会前台打印 stats（paired_steps / aborts / active_requests），方便观察
# 跨节点用 tcp://0.0.0.0:5555
```

### Terminal 2：启动教师 SGLang server

```bash
# 关键 flag: --enable-custom-logit-processor
# 关键 env: TGSOPD_COORD_ENDPOINT + TGSOPD_ROLE=teacher
TGSOPD_COORD_ENDPOINT=ipc:///tmp/tgsopd.sock \
TGSOPD_ROLE=teacher \
/usr/bin/python3 -m sglang.launch_server \
    --model-path /root/Qwen3-4B \
    --enable-custom-logit-processor \
    --tp-size 2 \
    --port 30010 \
    --mem-fraction-static 0.6
```

> 教师 SGLang server 启动后，其 sampler 子进程内的 `TGSOPDTeacherLogitProcessor`
> 实例会通过 env var `TGSOPD_COORD_ENDPOINT` 找到协调器并建立 ZMQ DEALER 连接。

### Terminal 3：启动 Relax 训练

```bash
cd /root/Relax
bash examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
# 脚本会自动 fork Terminal 1+2（如未启动）+ 启动训练
# 训练日志：qwen3-1.7B-tgsopd-<时间戳>.log
```

> 学生 SGLang server 由 Relax 自动启动（rollout pool），通过
> [`relax/backends/sglang/sglang_engine.py`](../../relax/backends/sglang/sglang_engine.py)
> 的 TGSOPD hook 自动加 `--enable-custom-logit-processor` flag + 注入相同的
> `TGSOPD_COORD_ENDPOINT` env。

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
| 教师 SGLang server 启动 | 用户脚本独立启 | 同（加 `--enable-custom-logit-processor` flag）| 100% |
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

调试：在 Terminal 1 看协调器 log，应该看到 `HELLO from <identity> role=student/teacher` 两次。

### 2. `paired_steps` 增长但 `val-acc` 不变

可能是 `extract_teacher_data_to_sample` 没拿到 `input_token_logprobs`，触发 fallback。
看 `sample.metadata['tgsopd_teacher_fallback']`，或者训练日志里 `[TGSOPD][fanout] teacher data fallback: ...` warning。

### 3. 训练慢 / `wait_prev_gen` 高

教师 forward 太慢（教师模型太大 / TP 太小）。增大 `TEACHER_TP` 或减小教师模型。
fanout 并发本身基本不增加学生 rollout 耗时（asyncio.gather）。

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
