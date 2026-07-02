# TGSOPD README Performance Mainline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make TGSOPD docs and script comments consistently describe the current fastest formal-training path as `tail-aware two_speed colocate`, and add the recent formal-training mode speed comparison.

**Architecture:** This is a documentation/static-test synchronization change. Update `examples/tgsopd/README.md` as the source of user-facing operational guidance, then align shell script comments and static documentation tests so old “outer-http draft32 current performance mainline” wording cannot regress.

**Tech Stack:** Markdown, Bash comments, pytest static file-content tests.

## Global Constraints

- Keep runtime behavior unchanged; only documentation, comments, and static tests should change.
- Current fastest formal-training default must be described as `tail-aware two_speed colocate`.
- `outer-http draft/verify` must be described as the underlying fast path for risk/tail-aware scheduling, not the overall current performance mainline.
- Mention recent formal-training speed comparison: risk-aware colocate step0 rollout about `967s`; tail-aware colocate step0 rollout about `871–879s`; tail-aware improves rollout by about `9%`.
- Keep strict per-token documented as correctness baseline, not performance mainline.
- Do not commit unless the user explicitly asks.

---

### Task 1: Lock README wording with static tests

**Files:**
- Modify: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

**Interfaces:**
- Consumes: current static constants `README`, `START_ALL`, `RUN_SCRIPT`.
- Produces: pytest assertions that fail on stale README or script-comment wording.

- [ ] **Step 1: Add failing README assertions**

Add assertions to `test_readme_documents_formal_train_modes_and_native_chunk_opt_in()`:

```python
assert "tail-aware two_speed colocate（当前最快正式训练主线）" in text
assert "outer-http draft/verify（risk/tail-aware two_speed 的底层 fast path）" in text
assert "outer-http draft32（当前性能主线）" not in text
assert "最近正式训练速度对比" in text
assert "约 967s" in text
assert "约 871–879s" in text
assert "约 9%" in text
```

- [ ] **Step 2: Add script-comment consistency assertions**

Add or extend the existing start/run-script documentation test so it checks:

```python
combined = START_ALL.read_text() + "\n" + RUN_SCRIPT.read_text()
assert "tail-aware two_speed colocate" in combined
assert "outer-http draft32（当前性能主线）" not in combined
```

- [ ] **Step 3: Run targeted test and confirm RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && \
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: FAIL because README still contains `outer-http draft32（当前性能主线）` and lacks the new speed comparison section.

### Task 2: Update README mainline and speed comparison

**Files:**
- Modify: `examples/tgsopd/README.md`

**Interfaces:**
- Consumes: static tests from Task 1.
- Produces: user-facing docs with consistent formal-training guidance.

- [ ] **Step 1: Rename the stale section heading**

Replace:

```markdown
### 2. outer-http draft32（当前性能主线）
```

with:

```markdown
### 2. outer-http draft/verify（risk/tail-aware two_speed 的底层 fast path）
```

- [ ] **Step 2: Rewrite the section intro**

Replace the paragraph below that heading with text that says this path is still under `legacy-zmq`, is the underlying chunked draft/verify fast path, and current fastest formal training layers `risk-aware two_speed` plus `tail-aware` scheduling and 4-GPU colocate on top.

- [ ] **Step 3: Add a formal-training speed comparison section**

Insert after the key-points paragraph and before the historical benchmark paragraph:

```markdown
## 最近正式训练速度对比

以下为近期同一 4 卡正式训练拓扑下的 step0 对照：student=Qwen3-1.7B，teacher=Qwen3-4B，max response 2048；actor/student/rollout 使用 GPU 0..2，teacher 使用 GPU 3。不同日志的硬件/后台状态可能带来小幅波动，因此表中数字用于模式排序和量级参考。

| 模式 | 用途 | step0 rollout | step0 rollout→actor | 结论 |
| --- | --- | ---: | ---: | --- |
| strict per-token | correctness baseline | 约 200 min/step 量级 | - | 语义最直接，但长 response 正式训练太慢，不作为性能默认 |
| fixed/adaptive draft32 | draft/verify 基础 fast path | 明显快于 strict | - | 是 risk/tail-aware 的底层 chunked draft/verify 路径 |
| risk-aware two_speed colocate | 长 response fast path 对照 | 约 967s | 约 1080s | 稳定可用 |
| tail-aware two_speed colocate | 当前最快正式训练主线 | 约 871–879s | 约 979–988s | 当前默认；比 risk-aware rollout 快约 9% |
```

- [ ] **Step 4: Adjust surrounding wording**

Change later references that say train/benchmark “默认都会收敛到当前 draft fast path” so formal training is described as `tail-aware two_speed colocate`, while benchmark remains a lifecycle-fast-path benchmark preset.

### Task 3: Align shell comments and verify

**Files:**
- Modify: `examples/tgsopd/start_all.sh`
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Test: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

**Interfaces:**
- Consumes: README wording from Task 2.
- Produces: comments and static tests that agree with README.

- [ ] **Step 1: Search for stale wording**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && \
grep -R "outer-http draft32（当前性能主线）\|当前性能主线\|当前 draft fast path" -n examples/tgsopd tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
```

Expected: any remaining matches are reviewed and either updated or intentionally kept as historical benchmark wording.

- [ ] **Step 2: Update comments only where needed**

If `start_all.sh` or `run-qwen3-1p7B-tgsopd-sglang.sh` has stale performance-mainline comments, replace them with `tail-aware two_speed colocate` wording. Do not change executable logic.

- [ ] **Step 3: Run verification**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && \
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q && \
bash -n examples/tgsopd/start_all.sh && \
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh && \
git diff --check
```

Expected: pytest passes, shell syntax checks pass, and `git diff --check` reports no whitespace errors.

## Self-Review

- Spec coverage: README mainline wording, speed comparison, script-comment consistency, and tests are all covered.
- Placeholder scan: no TBD/TODO/placeholders.
- Scope check: one focused documentation/static-test update; no runtime behavior changes.
