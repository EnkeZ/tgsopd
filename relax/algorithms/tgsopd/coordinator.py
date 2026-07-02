# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 协调器（ZMQ ROUTER）。

工作模式:

- ROUTER socket 监听 ``tgsopd_coord_endpoint``。
- 学生 worker（DEALER）每步发 ``STUDENT_STEP``，coord 把它和教师在相同 step 上
  发来的 ``TEACHER_STEP`` 配对：

  - 把教师 top-k 回给学生（学生 unblock，按学生 logits 在 top-k 内采样）
  - 把学生上一步采到的 token（``last_tok``）回给教师（教师 unblock，强制 sample
    出此 token）

- 若学生先到达 EOS（``MSG_EOS``），coord 把待发给教师的回包替换为 ``MSG_ABORT``，
  让教师 abort 该 request。
- 反之若教师率先结束（例如 max_tokens 截断），coord 把该 request 标记为
  ``teacher_closed``，学生下次 ``exchange`` 时也会收到 ABORT。

设计要点:

- 单线程事件循环，简单 + 不需要锁，单 step ~32 字节 msgpack 消息，足够低延迟。
- 学生第 0 步没有"上一步 token"，约定用 ``NO_LAST_TOK = -1``。教师第 0 步则
  会等到学生第 1 步上报的 last_tok（教师第 0 步实际上不需要 forced：等学生第 1
  步就能拿到第 0 步学生采的 token），所以**首步教师收到的 forced = 学生第 0 步
  采到的 token**。

实现一个**双向 step-by-step pipeline**::

    student step k:   "我刚才采了 last_tok_{k-1}（k=0 时为 -1）, 请给我第 k 步的 top-k"
    teacher step k:   "这是我第 k 步的 top-k, 请告诉我你第 k 步要 forced 哪个 token"

coord 的对齐规则：

- 学生 step=k 的请求需要教师 step=k 的请求里发布的 top-k 才能回复。
- 教师 step=k 的请求需要学生 step=k+1 的请求里上报的 last_tok（即学生第 k 步采到的
  那个 token）。

所以 coord 内部维护两个挂起队列：

- ``pending_student[req_id]``: 学生在 step=k 已经到达，但教师 step=k 还没到达，
  等教师把 top-k 送来后回复学生。
- ``pending_teacher[req_id]``: 教师在 step=k 已经到达（同时已记下其 top-k），
  但学生 step=k+1 还没到达，等学生上报 last_tok 后回复教师。

实际收消息时，按 step 匹配即可——见 :meth:`TGSOPDCoordinator._handle_student` /
:meth:`TGSOPDCoordinator._handle_teacher`。

启动方式:

- 推荐作为 Ray actor 启动（见 :func:`spawn_coordinator_ray`）。
- 也可独立进程 / 线程启动用于 PoC（见 :class:`TGSOPDCoordinator`）。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import zmq

from relax.algorithms.tgsopd.channel import (
    MSG_BYE,
    MSG_EOS,
    MSG_HELLO,
    MSG_STUDENT_DRAFT,
    MSG_STUDENT_STEP,
    MSG_TEACHER_DRAFT,
    MSG_TEACHER_DRAFT_PULL,
    MSG_TEACHER_STEP,
    decode_msg,
    encode_abort,
    encode_draft_topk_reply,
    encode_eos_ack,
    encode_forced_reply,
    encode_student_draft,
    encode_topk_reply,
)


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("TGSOPD_LOG_LEVEL", "WARN"))


# ---------------------------------------------------------------------------
# 内部状态
# ---------------------------------------------------------------------------
@dataclass
class _StudentPending:
    """学生在 step=k 已经发出请求，等教师 step=k 的 top-k 回复。"""

    identity: bytes  # DEALER identity（用于 ROUTER 路由）
    step: int
    last_tok: int
    created_at: float = field(default_factory=time.time)


@dataclass
class _TeacherWaitingForced:
    """教师 step=k 仍在等学生第 k 步的 forced token（来自学生 step=k+1 上报）。"""

    identity: bytes
    step: int  # 教师所在的 step
    created_at: float = field(default_factory=time.time)


@dataclass
class _TeacherPublishedTopK:
    """教师 step=k 的 top-k 已经发布，等学生 step=k 来消费。"""

    step: int
    top_k_ids: List[int]
    top_k_log_probs: List[float]
    created_at: float = field(default_factory=time.time)


@dataclass
class _StudentDraftPending:
    identity: bytes
    start_step: int
    draft_token_ids: List[int]
    prefix_ids: List[int] = field(default_factory=list)


@dataclass
class _TeacherDraftPending:
    identity: bytes
    start_step: int
    topk_rows: List[List[int]]
    logprob_rows: List[List[float]]
    metrics: dict = field(default_factory=dict)


@dataclass
class _ReqState:
    """单个 request 的双侧状态。"""

    pending_student: Optional[_StudentPending] = None
    teacher_waiting: Optional[_TeacherWaitingForced] = None
    teacher_topk: Optional[_TeacherPublishedTopK] = None
    student_topk_replies: Dict[int, _TeacherPublishedTopK] = field(default_factory=dict)
    teacher_forced_replies: Dict[int, int] = field(default_factory=dict)
    pending_student_drafts: Dict[int, _StudentDraftPending] = field(default_factory=dict)
    inflight_student_drafts: Dict[int, _StudentDraftPending] = field(default_factory=dict)
    pending_teacher_drafts: Dict[int, _TeacherDraftPending] = field(default_factory=dict)
    pending_teacher_draft_pull: Optional[bytes] = None
    student_eos: bool = False
    teacher_closed: bool = False
    last_activity: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# 协调器主体
# ---------------------------------------------------------------------------
class TGSOPDCoordinator:
    """单线程 ROUTER 事件循环。

    用法::

        coord = TGSOPDCoordinator(endpoint="ipc:///tmp/tgsopd.sock")
        coord.start()  # 在独立线程
        ...
        coord.stop()

    或：

        with TGSOPDCoordinator(endpoint=...) as coord:
            ...
    """

    def __init__(
        self,
        endpoint: str,
        poll_timeout_ms: int = 200,
        request_timeout_s: float = 600.0,
    ):
        self.endpoint = endpoint
        self.poll_timeout_ms = int(poll_timeout_ms)
        self.request_timeout_s = float(request_timeout_s)

        self._ctx: Optional["zmq.Context"] = None
        self._sock: Optional["zmq.Socket"] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()

        # request_id -> state
        self._reqs: Dict[str, _ReqState] = defaultdict(_ReqState)
        self._terminal_reqs: set[str] = set()
        self._pending_draft_order: List[str] = []
        # 已注册的 worker identity → role
        self._workers: Dict[bytes, str] = {}

        # 性能监控
        self._n_pairs = 0
        self._n_aborts = 0
        self._wait_profile_interval = int(os.environ.get("TGSOPD_COORD_WAIT_PROFILE_INTERVAL", "0") or 0)
        self._wait_profile_events = 0
        self._wait_profile: Dict[Tuple[str, str, int], Dict[str, float]] = {}

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self):
        """在独立线程启动 ROUTER 事件循环（非阻塞）。"""
        if self._thread is not None:
            return
        self._ctx = zmq.Context.instance()
        sock = self._ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, int(os.environ.get("TGSOPD_ZMQ_SNDHWM", "0") or 0))
        sock.setsockopt(zmq.RCVHWM, int(os.environ.get("TGSOPD_ZMQ_RCVHWM", "0") or 0))
        sock.bind(self.endpoint)
        self._sock = sock
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._loop, name="TGSOPDCoordinator", daemon=True)
        self._thread.start()
        logger.warning(f"[TGSOPD][coord] started at {self.endpoint}")

    def stop(self, join_timeout: float = 5.0):
        if self._thread is None:
            return
        self._stop_flag.set()
        self._thread.join(timeout=join_timeout)
        if self._sock is not None:
            try:
                self._sock.close(linger=0)
            except Exception:
                pass
            self._sock = None
        self._thread = None
        logger.warning(f"[TGSOPD][coord] stopped. paired_steps={self._n_pairs}, aborts={self._n_aborts}")

    # 让 `with TGSOPDCoordinator(...) as coord:` 可用
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    # ------------------------------------------------------------------
    # 主事件循环
    # ------------------------------------------------------------------
    def _loop(self):
        assert self._sock is not None
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)

        last_gc = time.time()
        gc_interval = max(5.0, self.request_timeout_s / 4)

        while not self._stop_flag.is_set():
            try:
                events = dict(poller.poll(self.poll_timeout_ms))
            except zmq.ZMQError as e:
                logger.warning(f"[TGSOPD][coord] poll error: {e}")
                continue
            if self._sock in events:
                # ROUTER socket: 收到的是 [identity, payload]
                try:
                    frames = self._sock.recv_multipart()
                except zmq.Again:
                    continue
                if len(frames) != 2:
                    logger.warning(f"[TGSOPD][coord] unexpected frames: {len(frames)}")
                    continue
                identity, payload = frames
                self._dispatch(identity, payload)

            now = time.time()
            if now - last_gc > gc_interval:
                self._gc_stale_requests(now)
                last_gc = now

    def _dispatch(self, identity: bytes, payload: bytes):
        try:
            msg = decode_msg(payload)
        except Exception as e:
            logger.warning(f"[TGSOPD][coord] decode failed: {e}")
            return
        t = msg.get("t")
        if os.environ.get("TGSOPD_DEBUG"):
            logger.warning(
                f"[TGSOPD][coord] dispatch t={t} from={identity!r} "
                f"r={str(msg.get('r', '?'))[:8]} s={msg.get('s', '?')}"
            )
        if t == MSG_HELLO:
            role = msg.get("role", "?")
            self._workers[identity] = role
            logger.info(f"[TGSOPD][coord] HELLO from {identity!r} role={role}")
            return
        if t == MSG_BYE:
            self._workers.pop(identity, None)
            self._clear_pending_teacher_draft_pull(identity)
            return
        if t == MSG_STUDENT_STEP:
            self._handle_student(identity, msg)
            return
        if t == MSG_TEACHER_STEP:
            self._handle_teacher(identity, msg)
            return
        if t == MSG_STUDENT_DRAFT:
            self._handle_student_draft(identity, msg)
            return
        if t == MSG_TEACHER_DRAFT_PULL:
            self._handle_teacher_draft_pull(identity, msg)
            return
        if t == MSG_TEACHER_DRAFT:
            self._handle_teacher_draft(identity, msg)
            return
        if t == MSG_EOS:
            self._handle_eos(identity, msg)
            return
        logger.warning(f"[TGSOPD][coord] unknown msg type: {t!r}")

    # ------------------------------------------------------------------
    # 消息处理
    # ------------------------------------------------------------------
    def _debug_state(self, req_id: str, state: _ReqState, event: str, step: int) -> None:
        if not os.environ.get("TGSOPD_DEBUG"):
            return
        ps_step = None if state.pending_student is None else state.pending_student.step
        tw_step = None if state.teacher_waiting is None else state.teacher_waiting.step
        tp_step = None if state.teacher_topk is None else state.teacher_topk.step
        logger.warning(
            "[TGSOPD][coord][debug] event=%s req=%s step=%s ps=%s tw=%s tp=%s "
            "student_eos=%s teacher_closed=%s cached_topk=%s cached_forced=%s",
            event,
            req_id,
            step,
            ps_step,
            tw_step,
            tp_step,
            state.student_eos,
            state.teacher_closed,
            sorted(state.student_topk_replies.keys())[-3:],
            sorted(state.teacher_forced_replies.keys())[-3:],
        )

    def _handle_student(self, identity: bytes, msg: dict):
        """学生发来了 step=k 的请求：

        - 提供：last_tok（学生第 k-1 步采到的 token，k=0 时为 -1）
        - 期待：教师第 k 步的 top-k

        匹配规则：

        1. 把学生的 last_tok 投递给【教师 step=k-1 在等 forced】（如果存在）→ 回 forced。
        2. 寻找【教师 step=k 已发布的 top-k】（如果存在）→ 回学生 top-k；
           否则把学生挂起，等教师 step=k 到达。
        """
        req_id = msg["r"]
        last_tok = int(msg["l"])
        step = int(msg["s"])

        if req_id in self._terminal_reqs:
            self._record_wait("student_wait_teacher_topk", step, time.time(), "terminal_abort")
            self._send(identity, encode_abort(req_id))
            return
        state = self._reqs[req_id]
        state.last_activity = time.time()
        self._debug_state(req_id, state, "student_recv", step)

        # 教师已经被 abort，或学生侧 request 已经结束？
        if state.student_eos or state.teacher_closed:
            # 学生再请求时返回 ABORT
            self._record_wait("student_wait_teacher_topk", step, state.last_activity, "teacher_closed_abort")
            self._send(identity, encode_abort(req_id))
            return

        # 1) 教师 step=k-1 在等 forced → 立即回 forced
        tw = state.teacher_waiting
        if tw is not None and tw.step == step - 1:
            self._record_wait("teacher_wait_student_next", tw.step, tw.created_at, "normal")
            self._send(tw.identity, encode_forced_reply(req_id, last_tok, tw.step))
            state.teacher_forced_replies[tw.step] = last_tok
            state.teacher_waiting = None

        # 2) 教师 step=k 的 top-k 是否已经发布？
        tp = state.teacher_topk
        if tp is not None and tp.step == step:
            self._send(identity, encode_topk_reply(req_id, tp.top_k_ids, tp.top_k_log_probs, step))
            state.student_topk_replies[step] = tp
            state.teacher_topk = None
            self._n_pairs += 1
            return

        cached = state.student_topk_replies.get(step)
        if cached is not None:
            self._send(identity, encode_topk_reply(req_id, cached.top_k_ids, cached.top_k_log_probs, step))
            return

        # 教师还没到达 step=k，挂起学生。若同 step 学生请求重复到达，仅刷新 identity/last_tok；
        # 若旧 step 迟到/重发，不允许它把较新的 pending_student 回退，否则 teacher step=k
        # 和 student step=k+1 可能互相等待直到 timeout。
        ps = state.pending_student
        if ps is None or step >= ps.step:
            state.pending_student = _StudentPending(identity=identity, step=step, last_tok=last_tok)

    def _handle_teacher(self, identity: bytes, msg: dict):
        """教师发来了 step=k 的请求：

        - 提供：本步 top-k
        - 期待：学生第 k 步采到的 forced token（来自学生 step=k+1 上报的 last_tok）

        匹配规则：

        1. 学生 step=k 已经挂起（等 top-k）→ 立刻回学生 top-k；
           同时把教师状态转入"等 forced"。
        2. 学生 step=k+1 已经挂起（带着 last_tok = 学生第 k 步采的）→ 立即回教师 forced。
        3. 都没有 → 把教师的 top-k 缓存，并标记教师在等 forced。
        """
        req_id = msg["r"]
        top_k_ids = [int(x) for x in msg["i"]]
        top_k_log_probs = [float(x) for x in msg["p"]]
        step = int(msg["s"])

        if req_id in self._terminal_reqs:
            self._send(identity, encode_abort(req_id))
            return
        state = self._reqs[req_id]
        state.last_activity = time.time()
        self._terminal_reqs.discard(req_id)
        self._debug_state(req_id, state, "teacher_recv", step)

        # 学生已 EOS → 教师该停了
        if state.student_eos:
            self._send(identity, encode_abort(req_id))
            state.teacher_closed = True
            self._n_aborts += 1
            return

        # 1) 学生 step=k 在等 top-k？→ 回 top-k，并把教师挂起等 forced
        ps = state.pending_student
        if ps is not None and ps.step == step:
            self._record_wait("student_wait_teacher_topk", step, ps.created_at, "normal")
            self._send(ps.identity, encode_topk_reply(req_id, top_k_ids, top_k_log_probs, step))
            state.student_topk_replies[step] = _TeacherPublishedTopK(
                step=step, top_k_ids=top_k_ids, top_k_log_probs=top_k_log_probs
            )
            state.pending_student = None
            state.teacher_waiting = _TeacherWaitingForced(identity=identity, step=step)
            self._n_pairs += 1
            return

        # 2) 学生 step=k+1 已经挂起？→ 立刻回教师 forced；学生 step=k+1 暂时还等 top-k
        if ps is not None and ps.step == step + 1:
            self._send(identity, encode_forced_reply(req_id, ps.last_tok, step))
            # 学生仍在等待 step=k+1 的 top-k → 把教师 step=k 的 top-k 缓存待用？
            # 不，这是教师 step=k 而不是 step=k+1 的 top-k。学生 step=k+1 期待的是
            # 教师 step=k+1 的 top-k，那个还没到。所以无需缓存任何 top-k。
            return

        # 3) 学生还没到 → 缓存 top-k + 标记教师等 forced。
        # 迟到/重复旧 teacher step 不能覆盖较新的 teacher_waiting/teacher_topk，否则 strict
        # pipeline 会从 step=N 回退到 step=N-1，造成双方等待不同 step 并触发长超时。
        cached_forced = state.teacher_forced_replies.get(step)
        if cached_forced is not None:
            self._send(identity, encode_forced_reply(req_id, cached_forced, step))
            return
        tw = state.teacher_waiting
        if tw is not None and step < tw.step:
            return
        tp = state.teacher_topk
        if tp is not None and step < tp.step:
            return
        state.teacher_topk = _TeacherPublishedTopK(step=step, top_k_ids=top_k_ids, top_k_log_probs=top_k_log_probs)
        state.teacher_waiting = _TeacherWaitingForced(identity=identity, step=step)

    def _handle_student_draft(self, identity: bytes, msg: dict):
        req_id = msg["r"]
        start_step = int(msg["s"])
        draft_token_ids = [int(x) for x in msg["d"]]
        prefix_ids = [int(x) for x in msg.get("x", [])]

        if req_id in self._terminal_reqs:
            self._send(identity, encode_abort(req_id))
            return
        state = self._reqs[req_id]
        state.last_activity = time.time()

        if state.student_eos or state.teacher_closed:
            self._send(identity, encode_abort(req_id))
            return

        teacher_pending = state.pending_teacher_drafts.pop(start_step, None)
        if teacher_pending is not None:
            self._send(
                identity,
                encode_draft_topk_reply(
                    req_id,
                    start_step,
                    teacher_pending.topk_rows,
                    teacher_pending.logprob_rows,
                    metrics=teacher_pending.metrics,
                ),
            )
            self._n_pairs += len(draft_token_ids)
            return

        state.pending_student_drafts[start_step] = _StudentDraftPending(
            identity=identity,
            start_step=start_step,
            draft_token_ids=draft_token_ids,
            prefix_ids=prefix_ids,
        )
        self._pending_draft_order.append(req_id)
        for pull_req_id, pull_state in list(self._reqs.items()):
            if pull_state.pending_teacher_draft_pull is not None:
                pull_identity = pull_state.pending_teacher_draft_pull
                pull_state.pending_teacher_draft_pull = None
                pending = state.pending_student_drafts.pop(start_step)
                state.inflight_student_drafts[start_step] = pending
                try:
                    self._pending_draft_order.remove(req_id)
                except ValueError:
                    pass
                self._send(
                    pull_identity,
                    encode_student_draft(req_id, start_step, draft_token_ids, prefix_ids, route_id=pull_req_id),
                )
                return

    def _handle_teacher_draft_pull(self, identity: bytes, msg: dict):
        worker_id = str(msg.get("r") or identity.decode("utf-8", errors="ignore"))
        for req_id in list(self._pending_draft_order):
            state = self._reqs.get(req_id)
            if state is None or not state.pending_student_drafts:
                try:
                    self._pending_draft_order.remove(req_id)
                except ValueError:
                    pass
                continue
            start_step = sorted(state.pending_student_drafts)[0]
            pending = state.pending_student_drafts.pop(start_step)
            state.inflight_student_drafts[start_step] = pending
            if not state.pending_student_drafts:
                try:
                    self._pending_draft_order.remove(req_id)
                except ValueError:
                    pass
            self._send(
                identity,
                encode_student_draft(
                    req_id, start_step, pending.draft_token_ids, pending.prefix_ids, route_id=worker_id
                ),
            )
            return
        state = self._reqs[worker_id]
        state.pending_teacher_draft_pull = identity

    def _handle_teacher_draft(self, identity: bytes, msg: dict):
        req_id = msg["r"]
        start_step = int(msg["s"])
        topk_rows = [[int(x) for x in row] for row in msg["i"]]
        logprob_rows = [[float(x) for x in row] for row in msg["p"]]
        metrics = dict(msg.get("m", {}) or {})

        state = self._reqs.get(req_id)
        if state is None:
            if req_id in self._terminal_reqs:
                self._send(identity, encode_abort(req_id))
                return
            state = self._reqs[req_id]
        state.last_activity = time.time()

        if state.student_eos:
            self._send(identity, encode_abort(req_id))
            state.teacher_closed = True
            self._n_aborts += 1
            self._discard_request_if_terminal(req_id, state)
            return
        student_pending = state.inflight_student_drafts.pop(start_step, None)
        if student_pending is None:
            student_pending = state.pending_student_drafts.pop(start_step, None)
        if student_pending is not None:
            self._send(
                student_pending.identity,
                encode_draft_topk_reply(req_id, start_step, topk_rows, logprob_rows, metrics=metrics),
            )
            self._n_pairs += len(student_pending.draft_token_ids)
            return

        state.pending_teacher_drafts[start_step] = _TeacherDraftPending(
            identity=identity,
            start_step=start_step,
            topk_rows=topk_rows,
            logprob_rows=logprob_rows,
            metrics=metrics,
        )

    def _handle_eos(self, identity: bytes, msg: dict):
        req_id = msg["r"]
        state = self._reqs.get(req_id)
        if state is None:
            self._send(identity, encode_eos_ack(req_id))
            return
        state.student_eos = True
        state.last_activity = time.time()
        self._debug_state(req_id, state, "eos_recv", -1)
        if state.pending_student is not None:
            self._record_wait(
                "student_wait_teacher_topk", state.pending_student.step, state.pending_student.created_at, "eos_abort"
            )
            self._send(state.pending_student.identity, encode_abort(req_id))
            state.pending_student = None
        state.teacher_topk = None
        state.student_topk_replies.clear()
        for pending in state.pending_student_drafts.values():
            self._send(pending.identity, encode_abort(req_id))
        state.pending_student_drafts.clear()
        while req_id in self._pending_draft_order:
            self._pending_draft_order.remove(req_id)
        for pending in state.inflight_student_drafts.values():
            self._send(pending.identity, encode_abort(req_id))
        state.inflight_student_drafts.clear()
        for pending in state.pending_teacher_drafts.values():
            self._send(pending.identity, encode_abort(req_id))
        state.pending_teacher_drafts.clear()
        # 如果教师当前在等 forced，告诉它 abort
        if state.teacher_waiting is not None:
            tw = state.teacher_waiting
            self._record_wait("teacher_wait_student_next", tw.step, tw.created_at, "eos_abort")
            self._send(tw.identity, encode_abort(req_id))
            state.teacher_waiting = None
            state.teacher_topk = None
            state.teacher_closed = True
            self._n_aborts += 1
        self._send(identity, encode_eos_ack(req_id))
        self._discard_request_if_terminal(req_id, state)

    def _clear_pending_teacher_draft_pull(self, identity: bytes) -> None:
        for req_id, state in list(self._reqs.items()):
            if state.pending_teacher_draft_pull == identity:
                state.pending_teacher_draft_pull = None
                self._discard_request_if_terminal(req_id, state)

    def _discard_request_if_terminal(self, req_id: str, state: _ReqState) -> None:
        if state.pending_teacher_draft_pull is not None:
            return
        if state.pending_student is not None or state.teacher_waiting is not None or state.teacher_topk is not None:
            return
        if state.pending_student_drafts or state.inflight_student_drafts or state.pending_teacher_drafts:
            return
        if state.student_eos or state.teacher_closed:
            self._terminal_reqs.add(req_id)
            self._reqs.pop(req_id, None)
            while req_id in self._pending_draft_order:
                self._pending_draft_order.remove(req_id)
            return
        if req_id not in self._pending_draft_order:
            self._reqs.pop(req_id, None)

    def _is_active_sample_state(self, req_id: str, state: _ReqState) -> bool:
        if state.pending_teacher_draft_pull is not None:
            return False
        if state.student_eos and not (
            state.pending_student
            or state.teacher_waiting
            or state.teacher_topk
            or state.pending_student_drafts
            or state.inflight_student_drafts
            or state.pending_teacher_drafts
        ):
            return False
        return True

    def _gc_stale_requests(self, now: float):
        stale = [rid for rid, s in self._reqs.items() if (now - s.last_activity) > self.request_timeout_s]
        for rid in stale:
            s = self._reqs.pop(rid, None)
            if s is None:
                continue
            # 释放挂起的对端
            if s.pending_student is not None:
                self._record_wait(
                    "student_wait_teacher_topk", s.pending_student.step, s.pending_student.created_at, "gc_abort"
                )
                self._send(s.pending_student.identity, encode_abort(rid))
            if s.teacher_waiting is not None:
                self._record_wait(
                    "teacher_wait_student_next", s.teacher_waiting.step, s.teacher_waiting.created_at, "gc_abort"
                )
                self._send(s.teacher_waiting.identity, encode_abort(rid))
            for pending in s.pending_student_drafts.values():
                self._send(pending.identity, encode_abort(rid))
            for pending in s.inflight_student_drafts.values():
                self._send(pending.identity, encode_abort(rid))
            for pending in s.pending_teacher_drafts.values():
                self._send(pending.identity, encode_abort(rid))
            self._n_aborts += 1

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _send(self, identity: bytes, payload: bytes):
        try:
            self._sock.send_multipart([identity, payload])
        except Exception as e:
            logger.warning(f"[TGSOPD][coord] send to {identity!r} failed: {e}")

    def _record_wait(self, wait_type: str, step: int, start_ts: float, outcome: str) -> None:
        if self._wait_profile_interval <= 0:
            return
        elapsed_ms = max(0.0, (time.time() - start_ts) * 1000.0)
        key = (wait_type, outcome, int(step))
        bucket = self._wait_profile.get(key)
        if bucket is None:
            bucket = {"count": 0.0, "total_ms": 0.0, "max_ms": 0.0}
            self._wait_profile[key] = bucket
        bucket["count"] += 1.0
        bucket["total_ms"] += elapsed_ms
        bucket["max_ms"] = max(bucket["max_ms"], elapsed_ms)
        self._wait_profile_events += 1
        self._maybe_log_wait_profile()

    def _maybe_log_wait_profile(self) -> None:
        if self._wait_profile_interval <= 0 or self._wait_profile_events % self._wait_profile_interval != 0:
            return
        rows = []
        for (wait_type, outcome, step), bucket in self._wait_profile.items():
            count = max(bucket["count"], 1.0)
            rows.append(
                (
                    bucket["total_ms"],
                    f"type={wait_type} outcome={outcome} step={step} count={int(bucket['count'])} "
                    f"avg_ms={bucket['total_ms'] / count:.3f} max_ms={bucket['max_ms']:.3f}",
                )
            )
        top = ", ".join(text for _, text in sorted(rows, reverse=True)[:8])
        logger.warning("[TGSOPD][coord][wait-profile] events=%s top=[%s]", self._wait_profile_events, top)

    def stats(self) -> dict:
        pending_teacher_draft_pulls = sum(1 for s in self._reqs.values() if s.pending_teacher_draft_pull is not None)
        pending_student_drafts = sum(len(s.pending_student_drafts) for s in self._reqs.values())
        inflight_student_drafts = sum(len(s.inflight_student_drafts) for s in self._reqs.values())
        pending_teacher_drafts = sum(len(s.pending_teacher_drafts) for s in self._reqs.values())
        active_requests = sum(1 for req_id, s in self._reqs.items() if self._is_active_sample_state(req_id, s))
        return {
            "paired_steps": self._n_pairs,
            "aborts": self._n_aborts,
            "active_requests": active_requests,
            "workers": {k.decode("utf-8", errors="ignore"): v for k, v in self._workers.items()},
            "pending_teacher_draft_pulls": pending_teacher_draft_pulls,
            "pending_student_drafts": pending_student_drafts,
            "inflight_student_drafts": inflight_student_drafts,
            "pending_teacher_drafts": pending_teacher_drafts,
            "pending_draft_order": list(self._pending_draft_order),
        }


# ---------------------------------------------------------------------------
# Ray actor 包装
# ---------------------------------------------------------------------------
def spawn_coordinator_ray(endpoint: str, **kwargs):
    """在 Ray 集群中以 detached actor 启动一个 coordinator。

    Args:
        endpoint: ZMQ endpoint，如 ``ipc:///tmp/tgsopd.sock`` 或 ``tcp://0.0.0.0:5555``。
        **kwargs: 透传给 :class:`TGSOPDCoordinator` 的其他参数（``poll_timeout_ms``、
            ``request_timeout_s``）。

    Returns:
        Ray actor handle。训练结束需调用 ``ray.kill(handle)`` 释放资源。

    用法::

        handle = spawn_coordinator_ray("tcp://0.0.0.0:5555")
        stats = ray.get(handle.stats.remote())
        ray.kill(handle)
    """
    import ray

    @ray.remote(num_cpus=1)
    class _CoordActor:
        def __init__(self, endpoint, **kw):
            self.coord = TGSOPDCoordinator(endpoint=endpoint, **kw)
            self.coord.start()

        def stats(self):
            return self.coord.stats()

        def stop(self):
            self.coord.stop()
            return True

    return _CoordActor.remote(endpoint, **kwargs)
