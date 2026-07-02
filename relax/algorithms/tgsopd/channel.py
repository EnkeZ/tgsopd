# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 通信通道抽象。

设计目标:

1. 学生 / 教师两侧的 :class:`~sglang.srt.sampling.custom_logit_processor.CustomLogitProcessor`
   都通过本模块里的 :class:`StudentChannel` / :class:`TeacherChannel` 与
   :class:`~relax.algorithms.tgsopd.coordinator.TGSOPDCoordinator` 交互。
2. 通信采用 ZMQ ROUTER（coord 端） + DEALER（worker 端），按 ``request_id``
   路由，单 step 单 ``(req, step)`` 一条 ~32 字节小消息，msgpack 编码。
3. 关键消息类型：

   - ``HELLO``: worker → coord，注册自身身份（role）。
   - ``STUDENT_STEP``: 学生 → coord：上报上一步学生采到的 token，并请求
     本步的教师 top-k。
   - ``TEACHER_STEP``: 教师 → coord：发布本步教师的 top-k，并请求学生上一步
     采到的 forced token。
   - ``TOP_K``: coord → 学生：教师 top-k 候选 + log_probs。
   - ``FORCED``: coord → 教师：学生上一步采到的 token。
   - ``EOS``: 学生收到 EOS / 因 token 限制结束时通知 coord，coord 通知教师
     abort 该 request。
   - ``ABORT``: coord → 教师，关闭通道。
   - ``BYE``: worker 主动断开。

通道协议在 :class:`~relax.algorithms.tgsopd.coordinator.TGSOPDCoordinator` 中实现。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Hashable, List, Optional, Sequence, Tuple


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("TGSOPD_LOG_LEVEL", "WARN"))


class TGSOPDDraftAbortedError(RuntimeError):
    """Raised when coordinator aborts a submitted student draft before teacher top-k arrives."""

try:
    import zmq
except ImportError as e:  # pragma: no cover
    raise ImportError("TGSOPD requires `pyzmq`. Please `pip install pyzmq`.") from e

try:
    import msgpack

    def _packb(obj):
        return msgpack.packb(obj, use_bin_type=True)

    def _unpackb(buf):
        return msgpack.unpackb(buf, raw=False)
except ImportError:  # 备选：msgpack 不可用时退回到 pickle
    import pickle

    def _packb(obj):
        return pickle.dumps(obj)

    def _unpackb(buf):
        return pickle.loads(buf)


# ---------------------------------------------------------------------------
# 消息类型常量
# ---------------------------------------------------------------------------
MSG_HELLO = "HELLO"
MSG_STUDENT_STEP = "STU"  # student 上报 last_tok 并请求 teacher top-k
MSG_TEACHER_STEP = "TCH"  # teacher 上报 top-k 并请求 student forced tok
MSG_TOP_K = "TOPK"  # coord -> student
MSG_FORCED = "FORCED"  # coord -> teacher
MSG_STUDENT_DRAFT = "STU_DRAFT"  # student -> coord: draft token sequence for verify
MSG_TEACHER_DRAFT_PULL = "TCH_DRAFT_PULL"  # teacher -> coord: request next pending draft
MSG_TEACHER_DRAFT = "TCH_DRAFT"  # teacher -> coord: top-k rows for a draft sequence
MSG_DRAFT_TOPK = "DRAFT_TOPK"  # coord -> student: top-k rows for draft sequence
MSG_EOS = "EOS"  # student 通知 coord 提前结束
MSG_EOS_ACK = "EOS_ACK"  # coord -> student，确认 EOS 已处理
MSG_ABORT = "ABORT"  # coord -> teacher，关闭通道
MSG_BYE = "BYE"  # worker 主动断开

# 特殊 token 占位
NO_LAST_TOK = -1  # 学生的第 0 步还没有"上一步 token"


# ---------------------------------------------------------------------------
# 数据结构 + 编解码
# ---------------------------------------------------------------------------
@dataclass
class TopKPayload:
    """教师每步暴露给学生的 top-k 候选。"""

    top_k_ids: List[int] = field(default_factory=list)
    top_k_log_probs: List[float] = field(default_factory=list)
    is_timeout: bool = False


@dataclass
class ForcedReply:
    """教师侧 forced-token reply，保持二元解包兼容并携带 timeout 诊断。"""

    forced_tok: int
    is_abort: bool
    is_timeout: bool = False

    def __iter__(self):
        yield self.forced_tok
        yield self.is_abort

    def as_tuple(self) -> Tuple[int, bool, bool]:
        return self.forced_tok, self.is_abort, self.is_timeout

    def __eq__(self, other):
        if isinstance(other, ForcedReply):
            return self.as_tuple() == other.as_tuple()
        if isinstance(other, tuple):
            return self.as_tuple() == other
        return NotImplemented


@dataclass
class DraftTopKPayload:
    """Teacher top-K rows for a multi-token draft."""

    top_k_ids_rows: List[List[int]] = field(default_factory=list)
    top_k_log_probs_rows: List[List[float]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DraftSubmitHandle:
    """A submitted student draft waiting for teacher top-K rows."""

    req_id: str
    start_step: int
    key: Hashable
    slot: Any


def encode_student_step(req_id: str, last_tok: int, step: int) -> bytes:
    return _packb({"t": MSG_STUDENT_STEP, "r": req_id, "l": int(last_tok), "s": int(step)})


def encode_student_draft(
    req_id: str,
    start_step: int,
    draft_token_ids: Sequence[int],
    prefix_ids: Optional[Sequence[int]] = None,
    route_id: Optional[str] = None,
) -> bytes:
    payload = {
        "t": MSG_STUDENT_DRAFT,
        "r": route_id or req_id,
        "s": int(start_step),
        "d": [int(x) for x in draft_token_ids],
    }
    if route_id is not None and route_id != req_id:
        payload["q"] = req_id
    if prefix_ids:
        payload["x"] = [int(x) for x in prefix_ids]
    return _packb(payload)


def encode_teacher_draft_pull(worker_id: str) -> bytes:
    return _packb({"t": MSG_TEACHER_DRAFT_PULL, "r": worker_id})


def encode_teacher_step(
    req_id: str,
    top_k_ids: Sequence[int],
    top_k_log_probs: Sequence[float],
    step: int,
) -> bytes:
    return _packb(
        {
            "t": MSG_TEACHER_STEP,
            "r": req_id,
            "i": [int(x) for x in top_k_ids],
            "p": [float(x) for x in top_k_log_probs],
            "s": int(step),
        }
    )


def encode_teacher_draft(
    req_id: str,
    start_step: int,
    topk_rows: Sequence[Sequence[int]],
    logprob_rows: Sequence[Sequence[float]],
    metrics: Optional[dict[str, Any]] = None,
) -> bytes:
    payload = {
        "t": MSG_TEACHER_DRAFT,
        "r": req_id,
        "s": int(start_step),
        "i": [[int(x) for x in row] for row in topk_rows],
        "p": [[float(x) for x in row] for row in logprob_rows],
    }
    if metrics:
        payload["m"] = _normalize_metrics(metrics)
    return _packb(payload)


def encode_draft_topk_reply(
    req_id: str,
    start_step: int,
    topk_rows: Sequence[Sequence[int]],
    logprob_rows: Sequence[Sequence[float]],
    metrics: Optional[dict[str, Any]] = None,
) -> bytes:
    payload = {
        "t": MSG_DRAFT_TOPK,
        "r": req_id,
        "s": int(start_step),
        "i": [[int(x) for x in row] for row in topk_rows],
        "p": [[float(x) for x in row] for row in logprob_rows],
    }
    if metrics:
        payload["m"] = _normalize_metrics(metrics)
    return _packb(payload)


def encode_eos(req_id: str) -> bytes:
    return _packb({"t": MSG_EOS, "r": req_id})


def encode_eos_ack(req_id: str) -> bytes:
    return _packb({"t": MSG_EOS_ACK, "r": req_id})


def encode_hello(role: str, worker_id: str) -> bytes:
    return _packb({"t": MSG_HELLO, "role": role, "w": worker_id})


def encode_topk_reply(
    req_id: str,
    top_k_ids: Sequence[int],
    top_k_log_probs: Sequence[float],
    step: int,
) -> bytes:
    return _packb(
        {
            "t": MSG_TOP_K,
            "r": req_id,
            "i": [int(x) for x in top_k_ids],
            "p": [float(x) for x in top_k_log_probs],
            "s": int(step),
        }
    )


def encode_forced_reply(req_id: str, forced_tok: int, step: int) -> bytes:
    return _packb({"t": MSG_FORCED, "r": req_id, "f": int(forced_tok), "s": int(step)})


def encode_abort(req_id: str) -> bytes:
    return _packb({"t": MSG_ABORT, "r": req_id})


def decode_msg(buf: bytes) -> dict:
    return _unpackb(buf)


def _normalize_metrics(metrics: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        return {}
    normalized: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            normalized[str(key)] = bool(value)
        elif isinstance(value, int):
            normalized[str(key)] = int(value)
        elif isinstance(value, float):
            normalized[str(key)] = float(value)
        elif value is None:
            normalized[str(key)] = None
        else:
            normalized[str(key)] = str(value)
    return normalized


# ---------------------------------------------------------------------------
# Worker 侧通道（DEALER）
#
# 关键设计：
#   - 每个 LogitsProcessor 实例只持有 1 个 DEALER socket。
#   - 一个 batch 内多个 req_id **顺序** 调用 exchange()，但其 reply 可能因为
#     对侧（教师 / 学生）尚未同 step 而**延迟**。在这种情况下，第二个 req_id
#     的 send 会发生在第一个 req_id 的 reply 之前
#     → 不能用简单的 send → recv 顺序假设。
#   - 解决方案：后台 recv 线程独立读取 socket，按消息中的 ``r``（req_id）路由
#     到等待的 condition slot；exchange() 内部用 Event 阻塞等到自己的回包。
# ---------------------------------------------------------------------------
class _PendingSlot:
    """一个 req_id 维度的等待槽。"""

    __slots__ = ("event", "reply", "error")

    def __init__(self):
        self.event = threading.Event()
        self.reply: Optional[dict] = None
        self.error: Optional[str] = None


class _DealerChannel:
    """Worker 侧 DEALER 通道基类。

    - 一个 socket，默认一个后台 recv 线程。
    - send 由调用方持锁串行执行；recv 默认由后台线程异步分发。
    """

    def __init__(
        self,
        endpoint: str,
        role: str,
        worker_id: str,
        timeout_ms: int = 30000,
        start_recv_thread: bool = True,
    ):
        self.endpoint = endpoint
        self.role = role
        self.worker_id = worker_id
        self.timeout_ms = int(timeout_ms)
        self._start_recv_thread = bool(start_recv_thread)
        self._ctx: Optional["zmq.Context"] = None
        self._sock: Optional["zmq.Socket"] = None
        self._send_lock = threading.Lock()
        self._pending: dict[Hashable, _PendingSlot] = {}
        self._unmatched: dict[Hashable, list[dict]] = {}
        self._unmatched_buffered_total = 0
        self._unmatched_dropped_total = 0
        self._unmatched_eos_ack_log_count = 0
        self._recent_timeout_keys: dict[Hashable, float] = {}
        self._recent_timeout_ttl_s = float(os.environ.get("TGSOPD_ZMQ_TIMEOUT_KEY_TTL_S", "120") or 120.0)
        self._late_after_timeout_log_count = 0
        self._pending_lock = threading.Lock()
        self._recv_thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()
        self._connected = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def connect(self):
        if self._connected:
            return
        self._ctx = zmq.Context.instance()
        sock = self._ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, self.worker_id.encode("utf-8"))
        sock.setsockopt(zmq.LINGER, 0)
        # Draft/verify 长响应会产生大量 per-chunk DRAFT_TOPK 消息；默认 HWM=1000
        # 在长尾 step 中可能触发 EAGAIN，静默丢 top-k 会让 student 永远等不到回复。
        sock.setsockopt(zmq.SNDHWM, int(os.environ.get("TGSOPD_ZMQ_SNDHWM", "0") or 0))
        sock.setsockopt(zmq.RCVHWM, int(os.environ.get("TGSOPD_ZMQ_RCVHWM", "0") or 0))
        # 注意：不要在 socket 上设 RCVTIMEO，否则 background poll 会一直 raise
        sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        sock.connect(self.endpoint)
        self._sock = sock
        sock.send(encode_hello(self.role, self.worker_id))
        self._connected = True
        # 起 recv 线程
        self._stop_flag.clear()
        if self._start_recv_thread:
            self._recv_thread = threading.Thread(
                target=self._recv_loop,
                name=f"tgsopd-recv-{self.role}-{self.worker_id}",
                daemon=True,
            )
            self._recv_thread.start()
        logger.info(f"[TGSOPD][{self.role}][{self.worker_id}] connected to {self.endpoint}")

    def close(self):
        if not self._connected:
            return
        self._stop_flag.set()
        try:
            with self._send_lock:
                self._sock.send(_packb({"t": MSG_BYE, "w": self.worker_id}))
        except Exception:
            pass
        # 唤醒所有 pending
        with self._pending_lock:
            for slot in self._pending.values():
                slot.error = "channel closed"
                slot.event.set()
            self._pending.clear()
            self._unmatched.clear()
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
        # 关 socket（recv 线程已先看到 stop flag 退出，避免 close 与 zmq_poll 并发）
        try:
            self._sock.close(linger=0)
        except Exception:
            pass
        self._connected = False
        self._sock = None
        self._recv_thread = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # ------------------------------------------------------------------
    # 后台 recv 线程
    # ------------------------------------------------------------------
    def _route_key(self, msg: dict) -> Hashable:
        t = msg.get("t")
        rid = msg.get("r")
        if t in (MSG_TOP_K, MSG_FORCED, MSG_DRAFT_TOPK):
            return (rid, t, int(msg.get("s", -1)))
        if t == MSG_EOS_ACK:
            return (rid, t)
        if t == MSG_STUDENT_DRAFT:
            return (rid, t)
        return rid

    def _pending_key_matches_req(self, key: Hashable, req_id: str) -> bool:
        if key == req_id:
            return True
        if isinstance(key, tuple) and key and key[0] == req_id:
            return True
        return False

    def _buffer_unmatched_reply(self, msg: dict) -> bool:
        key = self._route_key(msg)
        if key is None:
            return False
        with self._pending_lock:
            if msg.get("t") == MSG_ABORT:
                slots = self._pop_pending_slots_for_abort_locked(str(msg.get("r")))
                if slots:
                    for slot in slots:
                        slot.reply = msg
                        slot.event.set()
                    return True
            replies = self._unmatched.setdefault(key, [])
            if msg.get("t") == MSG_EOS_ACK and replies:
                replies[0] = msg
                self._unmatched_dropped_total += 1
                return True
            replies.append(msg)
            self._unmatched_buffered_total += 1
        return True

    def _pop_buffered_reply(self, key: Hashable) -> Optional[dict]:
        with self._pending_lock:
            replies = self._unmatched.get(key)
            if not replies:
                return None
            reply = replies.pop(0)
            if not replies:
                self._unmatched.pop(key, None)
            return reply

    def _pop_buffered_reply_for_key(self, key: Hashable) -> Optional[dict]:
        reply = self._pop_buffered_reply(key)
        if reply is not None:
            return reply
        if isinstance(key, tuple) and key:
            request_reply = self._pop_buffered_reply(key[0])
            if request_reply is not None and request_reply.get("t") == MSG_ABORT:
                return request_reply
            if request_reply is not None:
                self._buffer_unmatched_reply(request_reply)
        return None

    def _pop_pending_slots_for_abort_locked(self, req_id: str) -> List[_PendingSlot]:
        keys = [key for key in self._pending if self._pending_key_matches_req(key, req_id)]
        return [self._pending.pop(key) for key in keys]

    def _pop_pending_slots_for_abort(self, req_id: str) -> List[_PendingSlot]:
        """Pop every pending slot for a request-level ABORT reply."""
        with self._pending_lock:
            return self._pop_pending_slots_for_abort_locked(req_id)

    def _remember_timeout_key_locked(self, key: Hashable) -> None:
        self._recent_timeout_keys[key] = time.monotonic()
        if len(self._recent_timeout_keys) > 4096:
            self._prune_recent_timeout_keys_locked(time.monotonic())

    def _prune_recent_timeout_keys_locked(self, now: float) -> None:
        ttl = max(1.0, self._recent_timeout_ttl_s)
        stale = [key for key, ts in self._recent_timeout_keys.items() if now - ts > ttl]
        for key in stale:
            self._recent_timeout_keys.pop(key, None)

    def _consume_recent_timeout_key_locked(self, key: Hashable) -> Optional[float]:
        now = time.monotonic()
        self._prune_recent_timeout_keys_locked(now)
        ts = self._recent_timeout_keys.pop(key, None)
        if ts is not None:
            return max(0.0, (now - ts) * 1000.0)
        if isinstance(key, tuple) and key:
            req_ts = self._recent_timeout_keys.pop(key[0], None)
            if req_ts is not None:
                return max(0.0, (now - req_ts) * 1000.0)
        return None

    def _make_timeout_reply(self, key: Hashable, req_id: str) -> dict:
        with self._pending_lock:
            pending_count = len(self._pending)
            self._remember_timeout_key_locked(key)
        logger.warning(
            "[TGSOPD][%s] slot timeout key=%s req=%s waited_ms=%s pending_after_cleanup=%s; "
            "returning synthetic ABORT for this row only",
            self.role,
            key,
            req_id,
            self.timeout_ms,
            pending_count,
        )
        return {"t": MSG_ABORT, "r": req_id, "timeout": True, "timeout_ms": int(self.timeout_ms)}

    def _should_log_unmatched_reply(self, msg: dict) -> bool:
        if msg.get("t") != MSG_EOS_ACK:
            return True
        self._unmatched_eos_ack_log_count += 1
        if os.environ.get("TGSOPD_DEBUG"):
            return True
        return self._unmatched_eos_ack_log_count <= 3 or self._unmatched_eos_ack_log_count % 100 == 0

    def _recv_one_message(self, flags: int = 0) -> Optional[dict]:
        try:
            buf = self._sock.recv(flags=flags)
        except zmq.Again:
            return None
        except zmq.ZMQError:
            return None
        try:
            return decode_msg(buf)
        except Exception as e:
            logger.warning(f"[TGSOPD][{self.role}] decode failed: {e}")
            return None

    def _dispatch_reply(self, msg: dict) -> bool:
        t = msg.get("t")
        rid = msg.get("r")
        if os.environ.get("TGSOPD_DEBUG"):
            logger.warning(f"[recv][{self.role}] got msg type={msg.get('t')} rid={str(rid)[:8] if rid else None}")
        if rid is None:
            logger.warning(f"[TGSOPD][{self.role}] unrouted msg (no r): {msg}")
            return False
        if t == MSG_ABORT:
            slots = self._pop_pending_slots_for_abort(rid)
            if not slots:
                if self._buffer_unmatched_reply(msg):
                    logger.warning(f"[TGSOPD][{self.role}] buffered unmatched abort for req={rid}: {msg}")
                else:
                    logger.warning(f"[TGSOPD][{self.role}] unexpected abort for req={rid}: {msg}")
                return False
            for pending_slot in slots:
                pending_slot.reply = msg
                pending_slot.event.set()
            if os.environ.get("TGSOPD_DEBUG"):
                logger.warning(f"[recv][{self.role}] set abort for rid={str(rid)[:8]} slots={len(slots)}")
            return True
        route_key = self._route_key(msg)
        with self._pending_lock:
            pending_slot = self._pending.pop(route_key, None)
            late_after_timeout_ms = None if pending_slot is not None else self._consume_recent_timeout_key_locked(route_key)
        if pending_slot is None:
            if late_after_timeout_ms is not None:
                self._late_after_timeout_log_count += 1
                if self._late_after_timeout_log_count <= 16 or self._late_after_timeout_log_count % 100 == 0:
                    logger.warning(
                        f"[TGSOPD][{self.role}] late-after-timeout reply for key={route_key} "
                        f"late_ms={late_after_timeout_ms:.3f}: {msg} "
                        f"late_after_timeout_total={self._late_after_timeout_log_count}; dropping stale reply"
                    )
                return False
            if self._buffer_unmatched_reply(msg):
                if self._should_log_unmatched_reply(msg):
                    logger.warning(
                        f"[TGSOPD][{self.role}] buffered unmatched reply for key={route_key}: {msg} "
                        f"unmatched_buffered_total={self._unmatched_buffered_total} "
                        f"unmatched_dropped_total={self._unmatched_dropped_total}"
                    )
            else:
                logger.warning(f"[TGSOPD][{self.role}] unexpected reply for key={route_key}: {msg}")
            return False
        pending_slot.reply = msg
        if os.environ.get("TGSOPD_DEBUG"):
            logger.warning(f"[recv][{self.role}] set event for rid={str(rid)[:8]} slot_id={id(pending_slot)}")
        pending_slot.event.set()
        return True

    def _recv_loop(self):
        # SGLang scheduler 进程内，pyzmq Poller 在后台线程里偶发 native
        # segfault（栈顶在 zmq_poll/zmq_getsockopt）。后台线程只需要分发
        # ROUTER replies，改用非阻塞 recv + 短 sleep，避免触发该 native poll 路径。
        while not self._stop_flag.is_set():
            msg = self._recv_one_message(flags=zmq.NOBLOCK)
            if msg is None:
                time.sleep(0.001)
                continue
            self._dispatch_reply(msg)

    # ------------------------------------------------------------------
    # send + wait（按 req_id 路由）
    # ------------------------------------------------------------------
    def _send_async_with_key(self, key: Hashable, req_id: str, payload: bytes) -> _PendingSlot:
        """非阻塞发送：注册 slot + send，立即返回 slot。caller 后续调 :meth:`_wait_slot`。"""
        slot = _PendingSlot()
        buffered = self._pop_buffered_reply_for_key(key)
        if buffered is not None:
            slot.reply = buffered
            slot.event.set()
            return slot
        # 同一 req/step 的重复发送来自 SGLang logit processor 重入；复用已有 slot，
        # 但仍把 duplicate 消息发给 coordinator，便于 coordinator 幂等重发同一回复。
        with self._pending_lock:
            stale = self._pending.get(key)
            if stale is None:
                self._pending[key] = slot
            else:
                slot = stale
        with self._send_lock:
            try:
                self._sock.send(payload)
            except zmq.Again:
                with self._pending_lock:
                    if self._pending.get(key) is slot:
                        self._pending.pop(key, None)
                raise TimeoutError(f"TGSOPD channel SEND timeout for role={self.role} req={req_id}")
        return slot

    def _send_async(self, req_id: str, payload: bytes) -> _PendingSlot:
        return self._send_async_with_key(req_id, req_id, payload)

    def _wait_slot_inline(self, key: Hashable, slot: _PendingSlot, req_id: Optional[str] = None) -> dict:
        deadline = time.monotonic() + self.timeout_ms / 1000.0
        while True:
            buffered = self._pop_buffered_reply_for_key(key)
            if buffered is not None:
                with self._pending_lock:
                    if self._pending.get(key) is slot:
                        self._pending.pop(key, None)
                return buffered
            if slot.event.is_set():
                if slot.error is not None:
                    raise RuntimeError(f"TGSOPD channel error: {slot.error}")
                if slot.reply is not None:
                    return slot.reply
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if remaining_ms <= 0:
                with self._pending_lock:
                    self._pending.pop(key, None)
                    self._remember_timeout_key_locked(key)
                raise TimeoutError(
                    f"TGSOPD channel RECV timeout ({self.timeout_ms} ms) for role={self.role} req={req_id or key}"
                )
            if hasattr(zmq, "Poller"):
                poller = zmq.Poller()
                poller.register(self._sock, zmq.POLLIN)
                try:
                    events = dict(poller.poll(min(10, remaining_ms)))
                except zmq.ZMQError as e:
                    raise RuntimeError(f"TGSOPD channel error: {e}") from e
                if self._sock not in events:
                    continue
            else:
                time.sleep(min(0.01, remaining_ms / 1000.0))
            msg = self._recv_one_message(flags=zmq.NOBLOCK)
            if msg is not None:
                self._dispatch_reply(msg)

    def _wait_slot(self, key: Hashable, slot: _PendingSlot, req_id: Optional[str] = None) -> dict:
        if not self._start_recv_thread:
            return self._wait_slot_inline(key, slot, req_id=req_id)
        req_label = str(req_id or key)
        buffered = self._pop_buffered_reply_for_key(key)
        if buffered is not None:
            with self._pending_lock:
                if self._pending.get(key) is slot:
                    self._pending.pop(key, None)
            return buffered
        if os.environ.get("TGSOPD_DEBUG"):
            logger.warning(
                f"[wait][{self.role}] req={req_label[:8]} slot_id={id(slot)} "
                f"event.is_set()={slot.event.is_set()} before wait"
            )
        if not slot.event.wait(self.timeout_ms / 1000.0):
            buffered = self._pop_buffered_reply_for_key(key)
            if buffered is not None:
                with self._pending_lock:
                    if self._pending.get(key) is slot:
                        self._pending.pop(key, None)
                return buffered
            if slot.event.is_set() and slot.reply is not None:
                with self._pending_lock:
                    if self._pending.get(key) is slot:
                        self._pending.pop(key, None)
                return slot.reply
            with self._pending_lock:
                self._pending.pop(key, None)
            raise TimeoutError(
                f"TGSOPD channel RECV timeout ({self.timeout_ms} ms) for role={self.role} req={req_label}"
            )
        if slot.error is not None:
            raise RuntimeError(f"TGSOPD channel error: {slot.error}")
        return slot.reply

    def _send_wait(self, req_id: str, payload: bytes) -> dict:
        """blocking 兼容接口：内部走 async send + wait。"""
        slot = self._send_async(req_id, payload)
        return self._wait_slot(req_id, slot, req_id=req_id)

    def _send_wait_with_key(self, key: Hashable, req_id: str, payload: bytes) -> dict:
        slot = self._send_async_with_key(key, req_id, payload)
        return self._wait_slot(key, slot, req_id=req_id)

    def _send_nowait(self, payload: bytes):
        """发送 fire-and-forget 消息（如 BYE / EOS）。"""
        with self._send_lock:
            try:
                self._sock.send(payload)
            except zmq.Again as e:
                raise TimeoutError(f"TGSOPD channel SEND timeout for role={self.role}") from e
            except Exception as e:
                logger.warning(f"[TGSOPD][{self.role}] _send_nowait failed: {e}")
                raise

    def _strict_row_timeout_enabled(self) -> bool:
        """Whether strict LP batch waits should degrade a timed-out row only.

        The original strict per-token path is all-or-raise: a timeout indicates
        the student/teacher pipeline is no longer paired cleanly. Keep that as
        the default for the isolated strict baseline. The opt-in row-level mode
        is retained for debugging and does not affect draft/verify paths, which
        use the draft-specific channel methods.
        """
        return os.environ.get("TGSOPD_STRICT_ROW_TIMEOUT", "0") == "1"

    def _wait_slot_as_row(self, key: Hashable, req_id: str, slot: _PendingSlot) -> dict:
        try:
            return self._wait_slot(key, slot, req_id=req_id)
        except TimeoutError:
            return self._make_timeout_reply(key, req_id)

    def _wait_all_slots(self, slots: Sequence[tuple]) -> List[dict]:
        """Wait for multiple strict LP reply slots.

        Strict per-token keeps the landing/original all-or-raise behavior but
        waits batch rows concurrently so a slow row does not prevent the recv
        thread from satisfying other rows. Row-level timeout remains an explicit
        debug opt-in via ``TGSOPD_STRICT_ROW_TIMEOUT=1``.
        """
        if not self._strict_row_timeout_enabled():
            if len(slots) == 1:
                item = slots[0]
                if len(item) == 2:
                    req_id, slot = item
                    return [self._wait_slot(req_id, slot, req_id=req_id)]
                key, req_id, slot = item
                return [self._wait_slot(key, slot, req_id=req_id)]

            replies: List[Optional[dict]] = [None] * len(slots)
            first_error: Optional[BaseException] = None
            with ThreadPoolExecutor(max_workers=len(slots)) as pool:
                futures = {}
                for idx, item in enumerate(slots):
                    if len(item) == 2:
                        req_id, slot = item
                        futures[pool.submit(self._wait_slot, req_id, slot, req_id=req_id)] = idx
                    else:
                        key, req_id, slot = item
                        futures[pool.submit(self._wait_slot, key, slot, req_id=req_id)] = idx
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        replies[idx] = fut.result()
                    except BaseException as e:
                        if first_error is None:
                            first_error = e
            if first_error is not None:
                raise first_error
            return replies  # type: ignore[return-value]

        if len(slots) == 1:
            item = slots[0]
            if len(item) == 2:
                req_id, slot = item
                return [self._wait_slot_as_row(req_id, req_id, slot)]
            key, req_id, slot = item
            return [self._wait_slot_as_row(key, req_id, slot)]

        replies: List[Optional[dict]] = [None] * len(slots)
        first_error: Optional[BaseException] = None
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = {}
            for idx, item in enumerate(slots):
                if len(item) == 2:
                    req_id, slot = item
                    futures[pool.submit(self._wait_slot_as_row, req_id, req_id, slot)] = idx
                else:
                    key, req_id, slot = item
                    futures[pool.submit(self._wait_slot_as_row, key, req_id, slot)] = idx
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    replies[idx] = fut.result()
                except BaseException as e:
                    if first_error is None:
                        first_error = e
        if first_error is not None:
            raise first_error
        return replies  # type: ignore[return-value]


class StudentChannel(_DealerChannel):
    """学生侧通道：每步上报学生上一步采到的 token，拿教师 top-k。

    提供两套 API：

    - 阻塞 :meth:`exchange` （兼容、单 req 顺序场景）
    - 批量异步 :meth:`batch_exchange` （SGLang LP 推荐用法，避免 batch 内死锁）
    """

    def __init__(
        self,
        endpoint: str,
        worker_id: str,
        timeout_ms: int = 30000,
        start_recv_thread: bool = True,
    ):
        super().__init__(
            endpoint,
            role="student",
            worker_id=worker_id,
            timeout_ms=timeout_ms,
            start_recv_thread=start_recv_thread,
        )

    def _decode_topk_reply(self, req_id: str, reply: dict) -> TopKPayload:
        t = reply.get("t")
        if t == MSG_ABORT:
            return TopKPayload(top_k_ids=[], top_k_log_probs=[], is_timeout=bool(reply.get("timeout")))
        if t != MSG_TOP_K or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD student unexpected reply: {reply}")
        return TopKPayload(top_k_ids=list(reply["i"]), top_k_log_probs=list(reply["p"]))

    def _decode_draft_topk_reply(self, req_id: str, reply: dict) -> DraftTopKPayload:
        t = reply.get("t")
        if t == MSG_ABORT:
            raise TGSOPDDraftAbortedError(f"TGSOPD student draft aborted for req={req_id}: {reply}")
        if t != MSG_DRAFT_TOPK or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD student draft unexpected reply: {reply}")
        return DraftTopKPayload(
            top_k_ids_rows=[[int(x) for x in row] for row in reply["i"]],
            top_k_log_probs_rows=[[float(x) for x in row] for row in reply["p"]],
            metrics=dict(reply.get("m", {}) or {}),
        )

    def exchange(self, req_id: str, last_tok: int, step: int) -> TopKPayload:
        reply = self._send_wait(req_id, encode_student_step(req_id, last_tok, step))
        return self._decode_topk_reply(req_id, reply)

    def submit_draft(
        self,
        req_id: str,
        start_step: int,
        draft_token_ids: Sequence[int],
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> DraftSubmitHandle:
        key = (req_id, MSG_DRAFT_TOPK, int(start_step))
        slot = self._send_async_with_key(
            key, req_id, encode_student_draft(req_id, start_step, draft_token_ids, prefix_ids)
        )
        return DraftSubmitHandle(req_id=req_id, start_step=int(start_step), key=key, slot=slot)

    def wait_draft(self, handle: DraftSubmitHandle) -> DraftTopKPayload:
        if isinstance(handle.slot, _PendingSlot) and handle.slot.event.is_set() and handle.slot.reply is not None:
            return self._decode_draft_topk_reply(handle.req_id, handle.slot.reply)
        reply = self._wait_slot(handle.key, handle.slot, req_id=handle.req_id)
        return self._decode_draft_topk_reply(handle.req_id, reply)

    def exchange_draft(
        self,
        req_id: str,
        start_step: int,
        draft_token_ids: Sequence[int],
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> DraftTopKPayload:
        return self.wait_draft(self.submit_draft(req_id, start_step, draft_token_ids, prefix_ids))

    def batch_exchange(self, items: Sequence[tuple]) -> List[TopKPayload]:
        """items = ``[(req_id, last_tok, step), ...]``。先全部 send，再依次 wait。

        这样能避免 SGLang LP 内 bs 行串行 wait 造成的死锁——批内所有
        row 都已发出，coord 与对侧教师可以并发匹配。
        """
        # 1) 批量 send
        slots = []
        for req_id, last_tok, step in items:
            key = (req_id, MSG_TOP_K, int(step))
            slot = self._send_async_with_key(key, req_id, encode_student_step(req_id, last_tok, step))
            slots.append((key, req_id, slot))
        out: List[TopKPayload] = []
        for req_id, reply in zip(
            (req_id for req_id, _, _ in items),
            self._wait_all_slots(slots),
        ):
            out.append(self._decode_topk_reply(req_id, reply))
        return out

    def notify_eos(self, req_id: str):
        """fire-and-forget；coord 收到后会把对侧教师 abort。"""
        self._send_nowait(encode_eos(req_id))

    def notify_eos_and_wait(self, req_id: str):
        """通知 coord 学生结束，并等待 coord 确认 EOS 已被处理。"""
        key = (req_id, MSG_EOS_ACK)
        reply = self._send_wait_with_key(key, req_id, encode_eos(req_id))
        if reply.get("t") != MSG_EOS_ACK or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD student EOS unexpected reply: {reply}")


class TeacherChannel(_DealerChannel):
    """教师侧通道：每步发布教师 top-k，拿学生上一步的 forced token。"""

    def __init__(
        self,
        endpoint: str,
        worker_id: str,
        timeout_ms: int = 30000,
        start_recv_thread: bool = True,
    ):
        super().__init__(
            endpoint,
            role="teacher",
            worker_id=worker_id,
            timeout_ms=timeout_ms,
            start_recv_thread=start_recv_thread,
        )

    def _decode_forced_reply(self, req_id: str, reply: dict) -> ForcedReply:
        """返回 forced token / abort 状态，并携带 timeout 诊断。"""
        t = reply.get("t")
        if t == MSG_ABORT and reply.get("r") == req_id:
            return ForcedReply(-1, True, bool(reply.get("timeout")))
        if t != MSG_FORCED or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD teacher unexpected reply: {reply}")
        return ForcedReply(int(reply["f"]), False, False)

    def _decode_student_draft_reply(self, req_id: str, reply: dict) -> Tuple[List[int], bool]:
        t = reply.get("t")
        if t == MSG_ABORT and reply.get("r") == req_id:
            return [], True
        if t != MSG_STUDENT_DRAFT or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD teacher draft unexpected reply: {reply}")
        return [int(x) for x in reply["d"]], False

    def pull_student_draft(self) -> tuple[str, int, List[int], List[int], bool]:
        key = (self.worker_id, MSG_STUDENT_DRAFT)
        buffered = self._pop_buffered_reply(key)
        if buffered is not None:
            reply = buffered
        else:
            slot = self._send_async_with_key(key, self.worker_id, encode_teacher_draft_pull(self.worker_id))
            reply = self._wait_slot(key, slot, req_id=self.worker_id)
        t = reply.get("t")
        if t == MSG_ABORT:
            return "", 0, [], [], True
        if t != MSG_STUDENT_DRAFT:
            raise RuntimeError(f"TGSOPD teacher draft pull unexpected reply: {reply}")
        return (
            str(reply.get("q", reply["r"])),
            int(reply["s"]),
            [int(x) for x in reply.get("x", [])],
            [int(x) for x in reply["d"]],
            False,
        )

    def exchange(
        self,
        req_id: str,
        top_k_ids: Sequence[int],
        top_k_log_probs: Sequence[float],
        step: int,
    ) -> Tuple[int, bool]:
        slot = self._send_async_with_key(
            (req_id, MSG_FORCED, int(step)), req_id, encode_teacher_step(req_id, top_k_ids, top_k_log_probs, step)
        )
        reply = self._wait_slot((req_id, MSG_FORCED, int(step)), slot, req_id=req_id)
        forced_reply = self._decode_forced_reply(req_id, reply)
        return forced_reply.forced_tok, forced_reply.is_abort

    def exchange_draft(
        self,
        req_id: str,
        start_step: int,
        topk_rows: Sequence[Sequence[int]],
        logprob_rows: Sequence[Sequence[float]],
        metrics: Optional[dict[str, Any]] = None,
    ) -> Tuple[List[int], bool]:
        if self._ctx is None or self._sock is None:
            return [], True
        self._send_nowait(encode_teacher_draft(req_id, start_step, topk_rows, logprob_rows, metrics=metrics))
        return [], False

    def batch_exchange(self, items: Sequence[tuple]) -> List[ForcedReply]:
        """items = ``[(req_id, top_k_ids, top_k_log_probs, step), ...]``。"""
        slots = []
        for req_id, ids, lps, step in items:
            key = (req_id, MSG_FORCED, int(step))
            slot = self._send_async_with_key(key, req_id, encode_teacher_step(req_id, ids, lps, step))
            slots.append((key, req_id, slot))
        out: List[ForcedReply] = []
        for req_id, reply in zip(
            (req_id for req_id, _, _, _ in items),
            self._wait_all_slots(slots),
        ):
            out.append(self._decode_forced_reply(req_id, reply))
        return out
