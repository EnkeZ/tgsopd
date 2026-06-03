# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 通信通道抽象。

设计目标
========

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("TGSOPD_LOG_LEVEL", "WARN"))

try:
    import zmq
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "TGSOPD requires `pyzmq`. Please `pip install pyzmq`."
    ) from e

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
MSG_EOS = "EOS"  # student 通知 coord 提前结束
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


def encode_student_step(req_id: str, last_tok: int, step: int) -> bytes:
    return _packb({"t": MSG_STUDENT_STEP, "r": req_id, "l": int(last_tok), "s": int(step)})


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
            "i": list(int(x) for x in top_k_ids),
            "p": [float(x) for x in top_k_log_probs],
            "s": int(step),
        }
    )


def encode_eos(req_id: str) -> bytes:
    return _packb({"t": MSG_EOS, "r": req_id})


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
            "i": list(int(x) for x in top_k_ids),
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

    - 一个 socket、一个后台 recv 线程。
    - send 由调用方持锁串行执行；recv 由后台线程异步分发。
    """

    def __init__(
        self,
        endpoint: str,
        role: str,
        worker_id: str,
        timeout_ms: int = 30000,
    ):
        self.endpoint = endpoint
        self.role = role
        self.worker_id = worker_id
        self.timeout_ms = int(timeout_ms)
        self._ctx: Optional["zmq.Context"] = None
        self._sock: Optional["zmq.Socket"] = None
        self._send_lock = threading.Lock()
        self._pending: dict[str, _PendingSlot] = {}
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
        # 注意：不要在 socket 上设 RCVTIMEO，否则 background poll 会一直 raise
        sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        sock.connect(self.endpoint)
        self._sock = sock
        sock.send(encode_hello(self.role, self.worker_id))
        self._connected = True
        # 起 recv 线程
        self._stop_flag.clear()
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
        # 关 socket（会让 recv 线程退出）
        try:
            self._sock.close(linger=0)
        except Exception:
            pass
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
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
    def _recv_loop(self):
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        while not self._stop_flag.is_set():
            try:
                events = dict(poller.poll(10))
            except zmq.ZMQError:
                break
            if self._sock not in events:
                continue
            try:
                buf = self._sock.recv(flags=zmq.NOBLOCK)
            except (zmq.Again, zmq.ZMQError):
                continue
            try:
                msg = decode_msg(buf)
            except Exception as e:
                logger.warning(f"[TGSOPD][{self.role}] decode failed: {e}")
                continue
            rid = msg.get("r")
            if os.environ.get("TGSOPD_DEBUG"):
                logger.warning(
                    f"[recv][{self.role}] got msg type={msg.get('t')} "
                    f"rid={str(rid)[:8] if rid else None}"
                )
            if rid is None:
                logger.warning(f"[TGSOPD][{self.role}] unrouted msg (no r): {msg}")
                continue
            with self._pending_lock:
                slot = self._pending.pop(rid, None)
            if slot is None:
                logger.warning(f"[TGSOPD][{self.role}] unexpected reply for rid={rid}: {msg}")
                continue
            slot.reply = msg
            if os.environ.get("TGSOPD_DEBUG"):
                logger.warning(
                    f"[recv][{self.role}] set event for rid={str(rid)[:8]} slot_id={id(slot)}"
                )
            slot.event.set()

    # ------------------------------------------------------------------
    # send + wait（按 req_id 路由）
    # ------------------------------------------------------------------
    def _send_async(self, req_id: str, payload: bytes) -> _PendingSlot:
        """非阻塞发送：注册 slot + send，立即返回 slot。caller 后续调 :meth:`_wait_slot`。

        如果同 req_id 已有 pending slot（极端 race：上次 wait_slot 还没返回时被
        新 send 抢先），用新 slot 替换旧 slot；旧 slot 的等待者会自然 timeout。
        """
        slot = _PendingSlot()
        with self._pending_lock:
            stale = self._pending.get(req_id)
            if stale is not None:
                # 标记旧 slot 错误，唤醒其等待者
                stale.error = f"superseded by new send for {req_id}"
                stale.event.set()
            self._pending[req_id] = slot
        with self._send_lock:
            try:
                self._sock.send(payload)
            except zmq.Again:
                with self._pending_lock:
                    self._pending.pop(req_id, None)
                raise TimeoutError(
                    f"TGSOPD channel SEND timeout for role={self.role} req={req_id}"
                )
        return slot

    def _wait_slot(self, req_id: str, slot: _PendingSlot) -> dict:
        if os.environ.get("TGSOPD_DEBUG"):
            logger.warning(
                f"[wait][{self.role}] req={req_id[:8]} slot_id={id(slot)} "
                f"event.is_set()={slot.event.is_set()} before wait"
            )
        if not slot.event.wait(self.timeout_ms / 1000.0):
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(
                f"TGSOPD channel RECV timeout ({self.timeout_ms} ms) for "
                f"role={self.role} req={req_id}"
            )
        if slot.error is not None:
            raise RuntimeError(f"TGSOPD channel error: {slot.error}")
        return slot.reply

    def _send_wait(self, req_id: str, payload: bytes) -> dict:
        """blocking 兼容接口：内部走 async send + wait。"""
        slot = self._send_async(req_id, payload)
        return self._wait_slot(req_id, slot)

    def _send_nowait(self, payload: bytes):
        """发送 fire-and-forget 消息（如 BYE / EOS）。"""
        with self._send_lock:
            try:
                self._sock.send(payload)
            except Exception as e:
                logger.warning(f"[TGSOPD][{self.role}] _send_nowait failed: {e}")

    def _wait_all_slots(self, slots: Sequence[tuple]) -> List[dict]:
        """Wait for multiple reply slots concurrently (batch-safe, lower tail latency)."""
        if len(slots) == 1:
            req_id, slot = slots[0]
            return [self._wait_slot(req_id, slot)]

        replies: List[Optional[dict]] = [None] * len(slots)
        first_error: Optional[BaseException] = None
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = {
                pool.submit(self._wait_slot, req_id, slot): idx
                for idx, (req_id, slot) in enumerate(slots)
            }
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

    def __init__(self, endpoint: str, worker_id: str, timeout_ms: int = 30000):
        super().__init__(endpoint, role="student", worker_id=worker_id, timeout_ms=timeout_ms)

    def _decode_topk_reply(self, req_id: str, reply: dict) -> TopKPayload:
        t = reply.get("t")
        if t == MSG_ABORT:
            return TopKPayload(top_k_ids=[], top_k_log_probs=[])
        if t != MSG_TOP_K or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD student unexpected reply: {reply}")
        return TopKPayload(top_k_ids=list(reply["i"]), top_k_log_probs=list(reply["p"]))

    def exchange(self, req_id: str, last_tok: int, step: int) -> TopKPayload:
        reply = self._send_wait(req_id, encode_student_step(req_id, last_tok, step))
        return self._decode_topk_reply(req_id, reply)

    def batch_exchange(self, items: Sequence[tuple]) -> List[TopKPayload]:
        """items = ``[(req_id, last_tok, step), ...]``。先全部 send，再依次 wait。

        这样能避免 SGLang LP 内 bs 行串行 wait 造成的死锁——批内所有
        row 都已发出，coord 与对侧教师可以并发匹配。
        """
        # 1) 批量 send
        slots = []
        for req_id, last_tok, step in items:
            slot = self._send_async(req_id, encode_student_step(req_id, last_tok, step))
            slots.append((req_id, slot))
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


class TeacherChannel(_DealerChannel):
    """教师侧通道：每步发布教师 top-k，拿学生上一步的 forced token。"""

    def __init__(self, endpoint: str, worker_id: str, timeout_ms: int = 30000):
        super().__init__(endpoint, role="teacher", worker_id=worker_id, timeout_ms=timeout_ms)

    def _decode_forced_reply(self, req_id: str, reply: dict) -> Tuple[int, bool]:
        """返回 ``(forced_tok, is_abort)``。"""
        t = reply.get("t")
        if t == MSG_ABORT and reply.get("r") == req_id:
            return -1, True
        if t != MSG_FORCED or reply.get("r") != req_id:
            raise RuntimeError(f"TGSOPD teacher unexpected reply: {reply}")
        return int(reply["f"]), False

    def exchange(
        self,
        req_id: str,
        top_k_ids: Sequence[int],
        top_k_log_probs: Sequence[float],
        step: int,
    ) -> Tuple[int, bool]:
        reply = self._send_wait(
            req_id, encode_teacher_step(req_id, top_k_ids, top_k_log_probs, step)
        )
        return self._decode_forced_reply(req_id, reply)

    def batch_exchange(self, items: Sequence[tuple]) -> List[Tuple[int, bool]]:
        """items = ``[(req_id, top_k_ids, top_k_log_probs, step), ...]``。"""
        slots = []
        for req_id, ids, lps, step in items:
            slot = self._send_async(req_id, encode_teacher_step(req_id, ids, lps, step))
            slots.append((req_id, slot))
        out: List[Tuple[int, bool]] = []
        for req_id, reply in zip(
            (req_id for req_id, _, _, _ in items),
            self._wait_all_slots(slots),
        ):
            out.append(self._decode_forced_reply(req_id, reply))
        return out
