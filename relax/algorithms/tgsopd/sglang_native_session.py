# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SGLang-native session client for TGSOPD Phase 1B KV-resident student draft.

Uses SGLang's existing Session/SessionController/SessionAwareCache via the
standard ``/generate`` endpoint with ``session_params``.
"""

from __future__ import annotations

from typing import Any


def build_open_session_payload(session_id: str, capacity_of_str_len: int = 8192) -> dict[str, Any]:
    """Build the payload for ``POST /open_session``."""
    return {
        "session_id": str(session_id),
        "capacity_of_str_len": int(capacity_of_str_len),
    }


def build_close_session_payload(session_id: str) -> dict[str, Any]:
    """Build the payload for ``POST /close_session``."""
    return {"session_id": str(session_id)}


async def open_native_session(
    worker_url: str,
    post_fn: Any,
    *,
    session_id: str,
    capacity_of_str_len: int = 8192,
) -> None:
    """Open a native SGLang session on the student worker.

    Must be called before the first draft chunk that uses ``session_params``.
    """
    payload = build_open_session_payload(session_id, capacity_of_str_len)
    url = worker_url.rstrip("/") + "/open_session"
    response = await post_fn(url, payload, headers=None)
    # SGLang returns OpenSessionReqOutput: {"session_id": "...", "success": true}
    # or sometimes just the session_id string on older versions.
    ok = True
    if isinstance(response, dict):
        ok = bool(response.get("success", response.get("session_id") is not None))
    if not ok:
        raise RuntimeError(
            f"Failed to open native session {session_id} on {url}: {response}"
        )


async def close_native_session(
    worker_url: str,
    post_fn: Any,
    *,
    session_id: str,
) -> None:
    """Close a native SGLang session, releasing KV cache resources."""
    payload = build_close_session_payload(session_id)
    url = worker_url.rstrip("/") + "/close_session"
    try:
        await post_fn(url, payload, headers=None)
    except Exception:
        pass


def build_session_draft_payload(
    *,
    is_first: bool,
    session_id: str,
    last_rid: str | None,
    prefix_ids: list[int],
    draft_len: int,
    sampling_params: dict[str, Any],
    rid: str | None = None,
    append_input_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Build a /generate payload for a session-aware draft chunk.

    First chunk: normal prefill with session_params.id (no rid → SGLang creates root).
    Append chunk: session_params.rid points to previous req's RID and sends a batched
    empty input_ids sentinel because SGLang's HTTP validation rejects a single-example
    empty list before Session.create_req() can append from the previous request.
    """
    sp: dict[str, Any] = {
        "max_new_tokens": int(draft_len),
        "temperature": float(sampling_params.get("temperature", 1.0)),
        "top_p": float(sampling_params.get("top_p", 1.0)),
        "top_k": int(sampling_params.get("top_k", -1)),
    }
    if sampling_params.get("custom_params"):
        sp["custom_params"] = dict(sampling_params["custom_params"])

    session_params_data: dict[str, Any] = {
        "id": str(session_id),
        "replace": False,
    }
    if not is_first and last_rid is not None:
        session_params_data["rid"] = str(last_rid)

    payload_rid = rid or (f"{session_id}:chunk-0" if is_first else f"{session_id}:chunk-{last_rid}")

    payload: dict[str, Any] = {
        "sampling_params": sp,
        "return_logprob": True,
        "session_params": session_params_data,
        "rid": payload_rid,
    }

    if is_first:
        payload["input_ids"] = [int(t) for t in prefix_ids]
    else:
        append_ids = [int(t) for t in (append_input_ids or [])]
        payload["input_ids"] = append_ids if append_ids else [[]]

    return payload


def normalize_generate_response(response: dict[str, Any] | list[Any]) -> dict[str, Any]:
    if isinstance(response, list):
        return response[0] if response and isinstance(response[0], dict) else {}
    return response


def extract_output_ids_and_logprobs(
    response: dict[str, Any] | list[Any],
) -> tuple[list[int], list[float]]:
    """Extract output token ids and logprobs from a standard /generate response."""
    response = normalize_generate_response(response)
    output_ids = response.get("output_ids") or []
    logprobs: list[float] = []
    token_logprobs = (response.get("meta_info") or {}).get("output_token_logprobs") or []
    for item in token_logprobs:
        if isinstance(item, dict):
            lp = item.get("logprob", item.get("log_prob"))
            if lp is not None:
                logprobs.append(float(lp))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            logprobs.append(float(item[0]))
    return [int(t) for t in output_ids], logprobs


def _env_flag(name: str, default: bool = False) -> bool:
    import os

    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _flag_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def is_native_session_enabled(args: Any) -> bool:
    if args is not None:
        explicit = getattr(args, "tgsopd_native_session", None)
        if explicit is not None:
            return _flag_value(explicit)
        if bool(getattr(args, "tgsopd_native_chunk_paired", False)):
            requested = str(getattr(args, "tgsopd_native_chunk_student_session", "off") or "off")
            if requested == "sglang-native":
                return True
    return _env_flag("TGSOPD_NATIVE_SESSION", default=False)
