# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Ray actor that wraps dual SGLang engines for native TGSOPD paired decode.

This actor solves the "signal only works in main thread" problem: SGLang
Engine registers signal handlers in its main thread, but Relax's rollout
custom generate function runs inside ``asyncio.to_thread``, which is NOT
the main thread.  By creating teacher/student engines inside a dedicated
Ray actor, the engines get their own process with its own main thread.

GPU assignment
--------------

**Same-GPU (smoke / small models):** set ``teacher_gpu_id == student_gpu_id``.
Both engines share one GPU via low ``mem_fraction_static``.  The actor is
created with ``num_gpus=1``.

**Separate-GPU (production / large teacher):** set ``teacher_gpu_id !=
student_gpu_id``.  Each engine gets its own GPU via SGLang's
``base_gpu_id``.  The actor is created with ``num_gpus=2`` (or higher,
depending on the distinct GPU count).

The paired decode loop runs entirely inside the actor so the caller only
pays one RPC round-trip per sample, not per decode step.
"""

from __future__ import annotations

from typing import Any

import ray

from relax.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _draft_replay_result_to_dict(result: Any) -> dict[str, Any]:
    """Convert a student draft-replay result dataclass into a JSON-safe dict."""
    return {
        "prompt_ids": list(result.prompt_ids),
        "generated_ids": list(result.generated_ids),
        "student_logprobs": list(result.student_logprobs),
        "teacher_topk_token_ids": [list(row) for row in result.teacher_topk_token_ids],
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "acceptance_rate": float(result.acceptance_rate),
        "drafted_tokens": int(result.drafted_tokens),
        "accepted_tokens": int(result.accepted_tokens),
        "recovery_tokens": int(result.recovery_tokens),
        "rejected_chunks": int(result.rejected_chunks),
        "traces": [
            {
                "chunk_index": int(t.chunk_index),
                "prefix_ids": list(t.prefix_ids),
                "candidate_token_ids": list(t.candidate_token_ids),
                "accepted_token_ids": list(t.accepted_token_ids),
                "rejected_token_id": None if t.rejected_token_id is None else int(t.rejected_token_id),
                "recovery_token_id": None if t.recovery_token_id is None else int(t.recovery_token_id),
                "teacher_topk_token_ids": [list(row) for row in t.teacher_topk_token_ids],
                "student_draft_logprobs": list(t.student_draft_logprobs),
                "accepted_logprobs": list(t.accepted_logprobs),
                "recovery_logprob": None if t.recovery_logprob is None else float(t.recovery_logprob),
                "student_draft_ms": float(t.student_draft_ms),
                "teacher_replay_ms": float(t.teacher_replay_ms),
                "recovery_ms": float(t.recovery_ms),
            }
            for t in result.traces
        ],
    }


@ray.remote(num_gpus=1)
class TGSOPDNativeEngineActor:
    """Ray actor owning teacher + student SGLang engines for paired decode.

    Parameters
    ----------
    teacher_model_path:
        HF model path for the teacher.
    student_model_path:
        HF model path for the student.
    engine_config:
        Base SGLang Engine kwargs shared by both engines (mem_fraction, backends, etc.).
    teacher_gpu_id:
        GPU device id for the teacher engine (SGLang ``base_gpu_id``).  Default 0.
    student_gpu_id:
        GPU device id for the student engine (SGLang ``base_gpu_id``).  Default 0.
    """

    def __init__(
        self,
        teacher_model_path: str,
        student_model_path: str,
        engine_config: dict[str, Any],
        teacher_gpu_id: int = 0,
        student_gpu_id: int = 0,
    ):
        import sglang as sgl

        self._teacher_gpu_id = teacher_gpu_id
        self._student_gpu_id = student_gpu_id
        distinct_gpus = len({teacher_gpu_id, student_gpu_id})

        logger.info(
            "[TGSOPD][actor] initialising SGLang engines: "
            f"teacher={teacher_model_path} (GPU {teacher_gpu_id}), "
            f"student={student_model_path} (GPU {student_gpu_id}), "
            f"distinct_gpus={distinct_gpus}"
        )

        teacher_kwargs: dict[str, Any] = dict(engine_config)
        teacher_kwargs["base_gpu_id"] = teacher_gpu_id
        self._teacher = sgl.Engine(model_path=teacher_model_path, **teacher_kwargs)
        logger.info(f"[TGSOPD][actor] teacher engine ready on GPU {teacher_gpu_id}")

        student_kwargs: dict[str, Any] = dict(engine_config)
        student_kwargs["base_gpu_id"] = student_gpu_id
        self._student = sgl.Engine(model_path=student_model_path, **student_kwargs)
        logger.info(f"[TGSOPD][actor] student engine ready on GPU {student_gpu_id}")

        self._teacher_model_path = teacher_model_path
        self._student_model_path = student_model_path
        self._engine_config = engine_config
        logger.info("[TGSOPD][actor] both engines initialised")

    def paired_decode(
        self,
        prompt: str,
        prompt_ids: list[int],
        top_k: int,
        max_new_tokens: int,
        eos_token_id: int | None,
    ) -> dict[str, Any]:
        """Run the full paired decode loop and return a JSON-safe result dict."""
        from sglang.srt.tgsopd.engine_paired_decode import (
            SGLangEngineTGSOPDConfig,
            run_sglang_engine_paired_decode_with_engines,
        )

        config = SGLangEngineTGSOPDConfig(
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            mem_fraction_static=self._engine_config.get("mem_fraction_static", 0.20),
            attention_backend=self._engine_config.get("attention_backend", "triton"),
            sampling_backend=self._engine_config.get("sampling_backend", "pytorch"),
            moe_runner_backend=self._engine_config.get("moe_runner_backend", "triton"),
            fp8_gemm_runner_backend=self._engine_config.get("fp8_gemm_runner_backend", "triton"),
            max_total_tokens=self._engine_config.get("max_total_tokens", 2048),
            eos_token_id=eos_token_id,
        )
        _ = prompt  # kept for debugging / future use

        result = run_sglang_engine_paired_decode_with_engines(
            teacher=self._teacher,
            student=self._student,
            prompt_ids=prompt_ids,
            config=config,
        )

        return {
            "prompt_ids": result.prompt_ids,
            "generated_ids": result.generated_ids,
            "student_logprobs": result.student_logprobs,
            "total_tokens_per_second": result.total_tokens_per_second,
            "traces": [
                {
                    "step": t.step,
                    "prefix_ids": t.prefix_ids,
                    "teacher_topk_token_ids": t.teacher_topk_token_ids,
                    "sampled_token_id": t.sampled_token_id,
                    "student_logprob": t.student_logprob,
                    "teacher_generate_ms": t.teacher_generate_ms,
                    "student_generate_ms": t.student_generate_ms,
                }
                for t in result.traces
            ],
        }

    def student_draft_replay_decode(
        self,
        prompt: str,
        prompt_ids: list[int],
        top_k: int,
        max_new_tokens: int,
        eos_token_id: int | None,
        draft_temperature: float = 1.0,
        draft_top_p: float = 1.0,
        draft_top_k: int = -1,
        student_draft_len: int = 4,
    ) -> dict[str, Any]:
        """Run student-draft + teacher forced-replay TGSOPD decode."""
        from sglang.srt.tgsopd.engine_student_draft_replay_decode import (
            SGLangEngineStudentDraftReplayTGSOPDConfig,
            run_sglang_engine_student_draft_replay_tgsopd_with_engines,
        )

        _ = prompt
        config = SGLangEngineStudentDraftReplayTGSOPDConfig(
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            student_draft_len=student_draft_len,
            eos_token_id=eos_token_id,
            draft_temperature=draft_temperature,
            draft_top_p=draft_top_p,
            draft_top_k=draft_top_k,
        )
        result = run_sglang_engine_student_draft_replay_tgsopd_with_engines(
            teacher=self._teacher,
            student=self._student,
            prompt_ids=prompt_ids,
            config=config,
        )
        return _draft_replay_result_to_dict(result)

    def shutdown(self) -> None:
        logger.info("[TGSOPD][actor] shutting down engines")
        try:
            self._student.shutdown()
        except Exception:
            logger.warning("[TGSOPD][actor] error shutting down student engine", exc_info=True)
        try:
            self._teacher.shutdown()
        except Exception:
            logger.warning("[TGSOPD][actor] error shutting down teacher engine", exc_info=True)


def _make_engine_config_dict(args: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
    """Build the subset of SGLang Engine kwargs shared by both engines."""
    return {
        "tp_size": 1,
        "mem_fraction_static": float(getattr(args, "tgsopd_native_mem_fraction_static", 0.20)),
        "disable_radix_cache": True,
        "attention_backend": str(getattr(args, "tgsopd_native_attention_backend", "triton")),
        "sampling_backend": str(getattr(args, "tgsopd_native_sampling_backend", "pytorch")),
        "moe_runner_backend": str(getattr(args, "tgsopd_native_moe_runner_backend", "triton")),
        "fp8_gemm_runner_backend": str(getattr(args, "tgsopd_native_fp8_gemm_runner_backend", "triton")),
        "disable_flashinfer_autotune": True,
        "log_level": "warning",
        "max_total_tokens": int(getattr(args, "tgsopd_native_max_total_tokens", 2048)),
    }


def _resolve_native_engine_num_gpus(teacher_gpu_id: int, student_gpu_id: int) -> int:
    """Return the number of distinct GPUs needed by the actor."""
    return len({teacher_gpu_id, student_gpu_id})
