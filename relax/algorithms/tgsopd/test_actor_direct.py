#!/usr/bin/env python3
"""Direct test of TGSOPDNativeEngineActor without the full Relax pipeline.

Usage:
    CUDA_VISIBLE_DEVICES=0,1 python relax/algorithms/tgsopd/test_actor_direct.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
sys.path.insert(0, "/workspace/sglang-tgsopd/python")

import ray

ray.init(address="auto", ignore_reinit_error=True)

from relax.algorithms.tgsopd.native_engine_actor import TGSOPDNativeEngineActor, _make_engine_config_dict


def main():
    teacher_model = "/workspace/JustRL-DeepSeek-1.5B"
    student_model = "/workspace/Qwen3-1.7B-Base"
    prompt = "Solve 1+1. Answer briefly."

    from argparse import Namespace

    args = Namespace(
        tgsopd_native_mem_fraction_static=0.20,
        tgsopd_native_attention_backend="triton",
        tgsopd_native_sampling_backend="pytorch",
        tgsopd_native_moe_runner_backend="triton",
        tgsopd_native_fp8_gemm_runner_backend="triton",
        tgsopd_native_max_total_tokens=2048,
    )

    engine_config = _make_engine_config_dict(args, {"max_new_tokens": 4})

    print(f"[test] creating actor with teacher={teacher_model} student={student_model} GPU 1")
    start = time.time()

    runtime_env = {
        "env_vars": {
            "FLASHINFER_DISABLE_VERSION_CHECK": "1",
            "PYTHONPATH": "/workspace/Relax:/workspace/sglang-tgsopd/python",
        }
    }
    actor_cls = TGSOPDNativeEngineActor.options(num_gpus=1, runtime_env=runtime_env)
    actor = actor_cls.remote(
        teacher_model_path=teacher_model,
        student_model_path=student_model,
        engine_config=engine_config,
        teacher_gpu_id=0,
        student_gpu_id=0,
    )

    from sglang.srt.utils.hf_transformers_utils import get_tokenizer
    tokenizer = get_tokenizer(student_model)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    print(f"[test] actor created in {time.time() - start:.1f}s, calling paired_decode...")
    result_dict = ray.get(actor.paired_decode.remote(
        prompt=prompt,
        prompt_ids=prompt_ids,
        top_k=16,
        max_new_tokens=4,
        eos_token_id=None,
    ), timeout=300)

    elapsed = time.time() - start
    print(f"[test] completed in {elapsed:.1f}s")
    print(f"[test] generated_ids={result_dict['generated_ids']}")
    for trace in result_dict["traces"]:
        print(f"  step={trace['step']} sampled={trace['sampled_token_id']} "
              f"in_topk={trace['sampled_token_id'] in trace['teacher_topk_token_ids']} "
              f"teacher_ms={trace['teacher_generate_ms']:.1f} "
              f"student_ms={trace['student_generate_ms']:.1f}")

    ray.get(actor.shutdown.remote(), timeout=30)
    print("[test] done")


if __name__ == "__main__":
    main()
