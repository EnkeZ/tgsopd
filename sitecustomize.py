# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Process-wide startup patches for local Relax/TGSOPD runs.

This module is imported automatically by Python when the Relax checkout is on
PYTHONPATH. Keep patches opt-in and defensive because it also runs in Ray
workers and sidecar processes.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys


_PATCHED = False
_IMPORT_HOOK_INSTALLED = False
_TARGET_MODULE = "sglang.srt.mem_cache.common"


def _patch_sglang_cache_write_cpu_prefix_fallback(cache_common) -> None:
    """Avoid SGLang's Triton cache-write path when any pointer tensor is on CPU.

    Some long TGSOPD rollout requests can enter SGLang's
    ``write_cache_indices`` with CPU ``prefix_indices`` tensors while the
    configured attention backend still reports Triton support. Launching the
    Triton kernel with those CPU pointers raises
    ``ValueError: Pointer argument cannot be accessed from Triton`` and kills
    the scheduler. The upstream function already has a torch fallback for
    non-Triton backends; this patch uses that same fallback whenever the kernel
    inputs are not all CUDA tensors.
    """

    global _PATCHED
    if _PATCHED or os.getenv("TGSOPD_PATCH_SGLANG_CACHE_WRITE", "0") != "1":
        return

    try:
        from sglang.srt.server_args import get_global_server_args
        from sglang.srt.utils.common import support_triton
        import torch
    except Exception:
        return

    original = getattr(cache_common, "write_cache_indices", None)
    triton_kernel = getattr(cache_common, "write_req_to_token_pool_triton", None)
    if original is None or triton_kernel is None:
        return

    def write_cache_indices(
        out_cache_loc,
        req_pool_indices_tensor,
        req_pool_indices_cpu,
        prefix_lens_tensor,
        prefix_lens_cpu,
        seq_lens_tensor,
        seq_lens_cpu,
        extend_lens_tensor,
        extend_lens_cpu,
        prefix_tensors,
        req_to_token_pool,
    ):
        try:
            attention_backend = get_global_server_args().attention_backend
            use_triton_write = (
                support_triton(attention_backend)
                and req_to_token_pool.req_to_token.is_cuda
                and req_pool_indices_tensor.is_cuda
                and prefix_lens_tensor.is_cuda
                and seq_lens_tensor.is_cuda
                and extend_lens_tensor.is_cuda
                and out_cache_loc.is_cuda
                and all(t.is_cuda for t in prefix_tensors)
            )
        except Exception:
            use_triton_write = False

        if use_triton_write:
            prefix_pointers = torch.tensor(
                [t.data_ptr() for t in prefix_tensors],
                device=req_to_token_pool.device,
                dtype=torch.uint64,
            )
            triton_kernel[(req_pool_indices_tensor.shape[0],)](
                req_to_token_pool.req_to_token,
                req_pool_indices_tensor,
                prefix_pointers,
                prefix_lens_tensor,
                seq_lens_tensor,
                extend_lens_tensor,
                out_cache_loc,
                req_to_token_pool.req_to_token.shape[1],
            )
            return

        pt = 0
        for i in range(req_pool_indices_cpu.shape[0]):
            req_idx = req_pool_indices_cpu[i].item()
            prefix_len = prefix_lens_cpu[i].item()
            seq_len = seq_lens_cpu[i].item()
            extend_len = extend_lens_cpu[i].item()

            req_to_token_pool.write(
                (req_idx, slice(0, prefix_len)),
                prefix_tensors[i],
            )
            req_to_token_pool.write(
                (req_idx, slice(prefix_len, seq_len)),
                out_cache_loc[pt : pt + extend_len],
            )
            pt += extend_len

    cache_common.write_cache_indices = write_cache_indices
    _PATCHED = True


class _SglangCacheWritePatchLoader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def create_module(self, spec):
        if hasattr(self.wrapped, "create_module"):
            return self.wrapped.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        self.wrapped.exec_module(module)
        _patch_sglang_cache_write_cpu_prefix_fallback(module)


class _SglangCacheWritePatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        spec.loader = _SglangCacheWritePatchLoader(spec.loader)
        return spec


def _install_sglang_cache_write_patch_hook() -> None:
    global _IMPORT_HOOK_INSTALLED
    if os.getenv("TGSOPD_PATCH_SGLANG_CACHE_WRITE", "0") != "1" or _IMPORT_HOOK_INSTALLED:
        return
    if _TARGET_MODULE in sys.modules:
        _patch_sglang_cache_write_cpu_prefix_fallback(sys.modules[_TARGET_MODULE])
        return
    sys.meta_path.insert(0, _SglangCacheWritePatchFinder())
    _IMPORT_HOOK_INSTALLED = True


_install_sglang_cache_write_patch_hook()
