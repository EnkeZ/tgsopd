# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang launch wrapper that applies Relax/TGSOPD teacher-side patches."""

from __future__ import annotations

import asyncio
import os
import sys
import warnings

from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()


def _patched_init_tokenizer_manager(server_args, port_args):
    from relax.algorithms.tgsopd.sglang_ids_only_patch import apply_patch as apply_ids_only_patch
    from sglang.srt.entrypoints.http_server import init_tokenizer_manager

    apply_ids_only_patch()
    return init_tokenizer_manager(server_args, port_args)


def run_server(server_args):
    if server_args.encoder_only:
        if server_args.grpc_mode:
            from sglang.srt.disaggregation.encode_grpc_server import serve_grpc_encoder

            asyncio.run(serve_grpc_encoder(server_args))
        else:
            from sglang.srt.disaggregation.encode_server import launch_server

            launch_server(server_args)
    elif server_args.grpc_mode:
        from sglang.srt.entrypoints.grpc_server import serve_grpc

        asyncio.run(serve_grpc(server_args))
    elif server_args.use_ray:
        from sglang.srt.ray.http_server import launch_server

        launch_server(server_args)
    else:
        from sglang.srt.entrypoints.http_server import launch_server

        launch_server(server_args, init_tokenizer_manager_func=_patched_init_tokenizer_manager)


def main() -> None:
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,
        stacklevel=1,
    )
    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
