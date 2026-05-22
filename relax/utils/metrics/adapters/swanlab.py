# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SwanLab adapter for Relax tracking.

SwanLab (https://swanlab.cn) 是一个国产的实验跟踪工具，API 与 W&B 高度兼容。
本 adapter 仿 :mod:`relax.utils.metrics.adapters.wandb` 实现，提供同样的两个
入口：

- :func:`init_swanlab_primary`: 主进程（Controller / Actor rank 0 等）初始化
  ``swanlab.init`` 并创建实验。
- :func:`init_swanlab_secondary`: 其他进程（Ray worker、rollout 子进程等）的
  no-op（SwanLab 暂不支持类似 wandb 的 multi-process shared-mode；非主进程
  通过 metrics service 把数据汇总到主进程后再 log）。

启用方式（CLI）::

    --use-swanlab
    --swanlab-project ProjName
    --swanlab-experiment-name exp_2026_05_22
    --swanlab-api-key xxxxxxx          # 或通过 env SWANLAB_API_KEY
    --swanlab-mode cloud               # cloud / local / disabled
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _compute_config_for_logging(args) -> dict:
    output = deepcopy(args.__dict__)
    whitelist_env_vars = ["SLURM_JOB_ID"]
    output["env_vars"] = {k: v for k, v in os.environ.items() if k in whitelist_env_vars}
    return output


def init_swanlab_primary(args, **_kwargs: Any) -> None:
    """主进程 init swanlab 实验。

    Args:
        args: argparse.Namespace，至少含 ``use_swanlab``。
    """
    if not getattr(args, "use_swanlab", False):
        args.swanlab_run_id = None
        return

    try:
        import swanlab  # 延迟 import，没装时不影响其他 logger
    except ImportError:
        logger.error(
            "SwanLab is not installed. Please `pip install swanlab` or "
            "disable --use-swanlab."
        )
        args.swanlab_run_id = None
        return

    # 1. API key（如果配置了）
    api_key = getattr(args, "swanlab_api_key", None) or os.environ.get("SWANLAB_API_KEY")
    if api_key:
        # swanlab.login() 不强制；只有 cloud mode 需要
        try:
            swanlab.login(api_key=api_key, save=False)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"swanlab.login failed: {e}; will fall back to anonymous/local mode")

    # 2. mode
    mode = getattr(args, "swanlab_mode", None) or os.environ.get("SWANLAB_MODE", "cloud")
    # swanlab 接受的 mode: cloud / local / disabled / offline
    mode = mode.lower() if isinstance(mode, str) else "cloud"

    # 3. 实验名 / 项目名
    project = getattr(args, "swanlab_project", None) or getattr(args, "tb_project_name", None) or "Relax"
    experiment_name = (
        getattr(args, "swanlab_experiment_name", None)
        or getattr(args, "tb_experiment_name", None)
        or "default"
    )
    workspace = getattr(args, "swanlab_workspace", None)
    description = getattr(args, "swanlab_description", None)
    log_dir = getattr(args, "swanlab_logdir", None)

    init_kwargs: dict = {
        "project": project,
        "experiment_name": experiment_name,
        "config": _compute_config_for_logging(args),
        "mode": mode,
    }
    if workspace:
        init_kwargs["workspace"] = workspace
    if description:
        init_kwargs["description"] = description
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        init_kwargs["logdir"] = log_dir

    try:
        run = swanlab.init(**init_kwargs)
    except TypeError:
        # 旧版本 swanlab 可能不支持 mode 等参数 → 降级
        init_kwargs.pop("mode", None)
        run = swanlab.init(**init_kwargs)

    args.swanlab_run_id = getattr(run, "id", None) if run else None
    logger.warning(
        f"[swanlab] initialized project={project!r} experiment={experiment_name!r} mode={mode!r}"
    )


def init_swanlab_secondary(args, **_kwargs: Any) -> None:
    """Secondary（非主进程）no-op。

    SwanLab 目前不支持 wandb-style 的多进程 shared-mode init；
    其他进程的 metrics 通过 :mod:`relax.utils.metrics.service`（metrics_service）
    汇总到主进程后再统一 log。
    """
    return None


def log_swanlab(metrics: dict, step: Optional[int] = None) -> None:
    """直接调用 swanlab.log。供 :mod:`relax.utils.tracking_utils.log` 复用。"""
    try:
        import swanlab
    except ImportError:
        return
    try:
        if step is None:
            swanlab.log(metrics)
        else:
            swanlab.log(metrics, step=step)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[swanlab] log failed: {e}")


def finish_swanlab() -> None:
    """Finish 主进程的 swanlab run（脚本退出时调用）。"""
    try:
        import swanlab

        swanlab.finish()
    except Exception:
        pass
