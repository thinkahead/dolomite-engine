#!/usr/bin/env python3
"""Drop-In `torchrun` Pretraining Entrypoint (`train_clustered_proxy_zpd.py`) for the
64-Cluster Semantic + Configurable Proxy (`nats/byte`) `ZPD+LP` Auto-Curriculum.

Wraps `lm_engine.training.train` cleanly from inside `experiments/auto-curriculum/` without
modifying any files in `lm_engine/`.

Usage:
  torchrun --standalone --nnodes=1 --nproc_per_node=8 \
      experiments/auto-curriculum/train_clustered_proxy_zpd.py \
      --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml \
      [--proxy-model-address /path/to/ckpt_or_hf_id_or_http_url] \
      [--proxy-eval-mode cached_cluster_floors|online_paired_probe] \
      [--cluster-index-dir /path/to/cluster64_index]
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from typing import Any, Iterator, Sequence, Tuple

AUTO_CURR_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUTO_CURR_DIR.parents[1]
for _p in (str(REPO_ROOT), str(AUTO_CURR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lm_engine.accelerator import Accelerator  # noqa: E402
from lm_engine.training.arguments import DistillationArgs, TrainingArgs, UnshardingArgs  # noqa: E402
from lm_engine.training.logging_utils import set_logger  # noqa: E402
from lm_engine.training.utils import is_torch_xla_available, load_yaml  # noqa: E402

from clustered_proxy_zpd import (  # noqa: E402
    ClusteredProxyZPDConfig,
    clustered_proxy_zpd_context,
)


def parse_entrypoint_args(
    argv: Sequence[str] | None = None,
) -> Tuple[dict[str, Any], ClusteredProxyZPDConfig]:
    """Parse `--config` + optional CLI curriculum overrides, returning `(clean_lm_engine_cfg_dict, cp_cfg)`."""
    parser = argparse.ArgumentParser(
        description="dolomite-engine pretraining with 64-Cluster Semantic + Proxy (nats/byte) ZPD+LP curriculum"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config")
    parser.add_argument(
        "--proxy-model-address",
        type=str,
        default=None,
        help="Override proxy_model_address (local ckpt dir, HF Hub ID, HTTP URL, or file://...json)",
    )
    parser.add_argument(
        "--proxy-eval-mode",
        type=str,
        choices=["cached_cluster_floors", "online_paired_probe"],
        default=None,
        help="Override proxy_eval_mode ('cached_cluster_floors' for 0%% overhead or 'online_paired_probe')",
    )
    parser.add_argument("--cluster-index-dir", type=str, default=None, help="Override cluster_index_dir")
    parser.add_argument("--total-clusters", type=int, default=None, help="Override total semantic clusters (default: 64)")
    parser.add_argument("--proxy-probe-stride", type=int, default=None, help="Override proxy_probe_stride")
    parser.add_argument("--probe-interval", type=int, default=None, help="Override probe_interval")
    parser.add_argument("--probe-steps", type=int, default=None, help="Override probe_steps")
    offload_grp = parser.add_mutually_exclusive_group()
    offload_grp.add_argument("--offload-proxy-to-cpu", dest="offload_proxy_to_cpu", action="store_true", default=None)
    offload_grp.add_argument("--no-offload-proxy-to-cpu", dest="offload_proxy_to_cpu", action="store_false")
    ct_grp = parser.add_mutually_exclusive_group()
    ct_grp.add_argument("--enable-task-crosstalk", dest="enable_task_crosstalk", action="store_true", default=None)
    ct_grp.add_argument("--no-enable-task-crosstalk", dest="enable_task_crosstalk", action="store_false")

    cli = parser.parse_args(argv)

    raw_cfg: dict[str, Any] = deepcopy(load_yaml(cli.config))
    cp_dict: dict[str, Any] = dict(raw_cfg.pop("clustered_proxy_zpd_args", {}) or {})

    if cli.proxy_model_address is not None:
        cp_dict["proxy_model_address"] = cli.proxy_model_address
    if cli.proxy_eval_mode is not None:
        cp_dict["proxy_eval_mode"] = cli.proxy_eval_mode
    if cli.cluster_index_dir is not None:
        cp_dict["cluster_index_dir"] = cli.cluster_index_dir
    if cli.total_clusters is not None:
        cp_dict["total_clusters"] = cli.total_clusters
    if cli.proxy_probe_stride is not None:
        cp_dict["proxy_probe_stride"] = cli.proxy_probe_stride
    if cli.probe_interval is not None:
        cp_dict["probe_interval"] = cli.probe_interval
    if cli.probe_steps is not None:
        cp_dict["probe_steps"] = cli.probe_steps
    if cli.offload_proxy_to_cpu is not None:
        cp_dict["offload_proxy_to_cpu"] = cli.offload_proxy_to_cpu
    if cli.enable_task_crosstalk is not None:
        cp_dict["enable_task_crosstalk"] = cli.enable_task_crosstalk

    cp_cfg = ClusteredProxyZPDConfig.from_dict(cp_dict)

    # Ensure legacy flat 12-arm `zpd_lp_args.enabled` does not conflict when clustered 64-arm hook is enabled
    if cp_cfg.enabled and "zpd_lp_args" in raw_cfg and isinstance(raw_cfg["zpd_lp_args"], dict):
        raw_cfg["zpd_lp_args"]["enabled"] = False

    return raw_cfg, cp_cfg


@contextmanager
def _patched_lm_engine_get_args(clean_cfg_dict: dict[str, Any]) -> Iterator[None]:
    import lm_engine.training.arguments as args_mod
    import lm_engine.training.train as train_mod

    orig_args_get = args_mod.get_args
    orig_train_get = train_mod.get_args

    def _custom_get_args(
        args_class: type[TrainingArgs | DistillationArgs | UnshardingArgs] = TrainingArgs,
    ) -> TrainingArgs | DistillationArgs | UnshardingArgs:
        parsed = args_class(**deepcopy(clean_cfg_dict))
        set_logger(parsed.logging_args.logging_level, colored_log=parsed.logging_args.use_colored_logs)
        return parsed

    args_mod.get_args = _custom_get_args
    train_mod.get_args = _custom_get_args
    try:
        yield
    finally:
        args_mod.get_args = orig_args_get
        train_mod.get_args = orig_train_get


def main(argv: Sequence[str] | None = None) -> None:
    import lm_engine.training.train as train_mod

    clean_cfg, cp_cfg = parse_entrypoint_args(argv)
    with _patched_lm_engine_get_args(clean_cfg), clustered_proxy_zpd_context(cp_cfg):
        if Accelerator.get_accelerator() == Accelerator.tpu and is_torch_xla_available():
            from torch_xla import launch as xla_launch

            xla_launch(lambda *_a: train_mod.main())
        else:
            train_mod.main()


if __name__ == "__main__":
    main()
