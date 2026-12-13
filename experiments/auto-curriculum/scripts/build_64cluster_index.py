#!/usr/bin/env python3
"""Offline 64-Cluster Semantic (`BAAI/bge-small-en-v1.5`) + Configurable Proxy (`nats/byte`)
Index Builder for Megatron `.bin/.idx` Pretraining Shards.

Examples:
  # 1. Build 64-cluster index + pre-score `nats/byte` floors from a YAML training config:
  python experiments/auto-curriculum/scripts/build_64cluster_index.py \
      --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml \
      --output-dir /proj/dmfexp/$USER/indices/granite_cmix_64cluster_proxy \
      --proxy-model-address /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_compact4k_conv_s1/unsharded_step58111

  # 2. Score clusters using a live vLLM / OpenAI-compatible HTTP endpoint:
  python experiments/auto-curriculum/scripts/build_64cluster_index.py \
      --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml \
      --output-dir /proj/dmfexp/$USER/indices/granite_cmix_64cluster_vllm \
      --proxy-model-address http://localhost:8000/v1/completions \
      --http-model-name Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, List, Optional

AUTO_CURR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTO_CURR_DIR.parents[1]
for _p in (str(REPO_ROOT), str(AUTO_CURR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lm_engine.training.data.megatron.zpd_lp_dataset import _parse_megatron_blend  # noqa: E402
from lm_engine.training.utils import load_yaml  # noqa: E402

from clustered_proxy_zpd import (  # noqa: E402
    DEFAULT_BGE_MODEL_NAME,
    build_clustered_cos_ibm_index,
    build_clustered_megatron_index,
    build_proxy_scorer,
)


def _parse_cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build 64-cluster semantic + proxy nats/byte index for Megatron shards.")
    ap.add_argument("--config", type=str, default=None, help="Optional training YAML config to read shards/tokenizer from.")
    ap.add_argument(
        "--data-path",
        nargs="+",
        default=None,
        help="Explicit Megatron blend (e.g. `0.35 /path/web_0 0.35 /path/web_1 0.15 /path/math_0 0.15 /path/math_1`).",
    )
    ap.add_argument("--source-tokenizer", type=str, default=None, help="Tokenizer path/name used to decode .bin shards.")
    ap.add_argument("--output-dir", type=str, required=True, help="Output directory for 64-cluster index files.")
    ap.add_argument("--total-clusters", type=int, default=None, help="Total semantic clusters across shards (default: 64).")
    ap.add_argument(
        "--clusters-per-shard",
        type=str,
        default=None,
        help="Optional comma-separated cluster counts per shard (e.g. `24,24,8,8`).",
    )
    ap.add_argument(
        "--proxy-model-address",
        type=str,
        default=None,
        help="Local checkpoint dir, HF Hub model ID, or HTTP(S) inference URL (`none` to skip proxy calibration).",
    )
    ap.add_argument("--http-model-name", type=str, default="default", help="Model field for HTTP /v1/completions endpoints.")
    ap.add_argument("--embedder-model", type=str, default=None, help="Semantic embedder (`BAAI/bge-small-en-v1.5` or `hashed_384d`).")
    ap.add_argument("--sample-docs-per-cluster", type=int, default=256, help="Sampled docs per cluster for K-means + router fit.")
    ap.add_argument("--proxy-docs-per-cluster", type=int, default=32, help="Docs per cluster scored by proxy model.")
    ap.add_argument(
        "--max-routed-docs-per-shard",
        type=int,
        default=250_000,
        help="Max full-decoded docs per shard when writing uint8 cluster memmap (`0` = full decode all docs).",
    )
    ap.add_argument("--no-doc-memmaps", action="store_true", help="Skip writing `doc_cluster_ids_<shard>.uint8` files.")
    ap.add_argument("--device", type=str, default="auto", help="Device (`auto`, `cuda`, `cpu`).")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = _parse_cli()

    cfg_yaml: dict[str, Any] = load_yaml(args.config) if args.config else {}
    cp_block: dict[str, Any] = dict(cfg_yaml.get("clustered_proxy_zpd_args") or {})
    ds_class_name = (
        str(cfg_yaml["datasets"][0].get("class_name", ""))
        if cfg_yaml.get("datasets")
        else ""
    )
    is_cos_ibm = args.data_path is None and ds_class_name in ("FSDPDataset", "IBMDataset")

    prefixes: List[str] = []
    shard_weights: List[float] = []
    if not is_cos_ibm:
        if args.data_path is not None:
            blend_raw: Any = args.data_path
        elif cfg_yaml.get("datasets"):
            c_args = cfg_yaml["datasets"][0].get("class_args", {})
            blend_raw = c_args.get("data_prefix") or c_args.get("data_path") or c_args.get("train_data_path")
        else:
            raise ValueError("Provide either `--config <yaml>` or `--data-path ...`")
        prefixes, shard_weights = _parse_megatron_blend(blend_raw)

    src_tok = args.source_tokenizer
    if not src_tok and cfg_yaml.get("datasets"):
        c_args = cfg_yaml["datasets"][0].get("class_args", {})
        src_tok = c_args.get("source_tokenizer_name")
    if not src_tok and cfg_yaml.get("tokenizer_args"):
        src_tok = cfg_yaml["tokenizer_args"].get("tokenizer_name")
    if not src_tok:
        raise ValueError("Could not determine `--source-tokenizer`; specify it explicitly or via `--config`.")

    total_clusters = int(args.total_clusters or cp_block.get("total_clusters", 64))
    clusters_per_shard: Optional[List[int] | dict] = cp_block.get("clusters_per_shard")
    if args.clusters_per_shard:
        clusters_per_shard = [int(x.strip()) for x in args.clusters_per_shard.split(",") if x.strip()]

    embedder_model = args.embedder_model or cp_block.get("embedder_model_name", DEFAULT_BGE_MODEL_NAME)
    proxy_addr = args.proxy_model_address if args.proxy_model_address is not None else cp_block.get("proxy_model_address")
    if proxy_addr and str(proxy_addr).strip().lower() in ("none", "null", ""):
        proxy_addr = None

    scorer_fn = None
    if proxy_addr is not None:
        print(f"[BUILD-64] Initializing proxy scorer from `{proxy_addr}` ...", flush=True)
        scorer = build_proxy_scorer(
            proxy_model_address=proxy_addr,
            proxy_eval_mode="online_paired_probe",
            device=args.device,
            offload_proxy_to_cpu=False,
            source_tokenizer_name=src_tok,
            http_model_name=args.http_model_name,
        )
        scorer_fn = lambda docs: scorer.score_texts(docs).to_dict()

    max_routed = None if args.max_routed_docs_per_shard <= 0 else int(args.max_routed_docs_per_shard)
    if is_cos_ibm:
        c_args = cfg_yaml["datasets"][0].get("class_args", {})
        meta = build_clustered_cos_ibm_index(
            dataset_class_args=c_args,
            source_tokenizer_name=src_tok,
            output_dir=args.output_dir,
            total_clusters=total_clusters,
            clusters_per_shard=clusters_per_shard,
            macro_groups_per_shard=cp_block.get("macro_groups_per_shard"),
            sample_docs_per_cluster=args.sample_docs_per_cluster,
            proxy_docs_per_cluster=args.proxy_docs_per_cluster,
            embedder_model_name=embedder_model,
            proxy_scorer=scorer_fn,
            proxy_model_address=proxy_addr,
            seed=args.seed,
            device=args.device,
        )
    else:
        meta = build_clustered_megatron_index(
            prefixes=prefixes,
            shard_weights=shard_weights,
            source_tokenizer_name=src_tok,
            output_dir=args.output_dir,
            total_clusters=total_clusters,
            clusters_per_shard=clusters_per_shard,
            macro_groups_per_shard=cp_block.get("macro_groups_per_shard"),
            sample_docs_per_cluster=args.sample_docs_per_cluster,
            proxy_docs_per_cluster=args.proxy_docs_per_cluster,
            max_routed_docs_per_shard=max_routed,
            embedder_model_name=embedder_model,
            proxy_scorer=scorer_fn,
            proxy_model_address=proxy_addr,
            write_doc_cluster_memmaps=not args.no_doc_memmaps,
            seed=args.seed,
            device=args.device,
        )

    print(f"\n[DONE] Built {meta.total_clusters}-cluster semantic index in {meta.build_wall_sec:.1f}s -> {args.output_dir}")
    print(f"  Router validation agreement: {meta.router_validation}")

    scored = [c for c in meta.clusters if c.ref_nats_per_byte is not None]
    if scored:
        by_shard: dict[str, list] = {}
        for c in scored:
            by_shard.setdefault(c.shard_name, []).append(c)
        for s_name, rows in by_shard.items():
            rows_sorted = sorted(rows, key=lambda r: float(r.ref_nats_per_byte))
            lo, hi = rows_sorted[0], rows_sorted[-1]
            print(
                f"  Shard `{s_name}` ({len(rows)} clusters): "
                f"cleanest={lo.arm_name} ({lo.ref_nats_per_byte:.4f} nats/B, q_mult={lo.quality_mult:.3f}) | "
                f"noisiest={hi.arm_name} ({hi.ref_nats_per_byte:.4f} nats/B, q_mult={hi.quality_mult:.3f})"
            )


if __name__ == "__main__":
    main()
