"""Non-Invasive `lm_engine` Dataset & Controller Hook (`dataset_hook.py`) for 64-Cluster
Semantic + Configurable Proxy (`nats/byte`) `ZPD+LP` Auto-Curriculum.

Integrates cleanly with `lm_engine.training.train` **without modifying any files outside
`experiments/auto-curriculum/`**:
  - Builds 64 semantic cluster arms (`GPTDataset` or `RetokenizedMegatronDataset`) over existing
    Megatron `.bin/.idx` shards with zero `.bin` duplication and exact corpus token-mass priors `pi_{s,k}`.
  - Feeds live cluster weights directly into `DynamicZPDLPMegatronDataset`'s OS shared memory
    (`weights_shm`) so persistent forked `DataLoader` workers switch sampling probabilities
    immediately after every probe with zero IPC locks.
  - Preserves unmodified static-blend `val` and `test` DataLoaders so `val/loss` and `val/bpb`
    remain 100% apples-to-apples against static WSD and 12-arm `ZPD+LP` baselines.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.distributed import ReduceOp
from transformers import AutoTokenizer

from lm_engine.accelerator import Accelerator
from lm_engine.tokenizers import ExactLUTCompact4kTokenizer
from lm_engine.training.arguments import TrainingArgs
from lm_engine.training.containers import ModelContainer
from lm_engine.training.data.dataloader import ResumableDataLoader
from lm_engine.training.data.megatron.blended_dataset import BlendedDataset
from lm_engine.training.data.megatron.blended_megatron_dataset_builder import (
    _build_generic_dataset,
    _get_appropriate_dtype_for_range,
    _get_split_indices,
    _resolve_idx_path,
)
from lm_engine.training.data.megatron.gpt_dataset import GPTDataset
from lm_engine.training.data.megatron.indexed_dataset import MMapIndexedDataset
from lm_engine.training.data.megatron.sampler import MegatronBatchSampler
from lm_engine.training.data.megatron.utils import Split, compile_helpers, parse_and_normalize_split
from lm_engine.training.data.megatron.zpd_lp_dataset import (
    DynamicZPDLPMegatronDataset,
    ZPDLPController,
    ZPDLPDataLoaderIterator,
    _parse_megatron_blend,
    _sanitize_name,
    _unwrap_model_wrapper,
)
from lm_engine.training.data.retokenized_megatron import RetokenizedMegatronDataset
from lm_engine.training.defaults import INPUT_FORMAT, OUTPUT_FORMAT
from lm_engine.training.dtensors import dtensor_to_tensor
from lm_engine.training.logging_utils import ExperimentsTracker, log_rank_0
from lm_engine.training.parallel import ProcessGroupManager

from .clustering import (
    ClusteredIndexMetadata,
    FastHashedClusterRouter,
    allocate_clusters_per_shard,
    build_clustered_cos_ibm_index,
    build_clustered_megatron_index,
    dedup_shard_names,
    doc_cluster_memmap_filename,
    partition_doc_indices_by_cluster,
    route_and_write_shard_doc_clusters,
)
from .proxy_scorer import (
    BaseProxyScorer,
    TokenByteLengthTable,
    build_proxy_scorer,
    nats_per_byte_to_bpb,
)
from .scheduler import ClusteredProxyZPDConfig, ClusteredProxyZPDScheduler


class _RawBytesTokenizerAdapter:
    """Minimal UTF-8 raw-byte tokenizer adapter for `RetokenizedMegatronDataset(target_mode='bytes')`."""

    vocab_size = 256
    eos_token_id = 0
    bos_token_id = 0
    pad_token_id = 0
    all_special_ids = [0]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(int(b) & 0xFF for b in ids if (not skip_special_tokens or int(b) != 0))
        return raw.decode("utf-8", errors="replace")

    def batch_decode(self, seqs: Sequence[Sequence[int]], skip_special_tokens: bool = True) -> List[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]


class ClusteredProxyZPDController:
    """Distributed controller coordinating held-out 64-cluster student probing (in `nats/byte`),
    cached or online batch-paired proxy `nats/byte` scoring, `ClusteredProxyZPDScheduler` updates,
    OS shared-memory `weights_shm` updates, W&B telemetry, and checkpoint serialization.
    """

    def __init__(
        self,
        scheduler: ClusteredProxyZPDScheduler,
        weights_shm: Optional[torch.Tensor],
        probe_batches_per_arm: Optional[List[List[torch.Tensor]]],
        micro_batch_size: int,
        sequence_length: int,
        student_tokenizer: Any,
        proxy_scorer: Optional[BaseProxyScorer] = None,
    ) -> None:
        self.scheduler = scheduler
        self.weights_shm = weights_shm
        self.probe_batches_per_arm = probe_batches_per_arm
        self.micro_batch_size = int(micro_batch_size)
        self.sequence_length = int(sequence_length)
        self.student_tokenizer = student_tokenizer
        self.student_byte_table = TokenByteLengthTable.from_tokenizer(student_tokenizer)
        self.proxy_scorer = proxy_scorer

        self.probe_interval = int(scheduler.cfg.probe_interval)
        self.probe_steps = int(scheduler.cfg.probe_steps)
        self.num_arms = len(scheduler.arm_names)
        self._probe_counter = 0
        self._window_sampled_counts = np.zeros(self.num_arms, dtype=np.int64)
        self._total_sampled_counts = np.zeros(self.num_arms, dtype=np.int64)

        # Precompute exact UTF-8 byte counts for every held-out student probe microbatch once!
        self.probe_target_bytes: Optional[List[List[int]]] = None
        if self.probe_batches_per_arm is not None:
            self.probe_target_bytes = []
            for arm_batches in self.probe_batches_per_arm:
                b_counts = [
                    max(1, self.student_byte_table.count_target_bytes(tb[:, 1:]))
                    for tb in arm_batches
                ]
                self.probe_target_bytes.append(b_counts)

        self._sync_shm_weights()

    def _sync_shm_weights(self) -> None:
        if self.weights_shm is not None:
            w = torch.tensor(self.scheduler.get_weights(), dtype=torch.float64)
            self.weights_shm.copy_(w)

    def record_sampled_arms(self, arm_ids: torch.Tensor | np.ndarray | Sequence[int]) -> None:
        if isinstance(arm_ids, torch.Tensor):
            arr = arm_ids.detach().cpu().numpy().reshape(-1)
        else:
            arr = np.asarray(arm_ids).reshape(-1)
        if arr.size == 0:
            return
        counts = np.bincount(arr.astype(np.int64), minlength=self.num_arms)[: self.num_arms]
        self._window_sampled_counts += counts
        self._total_sampled_counts += counts

    def _should_run_online_proxy(self) -> bool:
        cfg = self.scheduler.cfg
        if cfg.proxy_eval_mode != "online_paired_probe":
            return False
        if self.proxy_scorer is None or not self.proxy_scorer.supports_online_scoring:
            return False
        missing_any = any(st.last_proxy_npb is None for st in self.scheduler.states)
        if missing_any:
            return True
        return (self._probe_counter % int(cfg.proxy_probe_stride)) == 0

    @torch._dynamo.disable
    @torch.no_grad()
    def probe_and_update(
        self,
        model_container: ModelContainer,
        global_step: int,
        experiments_tracker: Optional[ExperimentsTracker] = None,
        in_lr_decay_phase: bool = False,
    ) -> Dict[str, float]:
        assert len(model_container) == 1, "Clustered Proxy ZPD+LP requires num_pipeline_stages == 1"
        model = model_container[0]
        wrapper = _unwrap_model_wrapper(model)
        if getattr(wrapper, "is_pipeline_parallel_enabled", False):
            raise NotImplementedError("Clustered Proxy ZPD+LP is not supported with pipeline parallelism")

        t0 = time.perf_counter()
        was_training = model.training
        model.eval()

        cfg = self.scheduler.cfg
        tokens_per_micro = float(self.micro_batch_size * self.sequence_length)
        lm_loss_multiplier = 1.0 / tokens_per_micro

        device = Accelerator.get_current_device()
        # Columns: [student_nll_nats_sum, student_utf8_bytes_sum, proxy_nll_nats_sum, proxy_utf8_bytes_sum]
        stats_tensor = torch.zeros((self.num_arms, 4), device=device, dtype=torch.float64)

        run_online_proxy = self._should_run_online_proxy()
        wrapper._zpd_probe_band = None

        try:
            for arm_idx in range(self.num_arms):
                for step_idx in range(self.probe_steps):
                    if self.probe_batches_per_arm is not None:
                        raw_tokens = self.probe_batches_per_arm[arm_idx][step_idx]
                        batch = {"text": raw_tokens}
                        n_bytes = float(self.probe_target_bytes[arm_idx][step_idx])
                    else:
                        batch = None
                        bpt = float(getattr(wrapper.config, "bytes_per_token", 4.0) or 4.0)
                        n_bytes = max(1.0, tokens_per_micro * bpt)

                    out_dict = model(batch, lm_loss_multiplier=lm_loss_multiplier)
                    mean_tok_nll = dtensor_to_tensor(out_dict["lm_loss"].detach()).to(torch.float64)
                    total_student_nll = mean_tok_nll * tokens_per_micro

                    stats_tensor[arm_idx, 0] += total_student_nll
                    stats_tensor[arm_idx, 1] += n_bytes

            # Online paired-probe proxy pass (runs every `probe_interval * proxy_probe_stride` steps!)
            if run_online_proxy and self.probe_batches_per_arm is not None and self.proxy_scorer is not None:
                is_tp_first = (
                    not ProcessGroupManager.is_initialized()
                    or ProcessGroupManager.is_tensor_parallel_first_rank()
                )
                if is_tp_first:
                    with self.proxy_scorer.activate_on_device(device):
                        for arm_idx in range(self.num_arms):
                            arm_batches = self.probe_batches_per_arm[arm_idx][: self.probe_steps]
                            res = self.proxy_scorer.score_student_token_batches(
                                batches=arm_batches,
                                student_tokenizer=self.student_tokenizer,
                            )
                            stats_tensor[arm_idx, 2] += float(res.total_nll_nats)
                            stats_tensor[arm_idx, 3] += float(max(1, res.total_utf8_bytes))
        finally:
            if was_training:
                model.train()

        sampled_tensor = torch.tensor(self._window_sampled_counts, device=device, dtype=torch.float64)
        if ProcessGroupManager.is_initialized() and ProcessGroupManager.get_data_parallel_world_size() > 1:
            dp_group = ProcessGroupManager.get_data_parallel_group()
            torch.distributed.all_reduce(stats_tensor, op=ReduceOp.SUM, group=dp_group)
            torch.distributed.all_reduce(sampled_tensor, op=ReduceOp.SUM, group=dp_group)

        if ProcessGroupManager.is_initialized() and ProcessGroupManager.is_tensor_parallel_enabled():
            tp_group = ProcessGroupManager.get_tensor_parallel_group()
            if run_online_proxy:
                # Broadcast rank-0 TP proxy stats to sibling TP ranks
                stats_tensor[:, 2:4] = ProcessGroupManager.broadcast_object(
                    stats_tensor[:, 2:4].cpu() if ProcessGroupManager.is_tensor_parallel_first_rank() else None,
                    src=ProcessGroupManager.get_tensor_parallel_first_rank(),
                    group=tp_group,
                ).to(device)

        stats_cpu = stats_tensor.cpu().numpy()
        sampled_cpu = sampled_tensor.cpu().numpy()
        self._window_sampled_counts.fill(0)
        self._probe_counter += 1

        student_npb = [
            float(stats_cpu[i, 0] / max(1.0, stats_cpu[i, 1])) for i in range(self.num_arms)
        ]
        proxy_npb: Optional[List[Optional[float]]] = None
        if run_online_proxy:
            proxy_npb = [
                float(stats_cpu[i, 2] / max(1.0, stats_cpu[i, 3]))
                if stats_cpu[i, 3] > 0.0
                else None
                for i in range(self.num_arms)
            ]

        freeze_now = bool(in_lr_decay_phase and cfg.freeze_during_lr_decay)
        self.scheduler.update(
            step=global_step,
            arm_losses=student_npb,
            arm_proxy_losses=proxy_npb,
            freeze_weights=freeze_now,
        )
        self._sync_shm_weights()

        probe_sec = time.perf_counter() - t0
        macro_npb = sum(student_npb) / max(1, len(student_npb))
        prior_npb = sum(st.prior * l for st, l in zip(self.scheduler.states, student_npb))
        excess_list = [float(st.last_excess_npb or 0.0) for st in self.scheduler.states]
        macro_excess_npb = sum(excess_list) / max(1, len(excess_list))
        total_sampled = float(sampled_cpu.sum())

        metrics: Dict[str, float] = {
            "macro_probe_loss": macro_npb,
            "macro_student_npb": macro_npb,
            "macro_student_bpb": nats_per_byte_to_bpb(macro_npb),
            "prior_weighted_probe_loss": prior_npb,
            "prior_weighted_student_bpb": nats_per_byte_to_bpb(prior_npb),
            "macro_excess_npb": macro_excess_npb,
            "online_proxy_ran": 1.0 if run_online_proxy else 0.0,
            "probe_time_sec": probe_sec,
        }

        group_weights: Dict[str, float] = {}
        for idx, st in enumerate(self.scheduler.states):
            group_weights[st.macro_group] = group_weights.get(st.macro_group, 0.0) + st.weight
            metrics[f"weight/{st.name}"] = st.weight
            metrics[f"student_npb/{st.name}"] = student_npb[idx]
            metrics[f"excess_npb/{st.name}"] = float(st.last_excess_npb or 0.0)
            if st.last_proxy_npb is not None:
                metrics[f"proxy_npb/{st.name}"] = float(st.last_proxy_npb)
            metrics[f"quality_mult/{st.name}"] = st.quality_mult
            metrics[f"utility/{st.name}"] = st.last_utility
            metrics[f"lp/{st.name}"] = st.last_norm_lp
            metrics[f"zpd/{st.name}"] = st.last_norm_zpd
            metrics[f"forgetting/{st.name}"] = st.last_forgetting
            if total_sampled > 0:
                metrics[f"sampled_frac/{st.name}"] = float(sampled_cpu[idx]) / total_sampled

        for g_name, g_w in group_weights.items():
            metrics[f"macro_group_weight/{g_name}"] = g_w
            if cfg.enable_task_crosstalk:
                metrics[f"macro_group_lp/{g_name}"] = self.scheduler.last_macro_lp.get(g_name, 0.0)
                metrics[f"macro_group_zpd/{g_name}"] = self.scheduler.last_macro_zpd.get(g_name, 0.0)
                metrics[f"macro_group_utility/{g_name}"] = self.scheduler.last_macro_utilities.get(g_name, 0.0)

        ranked_states = sorted(self.scheduler.states, key=lambda s: s.weight, reverse=True)
        top_str = ", ".join(
            f"{s.name}={s.weight:.4f}(exc={s.last_excess_npb or 0.0:.3f},q={s.quality_mult:.2f})"
            for s in ranked_states[:3]
        )
        bot_str = ", ".join(
            f"{s.name}={s.weight:.4f}(exc={s.last_excess_npb or 0.0:.3f},q={s.quality_mult:.2f})"
            for s in ranked_states[-2:]
        )
        grp_str = ", ".join(f"{g}={w:.3f}" for g, w in group_weights.items())

        log_rank_0(
            logging.INFO,
            f"[Clustered64-Proxy-ZPD step={global_step} | {probe_sec:.2f}s"
            f"{' | +ONLINE_PROXY' if run_online_proxy else ''}"
            f"{' | FROZEN' if freeze_now else ''}] "
            f"stu_npb={macro_npb:.4f} ({nats_per_byte_to_bpb(macro_npb):.3f} bpb) | "
            f"excess_npb={macro_excess_npb:.4f} | groups=[{grp_str}] | "
            f"top=[{top_str}] | low=[{bot_str}]",
        )

        if experiments_tracker is not None:
            experiments_tracker.track(metrics, step=global_step, context="zpd_lp")

        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {
            "controller_type": "ClusteredProxyZPDController",
            "probe_counter": self._probe_counter,
            "scheduler": self.scheduler.state_dict(),
            "total_sampled_counts": self._total_sampled_counts.tolist(),
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not isinstance(state, dict):
            return
        self._probe_counter = int(state.get("probe_counter", self._probe_counter))
        self.scheduler.load_state_dict(state.get("scheduler"))
        counts = state.get("total_sampled_counts")
        if isinstance(counts, list) and len(counts) == self.num_arms:
            self._total_sampled_counts = np.asarray(counts, dtype=np.int64)
        self._sync_shm_weights()


def _resolve_or_build_cluster_index(
    args: TrainingArgs,
    cp_cfg: ClusteredProxyZPDConfig,
    prefixes: Sequence[str],
    shard_weights: Sequence[float],
    source_tokenizer_name: str,
) -> Tuple[Path, ClusteredIndexMetadata, Optional[BaseProxyScorer]]:
    """Load an existing 64-cluster semantic index from `cp_cfg.cluster_index_dir` or build on Rank 0."""
    index_dir = Path(
        cp_cfg.cluster_index_dir
        if cp_cfg.cluster_index_dir
        else os.path.join(args.save_args.save_path, "cluster64_index")
    )
    meta_path = index_dir / "cluster64_proxy_meta.json"
    npz_path = index_dir / "cluster64_router_and_centroids.npz"

    is_dist = ProcessGroupManager.is_initialized() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_dist else 0

    proxy_scorer: Optional[BaseProxyScorer] = None

    if not meta_path.exists() or not npz_path.exists():
        if not cp_cfg.auto_build_index_if_missing:
            raise FileNotFoundError(
                f"64-cluster index not found at {index_dir} (`cluster64_proxy_meta.json` missing) "
                f"and `auto_build_index_if_missing=False`. Run "
                f"`python experiments/auto-curriculum/scripts/build_64cluster_index.py` first!"
            )

        if rank == 0:
            log_rank_0(
                logging.INFO,
                f"> [Clustered64-Proxy-ZPD] Building {cp_cfg.total_clusters}-cluster semantic index in {index_dir} ...",
            )
            offline_scorer_fn = None
            if cp_cfg.proxy_model_address and cp_cfg.proxy_eval_mode == "cached_cluster_floors":
                # If address is a model / HTTP endpoint rather than an already-written floor JSON, score clusters once!
                addr = cp_cfg.proxy_model_address
                is_floor_file = addr.startswith("file://") or addr.lower().endswith((".json", ".npz"))
                if not is_floor_file:
                    tmp_scorer = build_proxy_scorer(
                        proxy_model_address=addr,
                        proxy_eval_mode="online_paired_probe",
                        offload_proxy_to_cpu=cp_cfg.offload_proxy_to_cpu,
                        max_seq_len=cp_cfg.proxy_max_seq_len,
                        batch_size=cp_cfg.proxy_batch_size,
                        source_tokenizer_name=source_tokenizer_name,
                        http_model_name=cp_cfg.http_model_name,
                        http_timeout_sec=cp_cfg.http_timeout_sec,
                        trust_remote_code=cp_cfg.trust_remote_code,
                    )
                    offline_scorer_fn = lambda docs: tmp_scorer.score_texts(docs).to_dict()

            build_clustered_megatron_index(
                prefixes=prefixes,
                shard_weights=shard_weights,
                source_tokenizer_name=source_tokenizer_name,
                output_dir=index_dir,
                total_clusters=cp_cfg.total_clusters,
                clusters_per_shard=cp_cfg.clusters_per_shard,
                macro_groups_per_shard=cp_cfg.macro_groups_per_shard,
                sample_docs_per_cluster=cp_cfg.sample_docs_per_cluster,
                proxy_docs_per_cluster=cp_cfg.proxy_docs_per_cluster,
                max_routed_docs_per_shard=cp_cfg.max_routed_docs_per_shard,
                embedder_model_name=cp_cfg.embedder_model_name,
                proxy_scorer=offline_scorer_fn,
                proxy_model_address=cp_cfg.proxy_model_address,
                quality_min_mult=cp_cfg.quality_min_mult,
                quality_max_mult=cp_cfg.quality_max_mult,
                write_doc_cluster_memmaps=True,
                seed=args.random_args.seed,
            )

        if is_dist:
            torch.distributed.barrier()

    meta = ClusteredIndexMetadata.load_json(meta_path)
    router, _ = FastHashedClusterRouter.load_npz(npz_path)

    # Ensure per-shard `doc_cluster_ids_<shard>.uint8` memmaps exist for current `prefixes`
    shard_names = dedup_shard_names(prefixes)
    if rank == 0:
        dec_tok = None
        for prefix, s_name in zip(prefixes, shard_names):
            mm_path = index_dir / doc_cluster_memmap_filename(s_name)
            if not mm_path.exists():
                if dec_tok is None:
                    dec_tok = AutoTokenizer.from_pretrained(source_tokenizer_name)
                ds = MMapIndexedDataset(str(prefix))
                g_key = s_name if s_name in router.heads else router.group_names[0]
                route_and_write_shard_doc_clusters(
                    indexed_ds=ds,
                    dec_tok=dec_tok,
                    router=router,
                    group_name=g_key,
                    out_memmap_path=mm_path,
                    max_routed_docs=cp_cfg.max_routed_docs_per_shard,
                )
    if is_dist:
        torch.distributed.barrier()

    # Build runtime proxy scorer if needed (or load external floor JSON override)
    if cp_cfg.proxy_model_address:
        proxy_scorer = build_proxy_scorer(
            proxy_model_address=cp_cfg.proxy_model_address,
            proxy_eval_mode=cp_cfg.proxy_eval_mode,
            offload_proxy_to_cpu=cp_cfg.offload_proxy_to_cpu,
            max_seq_len=cp_cfg.proxy_max_seq_len,
            batch_size=cp_cfg.proxy_batch_size,
            source_tokenizer_name=source_tokenizer_name,
            http_model_name=cp_cfg.http_model_name,
            http_timeout_sec=cp_cfg.http_timeout_sec,
            trust_remote_code=cp_cfg.trust_remote_code,
        )

    return index_dir, meta, proxy_scorer


def _get_clustered_proxy_zpd_cos_ibm_dataloaders(
    args: TrainingArgs,
    tokenizer: Any,
    cp_cfg: ClusteredProxyZPDConfig,
    zpd_lp_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, List[Any], List[Any]]:
    """Build 64-Cluster Semantic + Proxy (`nats/byte`) `ZPD+LP` DataLoader for COS / Parquet / Arrow
    `strata` (`FSDPDataset` / `IBMDataset`), writing zero shard files to the PVC.
    """
    from lm_engine.training.data.ibm import (
        _build_fast_token_byte_table,
        _build_zpd_lp_semantic_probe_batches,
        _dedup_corpus_names,
        _load_cos_cluster_index,
        build_semantic_experimental_data_loader,
        parse_data_args,
        train_config,
    )

    ds_cfg = args.datasets[0]
    class_args = ds_cfg.class_args
    cfg = train_config(class_args)
    cfg.set("batch_size", args.training_parameters.micro_batch_size)
    cfg.set("seq_len", cfg.sequence_length)
    cfg.set("checkpoint_interval", args.save_args.save_interval)
    cfg.set("gradient_accumulation_steps", args.training_parameters.gradient_accumulation_steps)

    micro_batch_size = int(args.training_parameters.micro_batch_size)
    sequence_length = int(cfg.sequence_length)
    assert args.distributed_args.num_pipeline_stages == 1, "Clustered Proxy ZPD+LP requires num_pipeline_stages == 1"

    datasets_raw, weights_raw = parse_data_args(cfg.datasets, getattr(cfg, "weights", None))
    if not datasets_raw:
        raise ValueError("Clustered Proxy ZPD+LP on FSDPDataset/IBMDataset requires explicit `datasets` in class_args")
    corpora = [str(c) for c in datasets_raw]
    if weights_raw is None:
        weights_raw = [1.0] * len(corpora)
    w_sum = float(sum(weights_raw)) or float(len(corpora))
    corpus_priors = [float(w) / w_sum for w in weights_raw]

    source_tokenizer_name = str(class_args.get("source_tokenizer_name") or args.tokenizer_args.tokenizer_name)
    index_dir = Path(
        cp_cfg.cluster_index_dir
        if cp_cfg.cluster_index_dir
        else os.path.join(args.save_args.save_path, "cluster64_index")
    )
    meta_path = index_dir / "cluster64_proxy_meta.json"
    npz_path = index_dir / "cluster64_router_and_centroids.npz"

    is_dist = ProcessGroupManager.is_initialized() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_dist else 0

    if not meta_path.exists() or not npz_path.exists():
        if not cp_cfg.auto_build_index_if_missing:
            raise FileNotFoundError(
                f"64-cluster COS index not found at {index_dir} (`cluster64_router_and_centroids.npz` missing) "
                f"and `auto_build_index_if_missing=False`. Run `scripts/build_64cluster_index.py` first!"
            )
        if rank == 0:
            log_rank_0(
                logging.INFO,
                f"> [Clustered64-Proxy-ZPD] Building {cp_cfg.total_clusters}-cluster COS semantic index in {index_dir} ...",
            )
            offline_scorer_fn = None
            if cp_cfg.proxy_model_address and cp_cfg.proxy_eval_mode == "cached_cluster_floors":
                addr = cp_cfg.proxy_model_address
                is_floor_file = addr.startswith("file://") or addr.lower().endswith((".json", ".npz"))
                if not is_floor_file:
                    tmp_scorer = build_proxy_scorer(
                        proxy_model_address=addr,
                        proxy_eval_mode="online_paired_probe",
                        offload_proxy_to_cpu=cp_cfg.offload_proxy_to_cpu,
                        max_seq_len=cp_cfg.proxy_max_seq_len,
                        batch_size=cp_cfg.proxy_batch_size,
                        source_tokenizer_name=source_tokenizer_name,
                        http_model_name=cp_cfg.http_model_name,
                        http_timeout_sec=cp_cfg.http_timeout_sec,
                        trust_remote_code=cp_cfg.trust_remote_code,
                    )
                    offline_scorer_fn = lambda docs: tmp_scorer.score_texts(docs).to_dict()

            build_clustered_cos_ibm_index(
                dataset_class_args=class_args,
                source_tokenizer_name=source_tokenizer_name,
                output_dir=index_dir,
                tokenizer=tokenizer,
                total_clusters=cp_cfg.total_clusters,
                clusters_per_shard=cp_cfg.clusters_per_shard,
                macro_groups_per_shard=cp_cfg.macro_groups_per_shard,
                sample_docs_per_cluster=cp_cfg.sample_docs_per_cluster,
                proxy_docs_per_cluster=cp_cfg.proxy_docs_per_cluster,
                embedder_model_name=cp_cfg.embedder_model_name,
                proxy_scorer=offline_scorer_fn,
                proxy_model_address=cp_cfg.proxy_model_address,
                quality_min_mult=cp_cfg.quality_min_mult,
                quality_max_mult=cp_cfg.quality_max_mult,
                seed=args.random_args.seed,
            )
        if is_dist:
            torch.distributed.barrier()

    proxy_scorer: Optional[BaseProxyScorer] = None
    if cp_cfg.proxy_model_address:
        proxy_scorer = build_proxy_scorer(
            proxy_model_address=cp_cfg.proxy_model_address,
            proxy_eval_mode=cp_cfg.proxy_eval_mode,
            offload_proxy_to_cpu=cp_cfg.offload_proxy_to_cpu,
            max_seq_len=cp_cfg.proxy_max_seq_len,
            batch_size=cp_cfg.proxy_batch_size,
            source_tokenizer_name=source_tokenizer_name,
            http_model_name=cp_cfg.http_model_name,
            http_timeout_sec=cp_cfg.http_timeout_sec,
            trust_remote_code=cp_cfg.trust_remote_code,
        )

    token_byte_table = _build_fast_token_byte_table(tokenizer)
    (
        router_heads,
        n_features,
        arm_names_by_corpus,
        arm_names,
        arm_priors,
        quality_mults,
        ref_npb_list,
        _,
    ) = _load_cos_cluster_index(str(index_dir), corpora, corpus_priors)

    deduped = _dedup_corpus_names(corpora)
    arm_shard_names: List[str] = []
    arm_macro_groups: List[str] = []
    arm_init_proxy_npb: List[Optional[float]] = []
    arm_init_qmult: List[Optional[float]] = []
    flat_idx = 0
    for s_name, c_arms in zip(deduped, arm_names_by_corpus):
        m_grp = (
            str(cp_cfg.macro_groups_per_shard.get(s_name, s_name))
            if (cp_cfg.macro_groups_per_shard and isinstance(cp_cfg.macro_groups_per_shard, dict))
            else s_name
        )
        for a_name in c_arms:
            ref_val = ref_npb_list[flat_idx]
            q_val: Optional[float] = quality_mults[flat_idx] if ref_val is not None else None
            if proxy_scorer is not None and not proxy_scorer.supports_online_scoring:
                ext_floor = proxy_scorer.get_cached_floor(a_name, cluster_id=flat_idx)
                if ext_floor is None and "::" in a_name:
                    ext_floor = proxy_scorer.get_cached_floor(a_name.replace("::", ":"), cluster_id=flat_idx)
                if ext_floor is not None:
                    ref_val = ext_floor
                    q_val = None
            arm_shard_names.append(s_name)
            arm_macro_groups.append(m_grp)
            arm_init_proxy_npb.append(ref_val)
            arm_init_qmult.append(q_val)
            flat_idx += 1

    scheduler = ClusteredProxyZPDScheduler(
        arm_names=arm_names,
        base_priors=arm_priors,
        cfg=cp_cfg,
        shard_names=arm_shard_names,
        macro_groups=arm_macro_groups,
        initial_proxy_npb=arm_init_proxy_npb,
        quality_multipliers=arm_init_qmult if all(q is not None for q in arm_init_qmult) else None,
    )
    if zpd_lp_state is not None:
        scheduler.load_state_dict(zpd_lp_state.get("scheduler"))

    weights_shm = torch.tensor(scheduler.get_weights(), dtype=torch.float64).share_memory_()
    train_dataloader = build_semantic_experimental_data_loader(
        cfg,
        tokenizer,
        router_heads=router_heads,
        n_features=n_features,
        arm_weights=scheduler.get_weights(),
        weights_shm=weights_shm,
        token_byte_table=token_byte_table,
    )
    probe_batches_per_arm = _build_zpd_lp_semantic_probe_batches(
        cfg,
        tokenizer,
        corpora=corpora,
        router_heads=router_heads,
        n_features=n_features,
        arm_names_by_corpus=arm_names_by_corpus,
        micro_batch_size=micro_batch_size,
        probe_steps=cp_cfg.probe_steps,
        token_byte_table=token_byte_table,
    )

    controller = ClusteredProxyZPDController(
        scheduler=scheduler,
        weights_shm=weights_shm,
        probe_batches_per_arm=probe_batches_per_arm,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        student_tokenizer=tokenizer,
        proxy_scorer=proxy_scorer,
    )
    if zpd_lp_state is not None:
        controller.load_state_dict(zpd_lp_state)
    ZPDLPController.set_active(controller)  # type: ignore[arg-type]
    try:
        train_dataloader.zpd_lp_controller = controller
    except Exception:
        pass

    log_rank_0(
        logging.INFO,
        f"> [Clustered64-Proxy-ZPD COS] Created {len(arm_names)} semantic arms "
        f"(mode={cp_cfg.proxy_eval_mode}, crosstalk={cp_cfg.enable_task_crosstalk}, index={index_dir})",
    )
    return train_dataloader, [], []


def get_clustered_proxy_zpd_dataloaders(
    args: TrainingArgs,
    tokenizer: Any,
    consumed_samples: int,
    cp_cfg: ClusteredProxyZPDConfig,
    zpd_lp_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, List[Optional[Iterable]], List[Optional[Iterable]]]:
    """Build 64-Cluster Semantic + Proxy `ZPD+LP` training DataLoader alongside standard
    baseline-matched static-blend `val` & `test` DataLoaders for `MegatronDataset`,
    `RetokenizedMegatronDataset`, or COS/Parquet/Arrow `FSDPDataset` / `IBMDataset`.
    """
    assert len(args.datasets) == 1
    ds_cfg = args.datasets[0]
    class_name = ds_cfg.class_name
    class_args = ds_cfg.class_args

    if class_name in ("FSDPDataset", "IBMDataset"):
        return _get_clustered_proxy_zpd_cos_ibm_dataloaders(
            args=args,
            tokenizer=tokenizer,
            cp_cfg=cp_cfg,
            zpd_lp_state=zpd_lp_state,
        )

    assert ds_cfg.max_input_tokens is None
    assert ds_cfg.max_output_tokens is None
    assert ds_cfg.input_format == INPUT_FORMAT
    assert ds_cfg.output_format == OUTPUT_FORMAT

    is_retok = class_name == "RetokenizedMegatronDataset"
    if class_name not in ("MegatronDataset", "RetokenizedMegatronDataset"):
        raise ValueError(
            f"Clustered Proxy ZPD+LP supports MegatronDataset, RetokenizedMegatronDataset, "
            f"and FSDPDataset/IBMDataset, got {class_name!r}"
        )

    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size
    assert args.distributed_args.num_pipeline_stages == 1, "Clustered Proxy ZPD+LP requires num_pipeline_stages == 1"

    dl_world_size = ProcessGroupManager.get_data_loading_world_size() if ProcessGroupManager.is_initialized() else 1
    dl_rank = ProcessGroupManager.get_data_loading_rank() if ProcessGroupManager.is_initialized() else 0
    is_tp_first = (not ProcessGroupManager.is_initialized()) or ProcessGroupManager.is_tensor_parallel_first_rank()

    if global_batch_size is None:
        global_batch_size = micro_batch_size * gradient_accumulation_steps * dl_world_size

    blend_raw = class_args.get("data_prefix") or class_args.get("data_path") or class_args.get("train_data_path")
    if blend_raw is None:
        raise ValueError("Dataset class_args requires `data_path` or `data_prefix`")
    prefixes, shard_weights = _parse_megatron_blend(blend_raw)
    shard_names = dedup_shard_names(prefixes)

    source_tokenizer_name = str(
        class_args.get("source_tokenizer_name") or args.tokenizer_args.tokenizer_name
    )

    index_dir, index_meta, proxy_scorer = _resolve_or_build_cluster_index(
        args=args,
        cp_cfg=cp_cfg,
        prefixes=prefixes,
        shard_weights=shard_weights,
        source_tokenizer_name=source_tokenizer_name,
    )

    # Resolve exact student decode/byte-counting tokenizer (crucial for Compact-4k & raw UTF-8 bytes!)
    if is_retok:
        target_mode = str(class_args["target_mode"])
        if target_mode == "compact4k":
            student_tok_for_bytes: Any = ExactLUTCompact4kTokenizer(
                source_tokenizer_name=source_tokenizer_name,
                compact_vocab_json=class_args.get("compact_vocab_json"),
            )
        elif target_mode == "bytes":
            student_tok_for_bytes = _RawBytesTokenizerAdapter()
        else:
            tgt_tok_name = class_args.get("target_tokenizer_name", args.tokenizer_args.tokenizer_name)
            student_tok_for_bytes = AutoTokenizer.from_pretrained(tgt_tok_name)
    else:
        student_tok_for_bytes = tokenizer

    sequence_length = int(class_args["sequence_length"])
    eval_steps = int(class_args.get("eval_steps", 4))
    eval_interval = args.training_parameters.eval_interval or args.training_parameters.num_training_steps
    random_seed = int(class_args.get("seed", args.random_args.seed))
    split_str = str(class_args.get("split", "99,0.5,0.5"))

    train_samples = args.training_parameters.num_training_steps * global_batch_size
    val_samples = (args.training_parameters.num_training_steps // max(1, eval_interval) + 2) * eval_steps * global_batch_size
    test_samples = eval_steps * global_batch_size

    # Lookup cluster metadata rows grouped by shard_name
    meta_by_shard: Dict[str, List[Any]] = {}
    for c_row in index_meta.clusters:
        meta_by_shard.setdefault(c_row.shard_name, []).append(c_row)

    k_default = allocate_clusters_per_shard(
        shard_names=shard_names,
        shard_weights=shard_weights,
        total_clusters=cp_cfg.total_clusters,
        explicit_clusters_per_shard=cp_cfg.clusters_per_shard,
    )

    arm_names: List[str] = []
    arm_priors: List[float] = []
    arm_shard_names: List[str] = []
    arm_macro_groups: List[str] = []
    arm_init_proxy_npb: List[Optional[float]] = []
    arm_init_qmult: List[Optional[float]] = []

    probe_total_samples = max(16, cp_cfg.probe_steps * micro_batch_size * dl_world_size)
    accelerator = Accelerator.get_accelerator()
    num_workers = (
        0
        if accelerator in [Accelerator.mps, Accelerator.trainium]
        else int(class_args.get("num_workers", 4 if is_retok else 2))
    )
    pin_memory = accelerator not in [Accelerator.mps, Accelerator.trainium]

    if not is_retok:
        compile_helpers()
        node_uses_local_storage = bool(class_args.get("node_uses_local_storage", False))
        base_cache_path = class_args.get("data_cache_path")
        fim_rate = float(class_args.get("fim_rate", 0))
        fim_spm_rate = float(class_args.get("fim_spm_rate", 0.5))
        split_vector = parse_and_normalize_split(split_str)

        arm_specs_gpt: List[Tuple[Optional[MMapIndexedDataset], Optional[np.ndarray], Optional[np.ndarray]]] = []
        val_shard_datasets: List[Optional[GPTDataset]] = []
        test_shard_datasets: List[Optional[GPTDataset]] = []
        val_sizes_per_shard = [int(math.ceil(val_samples * w * 1.005)) for w in shard_weights]
        test_sizes_per_shard = [int(math.ceil(test_samples * w * 1.005)) for w in shard_weights]

        for s_idx, (prefix, s_weight, s_name) in enumerate(zip(prefixes, shard_weights, shard_names)):
            idx_path = _resolve_idx_path(prefix, node_uses_local_storage, base_cache_path)
            s_rows = sorted(meta_by_shard.get(s_name, []), key=lambda r: r.local_cluster_id)
            k_s = len(s_rows) if s_rows else k_default[s_idx]

            if is_tp_first:
                indexed_ds = MMapIndexedDataset(prefix, GPTDataset.is_multimodal(), idx_path=idx_path)
                total_elems = (
                    indexed_ds.sequence_lengths.shape[0]
                    if GPTDataset.is_split_by_sequence()
                    else indexed_ds.document_indices.shape[0] - 1
                )
                bounds = _get_split_indices(split_vector, total_elems)
                idx_dtype = _get_appropriate_dtype_for_range(bounds)
                split_indices = [
                    np.arange(start=bounds[i], stop=bounds[i + 1], step=1, dtype=idx_dtype)
                    for i, _ in enumerate(Split)
                ]
                train_doc_idx = split_indices[Split.train.value]
                val_doc_idx = split_indices[Split.valid.value]
                probe_doc_idx = (
                    val_doc_idx
                    if val_doc_idx.size > 0
                    else train_doc_idx[-min(max(16, k_s * 4), max(1, train_doc_idx.size // 20)) :]
                )

                mm_path = index_dir / doc_cluster_memmap_filename(s_name)
                doc_cids = np.memmap(mm_path, dtype=np.uint8, mode="r", shape=(len(indexed_ds),))
                k_eff = min(k_s, max(1, int(train_doc_idx.size)))
                train_clusters = partition_doc_indices_by_cluster(train_doc_idx, doc_cids, k_eff)
                probe_clusters = partition_doc_indices_by_cluster(
                    probe_doc_idx, doc_cids, k_eff, fallback_pool=train_doc_idx
                )
                tok_totals = [
                    float(np.sum(indexed_ds.sequence_lengths[arr], dtype=np.int64))
                    for arr in train_clusters
                ]
                tot_s_toks = max(1.0, sum(tok_totals))
                cluster_shares = [max(1.0e-6, tc / tot_s_toks) for tc in tok_totals]
                cs_sum = sum(cluster_shares)
                cluster_shares = [c / cs_sum for c in cluster_shares]
            else:
                indexed_ds = None
                split_indices = [None for _ in Split]
                k_eff = k_s
                train_clusters = [None] * k_eff
                probe_clusters = [None] * k_eff
                cluster_shares = [1.0 / k_eff] * k_eff

            if ProcessGroupManager.is_initialized() and ProcessGroupManager.is_tensor_parallel_enabled():
                cluster_shares = ProcessGroupManager.broadcast_object(
                    cluster_shares if is_tp_first else None,
                    src=ProcessGroupManager.get_tensor_parallel_first_rank(),
                    group=ProcessGroupManager.get_tensor_parallel_group(),
                )
                k_eff = len(cluster_shares)

            for c_i in range(k_eff):
                row = s_rows[c_i] if c_i < len(s_rows) else None
                a_name = _sanitize_name(row.arm_name if row is not None else f"{s_name}:c{c_i:02d}")
                m_grp = str(row.macro_group) if row is not None else s_name
                if cp_cfg.macro_groups_per_shard:
                    if isinstance(cp_cfg.macro_groups_per_shard, dict):
                        m_grp = str(cp_cfg.macro_groups_per_shard.get(s_name, m_grp))

                ref_val = row.ref_nats_per_byte if row is not None else None
                q_val = row.quality_mult if (row is not None and row.ref_nats_per_byte is not None) else None
                if proxy_scorer is not None and not proxy_scorer.supports_online_scoring:
                    ext_floor = proxy_scorer.get_cached_floor(a_name, cluster_id=len(arm_names))
                    if ext_floor is not None:
                        ref_val = ext_floor
                        q_val = None  # Recompute within-shard quality multipliers from external floor file!

                arm_names.append(a_name)
                arm_priors.append(float(s_weight) * float(cluster_shares[c_i]))
                arm_shard_names.append(s_name)
                arm_macro_groups.append(m_grp)
                arm_init_proxy_npb.append(ref_val)
                arm_init_qmult.append(q_val)
                arm_specs_gpt.append((indexed_ds, train_clusters[c_i], probe_clusters[c_i]))

            val_shard_datasets.append(
                None
                if split_vector[Split.valid.value] == 0.0
                else _build_generic_dataset(
                    GPTDataset,
                    node_uses_local_storage=node_uses_local_storage,
                    indexed_dataset=indexed_ds,
                    indexed_indices=split_indices[Split.valid.value],
                    num_samples=max(1, val_sizes_per_shard[s_idx]),
                    index_split=Split.valid,
                    tokenizer=tokenizer,
                    sequence_length=sequence_length,
                    name=None,
                    split=split_str,
                    path_to_cache=base_cache_path,
                    fim_rate=fim_rate,
                    fim_spm_rate=fim_spm_rate,
                    random_seed=random_seed,
                )
            )
            test_shard_datasets.append(
                None
                if split_vector[Split.test.value] == 0.0
                else _build_generic_dataset(
                    GPTDataset,
                    node_uses_local_storage=node_uses_local_storage,
                    indexed_dataset=indexed_ds,
                    indexed_indices=split_indices[Split.test.value],
                    num_samples=max(1, test_sizes_per_shard[s_idx]),
                    index_split=Split.test,
                    tokenizer=tokenizer,
                    sequence_length=sequence_length,
                    name=None,
                    split=split_str,
                    path_to_cache=base_cache_path,
                    fim_rate=fim_rate,
                    fim_spm_rate=fim_spm_rate,
                    random_seed=random_seed,
                )
            )

        scheduler = ClusteredProxyZPDScheduler(
            arm_names=arm_names,
            base_priors=arm_priors,
            cfg=cp_cfg,
            shard_names=arm_shard_names,
            macro_groups=arm_macro_groups,
            initial_proxy_npb=arm_init_proxy_npb,
            quality_multipliers=arm_init_qmult if all(q is not None for q in arm_init_qmult) else None,
        )
        if zpd_lp_state is not None:
            scheduler.load_state_dict(zpd_lp_state.get("scheduler"))

        caps = scheduler.get_caps()
        train_arm_datasets: List[Any] = []
        probe_batches_per_arm: Optional[List[List[torch.Tensor]]] = [] if is_tp_first else None

        for arm_idx, ((indexed_ds, tr_idx, pr_idx), a_name, prior, cap) in enumerate(
            zip(arm_specs_gpt, arm_names, arm_priors, caps)
        ):
            arm_cache = (
                os.path.join(base_cache_path, "clustered_zpd_arms", a_name.replace(":", "_"))
                if base_cache_path is not None
                else None
            )
            arm_target_samples = max(64, int(math.ceil(train_samples * max(prior, cap) * 1.01)))
            tr_arm_ds = _build_generic_dataset(
                GPTDataset,
                node_uses_local_storage=node_uses_local_storage,
                indexed_dataset=indexed_ds,
                indexed_indices=tr_idx,
                num_samples=arm_target_samples,
                index_split=Split.train,
                tokenizer=tokenizer,
                sequence_length=sequence_length,
                name=f"czpd_{a_name}",
                split=split_str,
                path_to_cache=arm_cache,
                fim_rate=fim_rate,
                fim_spm_rate=fim_spm_rate,
                random_seed=random_seed + 17 * arm_idx,
            )
            if tr_arm_ds is not None:
                train_arm_datasets.append(tr_arm_ds)

            pr_arm_ds = _build_generic_dataset(
                GPTDataset,
                node_uses_local_storage=node_uses_local_storage,
                indexed_dataset=indexed_ds,
                indexed_indices=pr_idx,
                num_samples=probe_total_samples,
                index_split=Split.valid,
                tokenizer=tokenizer,
                sequence_length=sequence_length,
                name=f"czpd_{a_name}",
                split=split_str,
                path_to_cache=arm_cache,
                fim_rate=fim_rate,
                fim_spm_rate=fim_spm_rate,
                random_seed=random_seed + 1009 + 17 * arm_idx,
            )
            if is_tp_first and pr_arm_ds is not None:
                n_pr = len(pr_arm_ds)
                arm_batches: List[torch.Tensor] = []
                for s in range(cp_cfg.probe_steps):
                    base_offset = (s * dl_world_size + dl_rank) * micro_batch_size
                    rows = [
                        torch.as_tensor(pr_arm_ds[(base_offset + b) % n_pr]["text"], dtype=torch.long)
                        for b in range(micro_batch_size)
                    ]
                    arm_batches.append(torch.stack(rows, dim=0))
                probe_batches_per_arm.append(arm_batches)

        def _assemble_gpt_eval(shard_ds_list: List[Optional[GPTDataset]], is_val: bool):
            if all(d is None for d in shard_ds_list):
                return [None]
            if len(shard_ds_list) == 1:
                return [shard_ds_list[0]]
            blended = _build_generic_dataset(
                BlendedDataset,
                node_uses_local_storage=node_uses_local_storage,
                datasets=shard_ds_list,
                weights=shard_weights,
                size=sum(val_sizes_per_shard) if is_val else sum(test_sizes_per_shard),
                path_to_cache=base_cache_path,
            )
            return [blended]

        val_ds_list = _assemble_gpt_eval(val_shard_datasets, is_val=True)
        test_ds_list = _assemble_gpt_eval(test_shard_datasets, is_val=False)

    else:
        # `RetokenizedMegatronDataset` (`compact4k` / `bytes` / `hf_tokenizer`)
        parts = [float(x) for x in split_str.split(",")]
        s_tot = sum(parts)
        p_tr = parts[0] / s_tot
        p_va = parts[1] / s_tot

        target_mode = str(class_args["target_mode"])
        compact_vocab_json = class_args.get("compact_vocab_json")
        target_tokenizer_name = class_args.get("target_tokenizer_name", args.tokenizer_args.tokenizer_name)

        shared_shards = [MMapIndexedDataset(p) for p in prefixes]
        arm_specs_retok: List[Tuple[str, MMapIndexedDataset, np.ndarray, np.ndarray]] = []

        for s_idx, (prefix, indexed_ds, s_weight, s_name) in enumerate(
            zip(prefixes, shared_shards, shard_weights, shard_names)
        ):
            n_docs = len(indexed_ds)
            tr_hi = min(n_docs, max(1, int(round(p_tr * n_docs))))
            va_lo = int(round(p_tr * n_docs))
            va_hi = min(n_docs, max(va_lo + 1, int(round((p_tr + p_va) * n_docs))))

            train_doc_idx = np.arange(0, tr_hi, dtype=np.int64)
            probe_doc_idx = np.arange(va_lo, va_hi, dtype=np.int64)
            s_rows = sorted(meta_by_shard.get(s_name, []), key=lambda r: r.local_cluster_id)
            k_s = len(s_rows) if s_rows else k_default[s_idx]
            if probe_doc_idx.size == 0:
                probe_doc_idx = train_doc_idx[-min(max(16, k_s * 4), max(1, train_doc_idx.size // 20)) :]

            mm_path = index_dir / doc_cluster_memmap_filename(s_name)
            doc_cids = np.memmap(mm_path, dtype=np.uint8, mode="r", shape=(n_docs,))
            k_eff = min(k_s, max(1, int(train_doc_idx.size)))
            train_clusters = partition_doc_indices_by_cluster(train_doc_idx, doc_cids, k_eff)
            probe_clusters = partition_doc_indices_by_cluster(
                probe_doc_idx, doc_cids, k_eff, fallback_pool=train_doc_idx
            )
            tok_totals = [
                float(np.sum(indexed_ds.sequence_lengths[arr], dtype=np.int64))
                for arr in train_clusters
            ]
            tot_s_toks = max(1.0, sum(tok_totals))
            cluster_shares = [max(1.0e-6, tc / tot_s_toks) for tc in tok_totals]
            cs_sum = sum(cluster_shares)
            cluster_shares = [c / cs_sum for c in cluster_shares]

            for c_i in range(k_eff):
                row = s_rows[c_i] if c_i < len(s_rows) else None
                a_name = _sanitize_name(row.arm_name if row is not None else f"{s_name}:c{c_i:02d}")
                m_grp = str(row.macro_group) if row is not None else s_name
                if cp_cfg.macro_groups_per_shard and isinstance(cp_cfg.macro_groups_per_shard, dict):
                    m_grp = str(cp_cfg.macro_groups_per_shard.get(s_name, m_grp))

                ref_val = row.ref_nats_per_byte if row is not None else None
                q_val = row.quality_mult if (row is not None and row.ref_nats_per_byte is not None) else None
                if proxy_scorer is not None and not proxy_scorer.supports_online_scoring:
                    ext_floor = proxy_scorer.get_cached_floor(a_name, cluster_id=len(arm_names))
                    if ext_floor is not None:
                        ref_val = ext_floor
                        q_val = None

                arm_names.append(a_name)
                arm_priors.append(float(s_weight) * float(cluster_shares[c_i]))
                arm_shard_names.append(s_name)
                arm_macro_groups.append(m_grp)
                arm_init_proxy_npb.append(ref_val)
                arm_init_qmult.append(q_val)
                arm_specs_retok.append((prefix, indexed_ds, train_clusters[c_i], probe_clusters[c_i]))

        scheduler = ClusteredProxyZPDScheduler(
            arm_names=arm_names,
            base_priors=arm_priors,
            cfg=cp_cfg,
            shard_names=arm_shard_names,
            macro_groups=arm_macro_groups,
            initial_proxy_npb=arm_init_proxy_npb,
            quality_multipliers=arm_init_qmult if all(q is not None for q in arm_init_qmult) else None,
        )
        if zpd_lp_state is not None:
            scheduler.load_state_dict(zpd_lp_state.get("scheduler"))

        caps = scheduler.get_caps()
        train_arm_datasets = []
        probe_batches_per_arm = []

        for arm_idx, ((prefix, indexed_ds, tr_idx, pr_idx), prior, cap) in enumerate(
            zip(arm_specs_retok, arm_priors, caps)
        ):
            arm_target_samples = max(64, int(math.ceil(train_samples * max(prior, cap) * 1.01)))
            tr_arm_ds = RetokenizedMegatronDataset(
                data_prefix=prefix,
                source_tokenizer_name=source_tokenizer_name,
                target_mode=target_mode,
                sequence_length=sequence_length,
                num_samples=arm_target_samples,
                compact_vocab_json=compact_vocab_json,
                target_tokenizer_name=target_tokenizer_name,
                seed=random_seed + 17 * arm_idx,
                sequential=False,
                explicit_doc_indices=[tr_idx],
                shared_datasets=[indexed_ds],
            )
            train_arm_datasets.append(tr_arm_ds)

            pr_arm_ds = RetokenizedMegatronDataset(
                data_prefix=prefix,
                source_tokenizer_name=source_tokenizer_name,
                target_mode=target_mode,
                sequence_length=sequence_length,
                num_samples=probe_total_samples,
                compact_vocab_json=compact_vocab_json,
                target_tokenizer_name=target_tokenizer_name,
                seed=random_seed + 1009 + 17 * arm_idx,
                sequential=True,
                explicit_doc_indices=[pr_idx],
                shared_datasets=[indexed_ds],
            )
            n_pr = len(pr_arm_ds)
            arm_batches = []
            for s in range(cp_cfg.probe_steps):
                base_offset = (s * dl_world_size + dl_rank) * micro_batch_size
                rows = [pr_arm_ds[(base_offset + b) % n_pr]["text"] for b in range(micro_batch_size)]
                arm_batches.append(torch.stack(rows, dim=0))
            probe_batches_per_arm.append(arm_batches)

        common_eval = dict(
            data_prefix=blend_raw,
            source_tokenizer_name=source_tokenizer_name,
            target_mode=target_mode,
            sequence_length=sequence_length,
            compact_vocab_json=compact_vocab_json,
            target_tokenizer_name=target_tokenizer_name,
            shared_datasets=shared_shards,
        )
        val_ds_list = [
            RetokenizedMegatronDataset(
                **common_eval, num_samples=val_samples, split_range=(p_tr, p_tr + p_va), seed=random_seed + 1, sequential=True
            )
        ]
        test_ds_list = [
            RetokenizedMegatronDataset(
                **common_eval, num_samples=test_samples, split_range=(p_tr + p_va, 1.0), seed=random_seed + 2, sequential=True
            )
        ]

    # Assemble DynamicZPDLPMegatronDataset (`weights_shm` in OS shared memory!) + Controller
    if is_tp_first or is_retok:
        dyn_train_ds = DynamicZPDLPMegatronDataset(
            arms=train_arm_datasets,
            arm_names=arm_names,
            initial_weights=scheduler.get_weights(),
            size=train_samples,
            seed=random_seed,
        )
        weights_shm = dyn_train_ds.weights_shm
        raw_train_dl = ResumableDataLoader(
            dyn_train_ds,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(dyn_train_ds),
                consumed_samples=consumed_samples,
                micro_batch_size=micro_batch_size,
                num_replicas=dl_world_size,
                rank=dl_rank,
            ),
            multiprocessing_context="fork" if accelerator == Accelerator.tpu else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    else:
        weights_shm = None
        raw_train_dl = None

    controller = ClusteredProxyZPDController(
        scheduler=scheduler,
        weights_shm=weights_shm,
        probe_batches_per_arm=probe_batches_per_arm,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
        student_tokenizer=student_tok_for_bytes,
        proxy_scorer=proxy_scorer,
    )
    if zpd_lp_state is not None:
        controller.load_state_dict(zpd_lp_state)
    ZPDLPController.set_active(controller)  # type: ignore[arg-type]

    train_iter = ZPDLPDataLoaderIterator(raw_train_dl, controller) if raw_train_dl is not None else None  # type: ignore[arg-type]

    def _make_eval_loader(ds: Any):
        if ds is None:
            return None
        dl = ResumableDataLoader(
            ds,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(ds),
                consumed_samples=0,
                micro_batch_size=micro_batch_size,
                num_replicas=dl_world_size,
                rank=dl_rank,
            ),
            multiprocessing_context="fork" if accelerator == Accelerator.tpu else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return iter(dl)

    val_loaders = [_make_eval_loader(d) for d in val_ds_list]
    test_loaders = [_make_eval_loader(d) for d in test_ds_list]

    log_rank_0(
        logging.INFO,
        f"> [Clustered64-Proxy-ZPD] Created {len(arm_names)} semantic arms "
        f"(mode={cp_cfg.proxy_eval_mode}, proxy={cp_cfg.proxy_model_address!r}, index={index_dir})",
    )
    return train_iter, val_loaders, test_loaders


_ORIGINAL_HOOKS: Dict[str, Callable[..., Any]] = {}


def install_clustered_proxy_zpd_hook(cp_cfg: ClusteredProxyZPDConfig) -> None:
    """Install in-process hook routing `lm_engine` pretraining dataloader creation to
    `get_clustered_proxy_zpd_dataloaders` without modifying any `lm_engine/` source files.
    """
    import lm_engine.training.data as data_pkg
    import lm_engine.training.data.pretraining as pretrain_mod
    import lm_engine.training.train as train_mod

    if not _ORIGINAL_HOOKS:
        _ORIGINAL_HOOKS["pretraining"] = pretrain_mod.get_pretraining_dataloaders
        _ORIGINAL_HOOKS["data"] = data_pkg.get_pretraining_dataloaders
        _ORIGINAL_HOOKS["train"] = train_mod.get_pretraining_dataloaders

    orig_fn = _ORIGINAL_HOOKS["pretraining"]

    def _hooked_get_pretraining_dataloaders(
        args: TrainingArgs,
        tokenizer: Any,
        consumed_samples: int,
        zpd_lp_state: Optional[Dict[str, Any]] = None,
    ):
        if cp_cfg.enabled:
            return get_clustered_proxy_zpd_dataloaders(
                args=args,
                tokenizer=tokenizer,
                consumed_samples=consumed_samples,
                cp_cfg=cp_cfg,
                zpd_lp_state=zpd_lp_state,
            )
        return orig_fn(args, tokenizer, consumed_samples, zpd_lp_state=zpd_lp_state)

    pretrain_mod.get_pretraining_dataloaders = _hooked_get_pretraining_dataloaders
    data_pkg.get_pretraining_dataloaders = _hooked_get_pretraining_dataloaders
    train_mod.get_pretraining_dataloaders = _hooked_get_pretraining_dataloaders


def uninstall_clustered_proxy_zpd_hook() -> None:
    """Restore original `lm_engine` `get_pretraining_dataloaders` references."""
    if not _ORIGINAL_HOOKS:
        return
    import lm_engine.training.data as data_pkg
    import lm_engine.training.data.pretraining as pretrain_mod
    import lm_engine.training.train as train_mod

    pretrain_mod.get_pretraining_dataloaders = _ORIGINAL_HOOKS["pretraining"]
    data_pkg.get_pretraining_dataloaders = _ORIGINAL_HOOKS["data"]
    train_mod.get_pretraining_dataloaders = _ORIGINAL_HOOKS["train"]
    _ORIGINAL_HOOKS.clear()


@contextmanager
def clustered_proxy_zpd_context(cp_cfg: ClusteredProxyZPDConfig) -> Iterator[None]:
    """Context manager installing and cleanly restoring the 64-cluster proxy ZPD+LP hook."""
    install_clustered_proxy_zpd_hook(cp_cfg)
    try:
        yield
    finally:
        uninstall_clustered_proxy_zpd_hook()
