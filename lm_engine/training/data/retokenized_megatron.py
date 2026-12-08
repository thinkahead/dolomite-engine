# **************************************************
# Zero-Disk On-The-Fly Retokenized Megatron Dataset
# **************************************************

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from ...accelerator import Accelerator
from ...tokenizers.compact4k import _build_retokenize_lut, _extract_token_raw_bytes, _gpt2_unicode_to_bytes
from ..arguments import TrainingArgs
from ..logging_utils import log_rank_0
from ..parallel import ProcessGroupManager
from .dataloader import ResumableDataLoader
from .megatron.indexed_dataset import MMapIndexedDataset
from .megatron.sampler import MegatronBatchSampler


class RetokenizedMegatronDataset(Dataset):
    """Zero-disk-overhead dataset reading existing Megatron .bin/.idx shard(s) and retokenizing
    on-the-fly in DataLoader worker RAM to raw UTF-8 bytes, Compact-4k pieces, or another HF tokenizer.

    Optionally accepts `explicit_doc_indices: list[np.ndarray] | None` (one int array of document indices
    per shard) so curriculum schedulers (`ZPD+LP`) can construct per-shard/per-tier sub-datasets cleanly!
    """

    def __init__(
        self,
        data_prefix: str | list,
        source_tokenizer_name: str,
        target_mode: str,
        sequence_length: int,
        num_samples: int,
        split_range: tuple[float, float] = (0.0, 0.99),
        compact_vocab_json: str | None = None,
        target_tokenizer_name: str | None = None,
        seed: int = 42,
        sequential: bool = False,
        explicit_doc_indices: list[np.ndarray] | None = None,
        shared_datasets: list[MMapIndexedDataset] | None = None,
    ) -> None:
        super().__init__()
        self.source_tokenizer_name = source_tokenizer_name
        self.target_mode = target_mode
        self.sequence_length = int(sequence_length)
        self.num_samples = int(num_samples)
        self.compact_vocab_json = compact_vocab_json
        self.target_tokenizer_name = target_tokenizer_name
        self.seed = int(seed)
        self.sequential = bool(sequential)
        self._chunk = self.sequence_length + 1

        if isinstance(data_prefix, str):
            weights = [1.0]
            prefixes = [data_prefix]
        elif isinstance(data_prefix, list) and len(data_prefix) == 1:
            weights = [1.0]
            prefixes = [str(data_prefix[0])]
        elif isinstance(data_prefix, list) and len(data_prefix) >= 2 and len(data_prefix) % 2 == 0:
            weights = [float(data_prefix[i]) for i in range(0, len(data_prefix), 2)]
            prefixes = [str(data_prefix[i + 1]) for i in range(0, len(data_prefix), 2)]
        else:
            raise ValueError(f"Invalid data_prefix format: {data_prefix}")

        w_sum = sum(weights)
        self._shard_cdf = np.cumsum([w / w_sum for w in weights], dtype=np.float64)
        self._shard_cdf[-1] = 1.0
        self._prefixes = prefixes

        self._datasets = shared_datasets if shared_datasets is not None else [MMapIndexedDataset(p) for p in prefixes]
        self._explicit_doc_indices = explicit_doc_indices
        self._doc_ranges: list[tuple[int, int]] = []
        if explicit_doc_indices is not None:
            assert len(explicit_doc_indices) == len(self._datasets)
            for arr in explicit_doc_indices:
                assert arr.size > 0
                self._doc_ranges.append((0, int(arr.size)))
        else:
            for ds in self._datasets:
                n_docs = len(ds)
                lo = int(round(split_range[0] * n_docs))
                hi = min(n_docs, max(lo + 1, int(round(split_range[1] * n_docs))))
                self._doc_ranges.append((lo, max(1, hi - lo)))
        self._n_split_docs = sum(n for _, n in self._doc_ranges)
        self._ds = self._datasets[0]

        self._lut: list[list[int]] | None = None
        self._eod_id: int = 0
        self._src_tok = None
        self._tgt_tok = None

    def _ensure_init(self) -> None:
        if self._lut is not None or self._tgt_tok is not None:
            return
        if self.target_mode in ("bytes", "compact4k"):
            self._lut, self._eod_id, _ = _build_retokenize_lut(
                source_tokenizer_name=self.source_tokenizer_name,
                target_mode=self.target_mode,
                compact_vocab_json=self.compact_vocab_json,
            )
        else:
            self._src_tok = AutoTokenizer.from_pretrained(self.source_tokenizer_name)
            self._tgt_tok = AutoTokenizer.from_pretrained(self.target_tokenizer_name)
            self._eod_id = int(self._tgt_tok.eos_token_id)

    def __len__(self) -> int:
        return self.num_samples

    def _encode_doc(self, doc_ids: np.ndarray) -> list[int]:
        if self.target_mode in ("bytes", "compact4k"):
            lut = self._lut
            lut_len = len(lut)
            out: list[int] = []
            for tid in doc_ids.tolist():
                if 0 <= tid < lut_len:
                    out.extend(lut[tid])
            if not out or out[-1] != self._eod_id:
                out.append(self._eod_id)
            return out
        text = self._src_tok.decode(doc_ids.tolist(), skip_special_tokens=True)
        out = self._tgt_tok.encode(text, add_special_tokens=False)
        out.append(self._eod_id)
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_init()
        if self.sequential:
            u_seq = (idx * 0.6180339887498949) % 1.0
            shard_idx = int(np.searchsorted(self._shard_cdf, u_seq, side="right"))
            shard_idx = min(shard_idx, len(self._datasets) - 1)
            doc_lo, n_docs = self._doc_ranges[shard_idx]
            doc_offset = idx % n_docs
            start_seed = idx
        else:
            z = (int(idx) + self.seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            u = (z & 0xFFFFFFFF) / 4294967296.0
            shard_idx = int(np.searchsorted(self._shard_cdf, u, side="right"))
            shard_idx = min(shard_idx, len(self._datasets) - 1)
            doc_lo, n_docs = self._doc_ranges[shard_idx]
            doc_offset = int((z >> 16) % n_docs)
            start_seed = int(z >> 32)

        ds = self._datasets[shard_idx]
        explicit_arr = self._explicit_doc_indices[shard_idx] if self._explicit_doc_indices is not None else None
        buf: list[int] = []
        cur = doc_offset
        needed = self._chunk
        while len(buf) < needed:
            real_doc_id = int(explicit_arr[cur]) if explicit_arr is not None else (doc_lo + cur)
            doc = ds[real_doc_id]
            buf.extend(self._encode_doc(doc))
            cur = (cur + 1) % n_docs

        excess = len(buf) - needed
        if not self.sequential and excess > 0:
            off = start_seed % (excess + 1)
            buf = buf[off : off + needed]
        else:
            buf = buf[:needed]

        return {"text": torch.tensor(buf, dtype=torch.long)}


def get_retokenized_megatron_dataloaders(
    args: TrainingArgs, consumed_samples: int
) -> tuple[ResumableDataLoader, list[ResumableDataLoader], list[ResumableDataLoader]]:
    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    dl_world_size = ProcessGroupManager.get_data_loading_world_size() if ProcessGroupManager.is_initialized() else 1
    dl_rank = ProcessGroupManager.get_data_loading_rank() if ProcessGroupManager.is_initialized() else 0

    data_prefix = class_args.get("data_prefix") or class_args.get("data_path")
    assert data_prefix is not None, "RetokenizedMegatronDataset requires `data_prefix` (or `data_path`) in class_args"
    source_tokenizer_name = class_args["source_tokenizer_name"]
    target_mode = class_args["target_mode"]
    compact_vocab_json = class_args.get("compact_vocab_json", None)
    target_tokenizer_name = class_args.get("target_tokenizer_name", args.tokenizer_args.tokenizer_name)
    sequence_length = int(class_args["sequence_length"])
    seed = int(class_args.get("seed", args.random_args.seed))
    eval_steps = int(class_args.get("eval_steps", 4))
    num_workers = int(class_args.get("num_workers", 4))

    split_str = str(class_args.get("split", "99,0.5,0.5"))
    parts = [float(x) for x in split_str.split(",")]
    assert len(parts) == 3, f"split must have 3 comma-separated floats, got {split_str}"
    s_tot = sum(parts)
    p_tr = parts[0] / s_tot
    p_va = parts[1] / s_tot

    if global_batch_size is None:
        global_batch_size = micro_batch_size * gradient_accumulation_steps * dl_world_size

    train_samples = args.training_parameters.num_training_steps * global_batch_size
    eval_interval = args.training_parameters.eval_interval or args.training_parameters.num_training_steps
    val_samples = (args.training_parameters.num_training_steps // max(1, eval_interval) + 2) * eval_steps * global_batch_size
    test_samples = eval_steps * global_batch_size

    common = dict(
        data_prefix=data_prefix,
        source_tokenizer_name=source_tokenizer_name,
        target_mode=target_mode,
        sequence_length=sequence_length,
        compact_vocab_json=compact_vocab_json,
        target_tokenizer_name=target_tokenizer_name,
    )

    train_ds = RetokenizedMegatronDataset(
        **common, num_samples=train_samples, split_range=(0.0, p_tr), seed=seed, sequential=False
    )
    val_ds = RetokenizedMegatronDataset(
        **common, num_samples=val_samples, split_range=(p_tr, p_tr + p_va), seed=seed + 1, sequential=True
    )
    test_ds = RetokenizedMegatronDataset(
        **common, num_samples=test_samples, split_range=(p_tr + p_va, 1.0), seed=seed + 2, sequential=True
    )

    log_rank_0(
        logging.INFO,
        f"> RetokenizedMegatronDataset ({target_mode}, ZERO extra disk): prefix={data_prefix}, "
        f"train_docs={train_ds._n_split_docs:,}, val_docs={val_ds._n_split_docs:,}, seq_len={sequence_length}",
    )

    accelerator = Accelerator.get_accelerator()

    def _make_loader(ds: RetokenizedMegatronDataset, consumed: int):
        dl = ResumableDataLoader(
            ds,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(ds),
                consumed_samples=consumed,
                micro_batch_size=(
                    micro_batch_size if num_pipeline_stages == 1 else micro_batch_size * gradient_accumulation_steps
                ),
                num_replicas=dl_world_size,
                rank=dl_rank,
            ),
            multiprocessing_context="fork" if accelerator == Accelerator.tpu else None,
            num_workers=0 if accelerator in [Accelerator.mps, Accelerator.trainium] else num_workers,
            pin_memory=accelerator not in [Accelerator.mps, Accelerator.trainium],
        )
        return iter(dl)

    return _make_loader(train_ds, consumed_samples), [_make_loader(val_ds, 0)], [_make_loader(test_ds, 0)]
