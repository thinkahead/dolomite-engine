"""Configurable Proxy Model Scorer (`proxy_scorer.py`) with Tokenizer-Agnostic `nats/byte`
Normalization and Low-Overhead Cached / Online Paired-Probe / HTTP Endpoint Backends.

Supports ANY `proxy_model_address`:
  1. **Precomputed JSON / NPZ cluster-floor file** (`file:///path/to/proxy_floors.json`,
     `.../cluster64_proxy_meta.json`, or `.npz`): `0.0%` training overhead, `0 GB` VRAM.
  2. **Local checkpoint directory or HuggingFace Hub ID**:
     - Unsharded `dolomite-engine` (`lm_engine`) checkpoints (`gpt_base`, `learned_tokenizer`,
       `gpt_crosslayer`, `ladder_residual`, `palm` — including 32B-pretrained 400M anchors
       `lt_400M_bpe_cl100k` and `lt_400M_compact4k_conv_s1`!), OR
     - Standard HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` local paths or Hub IDs.
     Supports `offload_proxy_to_cpu=True` so the frozen `bf16` proxy uses **`0 GB` persistent
     GPU VRAM** during training steps and streams onto GPU only during periodic paired probes!
  3. **HTTP / HTTPS Inference Endpoint** (`http://host:port/v1/completions` for vLLM / SGLang /
     OpenAI-compatible logprob servers, or `http://host:port/score` batch endpoints).

All backends normalize cross-entropy NLL into **exact `nats/byte`** (`total_nll_nats / total_utf8_bytes`),
allowing a proxy with ANY tokenizer (e.g., `100k` BPE) to guide a student with ANY other tokenizer
(e.g., `4,096` `compact4k_conv_s1` or `256` raw UTF-8 bytes).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)
DEFAULT_HF_CACHE = "/proj/dmfexp/nima/.cache/huggingface"


def nats_per_byte_to_bpb(nats_per_byte: float) -> float:
    """Convert `nats/byte` to `bits/byte` (`bpb = nats_per_byte / ln(2)`)."""
    return float(nats_per_byte) / LN2


def nll_sum_and_bytes_to_nats_per_byte(total_nll_nats: float, total_utf8_bytes: int | float) -> float:
    """Tokenizer-invariant conversion from total sequence NLL (nats) and UTF-8 byte count."""
    denom = max(1.0, float(total_utf8_bytes))
    return float(total_nll_nats) / denom


@dataclass
class ProxyScoreResult:
    nats_per_byte: float
    total_nll_nats: float
    total_utf8_bytes: int
    total_tokens: int

    @property
    def bpb(self) -> float:
        return nats_per_byte_to_bpb(self.nats_per_byte)

    @property
    def bytes_per_token(self) -> float:
        return float(self.total_utf8_bytes) / float(max(1, self.total_tokens))

    def to_dict(self) -> Dict[str, float]:
        return {
            "nats_per_byte": self.nats_per_byte,
            "bpb": self.bpb,
            "total_nll_nats": self.total_nll_nats,
            "total_utf8_bytes": float(self.total_utf8_bytes),
            "total_tokens": float(self.total_tokens),
            "bytes_per_token": self.bytes_per_token,
        }


class TokenByteLengthTable:
    """Fast O(1) lookup table mapping token IDs -> exact UTF-8 byte counts (`0` for special EOD/PAD/BOS).

    Handles `ExactLUTCompact4kTokenizer`, byte-level BPE / Tiktoken `AutoTokenizer`, raw byte
    tokenizers, and arbitrary custom/mock tokenizers with `.decode([tid])`.
    """

    def __init__(self, byte_lengths: np.ndarray, special_ids: Sequence[int] = ()) -> None:
        self.byte_lengths = np.ascontiguousarray(byte_lengths, dtype=np.int32)
        self.special_ids = frozenset(int(x) for x in special_ids)
        self._gpu_cache: Dict[torch.device, torch.Tensor] = {}

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "TokenByteLengthTable":
        # 1. ExactLUTCompact4kTokenizer
        if hasattr(tokenizer, "_cid_to_bytes") and hasattr(tokenizer, "_eod_id"):
            vocab_sz = int(getattr(tokenizer, "vocab_size", len(tokenizer._cid_to_bytes) + 1))
            eod_id = int(tokenizer._eod_id)
            lengths = np.zeros((vocab_sz,), dtype=np.int32)
            for cid, raw_b in tokenizer._cid_to_bytes.items():
                if 0 <= int(cid) < vocab_sz and int(cid) != eod_id:
                    lengths[int(cid)] = len(raw_b)
            return cls(lengths, special_ids=[eod_id])

        # 2. HuggingFace PreTrainedTokenizer / AutoTokenizer via lm_engine raw-byte extractor
        if hasattr(tokenizer, "get_vocab"):
            try:
                from lm_engine.tokenizers.compact4k import _extract_token_raw_bytes

                raw_table, special_ids = _extract_token_raw_bytes(tokenizer)
                lengths = np.asarray([len(b) for b in raw_table], dtype=np.int32)
                for sid in special_ids:
                    if 0 <= int(sid) < lengths.shape[0]:
                        lengths[int(sid)] = 0
                return cls(lengths, special_ids=list(special_ids))
            except Exception:
                pass

        # 3. Generic fallback for custom / mock tokenizers supporting `.decode`
        vocab_sz = int(getattr(tokenizer, "vocab_size", 0) or (len(tokenizer) if hasattr(tokenizer, "__len__") else 256))
        special_ids_set: set[int] = set(getattr(tokenizer, "all_special_ids", []) or [])
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
            val = getattr(tokenizer, attr, None)
            if val is not None and int(val) >= 0:
                special_ids_set.add(int(val))

        lengths = np.zeros((vocab_sz,), dtype=np.int32)
        for tid in range(vocab_sz):
            if tid in special_ids_set:
                lengths[tid] = 0
                continue
            try:
                s = tokenizer.decode([tid], skip_special_tokens=True)
            except TypeError:
                s = tokenizer.decode([tid])
            lengths[tid] = len(s.encode("utf-8"))
        return cls(lengths, special_ids=list(special_ids_set))

    def count_target_bytes(self, labels: torch.Tensor | np.ndarray, ignore_index: int = -100) -> int:
        """Return exact total UTF-8 bytes across valid target token IDs (`labels != ignore_index`)."""
        if isinstance(labels, torch.Tensor):
            arr = labels.detach().cpu().numpy().reshape(-1)
        else:
            arr = np.asarray(labels).reshape(-1)
        valid = arr[(arr != ignore_index) & (arr >= 0) & (arr < self.byte_lengths.shape[0])]
        if valid.size == 0:
            return 0
        out_bytes = int(self.byte_lengths[valid].sum())
        # If an entire sequence consisted only of special tokens, guard denominator with valid token count
        return max(1, out_bytes) if arr.size > 0 else 0


def decode_probe_batch_texts(token_batch: torch.Tensor | np.ndarray, tokenizer: Any) -> List[str]:
    """Decode `(B, T + 1)` token batch into UTF-8 strings for cross-tokenizer or HTTP proxy scoring."""
    if isinstance(token_batch, torch.Tensor):
        arr = token_batch.detach().cpu().tolist()
    else:
        arr = np.asarray(token_batch).tolist()

    if hasattr(tokenizer, "batch_decode"):
        try:
            texts = tokenizer.batch_decode(arr, skip_special_tokens=True)
        except TypeError:
            texts = tokenizer.batch_decode(arr)
    else:
        texts = []
        for row in arr:
            try:
                texts.append(tokenizer.decode(row, skip_special_tokens=True))
            except TypeError:
                texts.append(tokenizer.decode(row))
    return [t.replace("<|endoftext|>", "").replace("<|end_of_text|>", "") for t in texts]


def _chunked_causal_nll_sum(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    chunk_tokens: int = 2048,
) -> Tuple[float, int]:
    """Compute `(total_nll_nats, valid_token_count)` in `fp32` chunks to cap temporary logit memory."""
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    n_tot = int(flat_labels.numel())
    nll_sum = 0.0
    valid_cnt = 0
    for start in range(0, n_tot, chunk_tokens):
        end = min(n_tot, start + chunk_tokens)
        lbl_c = flat_labels[start:end]
        valid = lbl_c != ignore_index
        n_v = int(valid.sum().item())
        if n_v == 0:
            continue
        log_c = flat_logits[start:end].float()
        ce = F.cross_entropy(log_c, lbl_c, ignore_index=ignore_index, reduction="sum")
        nll_sum += float(ce.item())
        valid_cnt += n_v
    return nll_sum, valid_cnt


class BaseProxyScorer:
    """Abstract interface for proxy `nats/byte` scorers."""

    address: str = ""
    supports_online_scoring: bool = False

    @contextmanager
    def activate_on_device(self, device: Optional[torch.device] = None) -> Iterator["BaseProxyScorer"]:
        yield self

    def get_cached_floor(self, arm_name: str, cluster_id: Optional[int] = None) -> Optional[float]:
        return None

    def score_texts(self, texts: Sequence[str]) -> ProxyScoreResult:
        raise NotImplementedError(f"{type(self).__name__} does not support online text scoring")

    def score_student_token_batches(
        self,
        batches: Sequence[torch.Tensor],
        student_tokenizer: Any,
    ) -> ProxyScoreResult:
        texts: List[str] = []
        for b in batches:
            texts.extend(decode_probe_batch_texts(b, student_tokenizer))
        return self.score_texts(texts)


class CachedFloorsProxyScorer(BaseProxyScorer):
    """`0.0%`-overhead proxy backend reading precomputed cluster `nats/byte` floors from JSON or NPZ."""

    supports_online_scoring = False

    def __init__(self, address: str) -> None:
        self.address = str(address)
        clean = self.address[len("file://") :] if self.address.startswith("file://") else self.address
        path = Path(clean)
        if path.is_dir():
            for cand in ("cluster64_proxy_meta.json", "proxy_floors.json", "proxy_floors.npz"):
                if (path / cand).exists():
                    path = path / cand
                    break
        if not path.exists():
            raise FileNotFoundError(f"Cached proxy floor file not found: {path} (from address={address!r})")

        self.by_name: Dict[str, float] = {}
        self.by_cluster_id: Dict[int, float] = {}
        self.quality_by_name: Dict[str, float] = {}

        if path.suffix.lower() == ".npz":
            arrs = np.load(path, allow_pickle=False)
            floors = arrs["ref_nats_per_byte"].tolist()
            for idx, val in enumerate(floors):
                self.by_cluster_id[idx] = float(val)
            if "arm_names" in arrs:
                for name, val in zip(arrs["arm_names"].tolist(), floors):
                    self.by_name[str(name)] = float(val)
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and "clusters" in raw and isinstance(raw["clusters"], list):
                for idx, row in enumerate(raw["clusters"]):
                    val = row.get("ref_nats_per_byte")
                    if val is None:
                        continue
                    cid = int(row.get("arm_id", row.get("cluster_id", idx)))
                    self.by_cluster_id[cid] = float(val)
                    for key_field in ("arm_name", "arm_key"):
                        if key_field in row and row[key_field]:
                            self.by_name[str(row[key_field])] = float(val)
                            if "quality_mult" in row and row["quality_mult"] is not None:
                                self.quality_by_name[str(row[key_field])] = float(row["quality_mult"])
            elif isinstance(raw, Mapping):
                floors_dict = raw.get("floors", raw)
                for idx, (k, v) in enumerate(floors_dict.items()):
                    if isinstance(v, (int, float)):
                        self.by_name[str(k)] = float(v)
                        if str(k).isdigit():
                            self.by_cluster_id[int(k)] = float(v)
                    elif isinstance(v, Mapping) and "ref_nats_per_byte" in v:
                        self.by_name[str(k)] = float(v["ref_nats_per_byte"])
                        self.by_cluster_id[idx] = float(v["ref_nats_per_byte"])

    def get_cached_floor(self, arm_name: str, cluster_id: Optional[int] = None) -> Optional[float]:
        if arm_name in self.by_name:
            return self.by_name[arm_name]
        if cluster_id is not None and int(cluster_id) in self.by_cluster_id:
            return self.by_cluster_id[int(cluster_id)]
        # Prefix match fallback (`shard:c00` matching `shard:c00_topic`)
        prefix = arm_name.split("_")[0] if ":c" in arm_name else arm_name
        for k, v in self.by_name.items():
            if k == prefix or k.startswith(prefix + "_"):
                return v
        return None


def _load_dolomite_custom_checkpoint(
    ckpt_dir: Path,
    raw_cfg: Dict[str, Any],
    dtype: torch.dtype,
    source_tokenizer_name: Optional[str] = None,
) -> Tuple[nn.Module, Any]:
    """Load an unsharded `dolomite-engine` (`lm_engine`) checkpoint (`gpt_base`, `learned_tokenizer`, etc.),
    including backwards-compatible sanitization for 32B-pretrained `learned_tokenizer_32B` `config.json` files.
    """
    from safetensors import safe_open
    import lm_engine.training  # registers custom models
    from lm_engine.tokenizers import load_eval_tokenizer
    from lm_engine.training.hf_adapter import _CUSTOM_MODEL_REGISTRY, LLMAdapter_HF
    from lm_engine.training.parallel import ProcessGroupManager
    from lm_engine.training.utils import SafeTensorsWeightsManager

    model_type = str(raw_cfg.get("model_type", ""))
    if model_type == "unforgetful":
        model_type = "learned_tokenizer"

    cfg_cls = None
    mdl_cls = None
    for c_cls, _m_cls, causal_cls in _CUSTOM_MODEL_REGISTRY:
        if c_cls.model_fields["model_type"].default == model_type:
            cfg_cls = c_cls
            mdl_cls = causal_cls
            break
    if cfg_cls is None or mdl_cls is None:
        raise ValueError(f"Unsupported lm_engine custom model_type={model_type!r} in {ckpt_dir}")

    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    st_keys: set[str] = set()
    for sf in st_files:
        with safe_open(str(sf), framework="pt") as f:
            st_keys.update(f.keys())

    valid_top = set(cfg_cls.model_fields.keys())
    clean_cfg: Dict[str, Any] = {k: v for k, v in raw_cfg.items() if k in valid_top}
    clean_cfg["model_type"] = model_type
    clean_cfg.setdefault("embedding_init_method", clean_cfg.get("init_method", "normal"))
    clean_cfg.setdefault("use_depth_scaled_init", True)
    if "tie_word_embeddings" not in clean_cfg:
        clean_cfg["tie_word_embeddings"] = ("lm_head.weight" not in st_keys) if st_keys else True

    if isinstance(clean_cfg.get("sequence_mixer_blocks"), list):
        sm_blocks = []
        for blk in clean_cfg["sequence_mixer_blocks"]:
            if isinstance(blk, dict):
                b = {k: v for k, v in blk.items() if k not in ("position_embedding_type", "qkv_bias")}
                if "add_bias" not in b and "qkv_bias" in blk:
                    b["add_bias"] = bool(blk["qkv_bias"])
                sm_blocks.append(b)
            else:
                sm_blocks.append(blk)
        clean_cfg["sequence_mixer_blocks"] = sm_blocks

    config_obj = cfg_cls(**clean_cfg)

    tp_ctx = (
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1)
        if not ProcessGroupManager.is_initialized()
        else contextmanager(lambda: (yield))()
    )
    pp_ctx = (
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1)
        if not ProcessGroupManager.is_initialized()
        else contextmanager(lambda: (yield))()
    )

    is_legacy_chunked_glu = (
        "num_iterations" in raw_cfg
        or "transformers_version" in raw_cfg
        or (
            isinstance(raw_cfg.get("sequence_mixer_blocks"), list)
            and len(raw_cfg["sequence_mixer_blocks"]) > 0
            and isinstance(raw_cfg["sequence_mixer_blocks"][0], dict)
            and "qkv_bias" in raw_cfg["sequence_mixer_blocks"][0]
        )
    )

    with tp_ctx, pp_ctx:
        raw_model = mdl_cls(config_obj).to(dtype=dtype)
        if st_files:
            sd = SafeTensorsWeightsManager(str(ckpt_dir)).state_dict()
        else:
            pt_bin = ckpt_dir / "pytorch_model.bin"
            sd = torch.load(pt_bin, map_location="cpu", weights_only=True)
        if is_legacy_chunked_glu:
            # Legacy `dolomite-engine` HF checkpoints store SwiGLU `c_fc` as half-chunked `[u_0..u_{I-1}, g_0..g_{I-1}]`,
            # whereas `vela-fsdp-pretrain` `GLUActivation` reads interleaved `[g_0, u_0, g_1, u_1, ...]`.
            for k, v in list(sd.items()):
                if ".mlp_block.c_fc.weight" in k and v.ndim == 2 and v.size(0) % 2 == 0:
                    u_w, g_w = v.chunk(2, dim=0)
                    sd[k] = torch.stack([g_w, u_w], dim=1).reshape_as(v)
                elif ".mlp_block.c_fc.bias" in k and v.ndim == 1 and v.size(0) % 2 == 0:
                    u_b, g_b = v.chunk(2, dim=0)
                    sd[k] = torch.stack([g_b, u_b], dim=1).reshape_as(v)
        raw_model.load_state_dict(sd, strict=True)
        adapter = LLMAdapter_HF(raw_model)

    adapter.eval()
    for p in adapter.parameters():
        p.requires_grad_(False)

    tokenizer = load_eval_tokenizer(ckpt_dir, source_tokenizer=source_tokenizer_name)
    return adapter, tokenizer


class LocalModelProxyScorer(BaseProxyScorer):
    """Frozen PyTorch / HuggingFace / `dolomite-engine` proxy model scorer with `nats/byte`
    cross-tokenizer invariance and optional CPU<->GPU offloading (`0 GB` persistent GPU VRAM).
    """

    supports_online_scoring = True

    def __init__(
        self,
        address: str,
        model: nn.Module,
        tokenizer: Any,
        device: Optional[str | torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        offload_to_cpu: bool = True,
        max_seq_len: int = 2048,
        batch_size: int = 8,
    ) -> None:
        self.address = str(address)
        self.model = model
        self.tokenizer = tokenizer
        self.offload_to_cpu = bool(offload_to_cpu)
        self.max_seq_len = int(max_seq_len)
        self.batch_size = int(batch_size)

        if device is None or str(device) == "auto":
            self.target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.target_device = torch.device(device)

        if dtype is not None:
            self.dtype = dtype
        else:
            self.dtype = torch.bfloat16 if self.target_device.type == "cuda" else torch.float32

        self.byte_table = TokenByteLengthTable.from_tokenizer(tokenizer)
        self.pad_token_id = int(
            getattr(tokenizer, "pad_token_id", None)
            if getattr(tokenizer, "pad_token_id", None) is not None
            else (getattr(tokenizer, "eos_token_id", 0) or 0)
        )

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        init_dev = torch.device("cpu") if (self.offload_to_cpu and self.target_device.type == "cuda") else self.target_device
        self.model.to(device=init_dev, dtype=self.dtype)
        self._active_device = init_dev

    @classmethod
    def from_pretrained(
        cls,
        address: str,
        device: Optional[str | torch.device] = None,
        offload_to_cpu: bool = True,
        max_seq_len: int = 2048,
        batch_size: int = 8,
        source_tokenizer_name: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> "LocalModelProxyScorer":
        if "HF_HOME" not in os.environ and Path(DEFAULT_HF_CACHE).exists():
            os.environ["HF_HOME"] = DEFAULT_HF_CACHE

        clean_addr = address[len("hf://") :] if address.startswith("hf://") else address
        target_dev = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if (device is None or str(device) == "auto")
            else torch.device(device)
        )
        load_dtype = torch.bfloat16 if target_dev.type == "cuda" else torch.float32

        ckpt_path = Path(clean_addr)
        if ckpt_path.is_dir() and (ckpt_path / "config.json").exists():
            raw_cfg = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
            m_type = str(raw_cfg.get("model_type", ""))
            if m_type in ("gpt_base", "learned_tokenizer", "gpt_crosslayer", "ladder_residual", "palm", "unforgetful"):
                model, tok = _load_dolomite_custom_checkpoint(
                    ckpt_dir=ckpt_path,
                    raw_cfg=raw_cfg,
                    dtype=load_dtype,
                    source_tokenizer_name=source_tokenizer_name,
                )
                cfg_max_pos = int(raw_cfg.get("max_position_embeddings", max_seq_len))
                return cls(
                    address=address,
                    model=model,
                    tokenizer=tok,
                    device=target_dev,
                    dtype=load_dtype,
                    offload_to_cpu=offload_to_cpu,
                    max_seq_len=min(max_seq_len, cfg_max_pos),
                    batch_size=batch_size,
                )

        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(clean_addr, local_files_only=True, trust_remote_code=trust_remote_code)
            model = AutoModelForCausalLM.from_pretrained(
                clean_addr,
                torch_dtype=load_dtype,
                local_files_only=True,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(clean_addr, trust_remote_code=trust_remote_code)
            model = AutoModelForCausalLM.from_pretrained(
                clean_addr,
                torch_dtype=load_dtype,
                trust_remote_code=trust_remote_code,
            )

        cfg_max_pos = int(getattr(model.config, "max_position_embeddings", max_seq_len) or max_seq_len)
        return cls(
            address=address,
            model=model,
            tokenizer=tok,
            device=target_dev,
            dtype=load_dtype,
            offload_to_cpu=offload_to_cpu,
            max_seq_len=min(max_seq_len, cfg_max_pos),
            batch_size=batch_size,
        )

    @classmethod
    def from_module(
        cls,
        model: nn.Module,
        tokenizer: Any,
        address: str = "in_memory_proxy",
        device: Optional[str | torch.device] = None,
        offload_to_cpu: bool = False,
        max_seq_len: int = 2048,
        batch_size: int = 8,
    ) -> "LocalModelProxyScorer":
        return cls(
            address=address,
            model=model,
            tokenizer=tokenizer,
            device=device,
            offload_to_cpu=offload_to_cpu,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
        )

    @contextmanager
    def activate_on_device(self, device: Optional[str | torch.device] = None) -> Iterator["LocalModelProxyScorer"]:
        run_dev = torch.device(device) if device is not None else self.target_device
        moved = False
        if self._active_device != run_dev:
            self.model.to(device=run_dev)
            self._active_device = run_dev
            moved = True
        try:
            yield self
        finally:
            if moved and self.offload_to_cpu and run_dev.type == "cuda":
                self.model.to(device=torch.device("cpu"))
                self._active_device = torch.device("cpu")
                torch.cuda.empty_cache()

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        use_amp = input_ids.is_cuda and self.dtype in (torch.bfloat16, torch.float16)
        ctx = torch.amp.autocast(device_type="cuda", dtype=self.dtype) if use_amp else contextmanager(lambda: (yield))()
        with ctx:
            try:
                from lm_engine.training.utils import disable_generation_cache

                with disable_generation_cache():
                    out = self.model(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = self.model(input_ids)
        if hasattr(out, "logits"):
            return out.logits
        if isinstance(out, tuple):
            return out[0]
        return out

    def _encode_single_text(self, text: str) -> List[int]:
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = self.tokenizer.encode(text)
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if bos is None:
            bos = getattr(self.tokenizer, "eos_token_id", None)
        if bos is not None and int(bos) >= 0 and (not ids or ids[0] != int(bos)):
            return [int(bos)] + list(ids[: self.max_seq_len - 1])
        return list(ids[: self.max_seq_len])

    @torch.no_grad()
    def score_texts(self, texts: Sequence[str]) -> ProxyScoreResult:
        """Score arbitrary UTF-8 strings and return exact `nats/byte` regardless of proxy tokenizer."""
        valid_seqs: List[List[int]] = []
        byte_counts: List[int] = []

        for txt in texts:
            if not txt:
                continue
            seq = self._encode_single_text(txt)
            if len(seq) < 2:
                continue
            # Exact UTF-8 bytes of the predicted target tokens `seq[1:]`
            try:
                covered = self.tokenizer.decode(seq[1:], skip_special_tokens=True)
            except TypeError:
                covered = self.tokenizer.decode(seq[1:])
            n_b = len(covered.encode("utf-8"))
            if n_b <= 0:
                n_b = max(1, len(txt.encode("utf-8")))
            valid_seqs.append(seq)
            byte_counts.append(n_b)

        if not valid_seqs:
            return ProxyScoreResult(nats_per_byte=0.50, total_nll_nats=0.50, total_utf8_bytes=1, total_tokens=1)

        total_nll = 0.0
        total_toks = 0
        total_bytes = sum(byte_counts)

        with self.activate_on_device(self.target_device):
            dev = self._active_device
            for start in range(0, len(valid_seqs), self.batch_size):
                chunk = valid_seqs[start : start + self.batch_size]
                max_l = max(len(s) for s in chunk)
                inp = torch.full((len(chunk), max_l - 1), self.pad_token_id, dtype=torch.long, device=dev)
                tgt = torch.full((len(chunk), max_l - 1), -100, dtype=torch.long, device=dev)
                for r_i, seq in enumerate(chunk):
                    L = len(seq) - 1
                    inp[r_i, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=dev)
                    tgt[r_i, :L] = torch.tensor(seq[1:], dtype=torch.long, device=dev)
                logits = self._forward_logits(inp)
                nll_c, tok_c = _chunked_causal_nll_sum(logits, tgt, ignore_index=-100)
                total_nll += nll_c
                total_toks += tok_c

        npb = nll_sum_and_bytes_to_nats_per_byte(total_nll, total_bytes)
        return ProxyScoreResult(
            nats_per_byte=npb,
            total_nll_nats=total_nll,
            total_utf8_bytes=total_bytes,
            total_tokens=max(1, total_toks),
        )

    def _shares_tokenizer_with(self, student_tokenizer: Any) -> bool:
        if student_tokenizer is self.tokenizer:
            return True
        s_v = getattr(student_tokenizer, "vocab_size", None)
        p_v = getattr(self.tokenizer, "vocab_size", None)
        if s_v is None or p_v is None or int(s_v) != int(p_v):
            return False
        s_cls = type(student_tokenizer).__name__
        p_cls = type(self.tokenizer).__name__
        if s_cls != p_cls:
            return False
        s_name = getattr(student_tokenizer, "name_or_path", None)
        p_name = getattr(self.tokenizer, "name_or_path", None)
        if s_name and p_name and str(s_name) == str(p_name):
            return True
        if s_cls == "ExactLUTCompact4kTokenizer":
            return True
        return False

    @torch.no_grad()
    def score_student_token_batches(
        self,
        batches: Sequence[torch.Tensor],
        student_tokenizer: Any,
    ) -> ProxyScoreResult:
        """Score student probe microbatches `(B, T + 1)` directly if tokenizers match, or via
        exact UTF-8 decode -> proxy re-tokenization when proxy and student use different tokenizers!
        """
        if not batches:
            return ProxyScoreResult(nats_per_byte=0.50, total_nll_nats=0.50, total_utf8_bytes=1, total_tokens=1)

        if self._shares_tokenizer_with(student_tokenizer):
            total_nll = 0.0
            total_bytes = 0
            total_toks = 0
            with self.activate_on_device(self.target_device):
                dev = self._active_device
                for raw_batch in batches:
                    tb = raw_batch
                    if tb.size(1) > self.max_seq_len + 1:
                        tb = tb[:, : self.max_seq_len + 1]
                    inp = tb[:, :-1].to(device=dev, dtype=torch.long)
                    tgt = tb[:, 1:].to(device=dev, dtype=torch.long)
                    logits = self._forward_logits(inp)
                    nll_c, tok_c = _chunked_causal_nll_sum(logits, tgt, ignore_index=-100)
                    total_nll += nll_c
                    total_toks += tok_c
                    total_bytes += self.byte_table.count_target_bytes(tgt)
            npb = nll_sum_and_bytes_to_nats_per_byte(total_nll, total_bytes)
            return ProxyScoreResult(
                nats_per_byte=npb,
                total_nll_nats=total_nll,
                total_utf8_bytes=max(1, total_bytes),
                total_tokens=max(1, total_toks),
            )

        # Cross-tokenizer path: decode student tokens -> UTF-8 -> score with proxy's own tokenizer
        return super().score_student_token_batches(batches, student_tokenizer)


class HttpEndpointProxyScorer(BaseProxyScorer):
    """HTTP / HTTPS proxy model client supporting both:
      1. OpenAI / vLLM `/v1/completions` (`echo=true, max_tokens=0, logprobs=1`), and
      2. Custom `/score` JSON endpoints (`{"texts": [...]}` -> `{"nats_per_byte": [...]}` or
         `{"total_nll_nats": [...], "utf8_bytes": [...]}`).
    """

    supports_online_scoring = True

    def __init__(
        self,
        endpoint_url: str,
        model_name: str = "default",
        api_key: Optional[str] = None,
        timeout_sec: float = 60.0,
        batch_size: int = 16,
        max_chars_per_doc: int = 8192,
    ) -> None:
        self.address = str(endpoint_url)
        self.endpoint_url = str(endpoint_url).rstrip("/")
        self.model_name = str(model_name)
        self.api_key = api_key or os.environ.get("PROXY_API_KEY")
        self.timeout_sec = float(timeout_sec)
        self.batch_size = int(batch_size)
        self.max_chars_per_doc = int(max_chars_per_doc)

    @property
    def is_openai_completions(self) -> bool:
        return self.endpoint_url.endswith("/completions")

    def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Optional[Exception] = None
        for _attempt in range(3):
            req = urllib.request.Request(self.endpoint_url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
        raise RuntimeError(f"HTTP proxy scoring failed for {self.endpoint_url}: {last_err}")

    def score_texts(self, texts: Sequence[str]) -> ProxyScoreResult:
        cleaned = [t[: self.max_chars_per_doc] for t in texts if t and t.strip()]
        if not cleaned:
            return ProxyScoreResult(nats_per_byte=0.50, total_nll_nats=0.50, total_utf8_bytes=1, total_tokens=1)

        total_nll = 0.0
        total_bytes = 0
        total_toks = 0

        for start in range(0, len(cleaned), self.batch_size):
            chunk = cleaned[start : start + self.batch_size]
            if self.is_openai_completions:
                resp = self._post_json(
                    {
                        "model": self.model_name,
                        "prompt": chunk,
                        "max_tokens": 0,
                        "echo": True,
                        "logprobs": 1,
                        "temperature": 0.0,
                    }
                )
                choices = sorted(resp.get("choices", []), key=lambda c: int(c.get("index", 0)))
                for txt, choice in zip(chunk, choices):
                    lp_obj = choice.get("logprobs") or {}
                    tok_lps = lp_obj.get("token_logprobs") or []
                    toks = lp_obj.get("tokens") or []

                    # Sum negative log-probabilities (in nats) over scored tokens
                    scored_lps: List[float] = []
                    scored_tok_strs: List[str] = []
                    for idx_t, lp in enumerate(tok_lps):
                        if lp is None:
                            continue
                        scored_lps.append(-float(lp))
                        if idx_t < len(toks) and isinstance(toks[idx_t], str):
                            scored_tok_strs.append(toks[idx_t])

                    nll_doc = sum(scored_lps)
                    if scored_tok_strs and len(scored_tok_strs) == len(scored_lps):
                        b_doc = max(1, len("".join(scored_tok_strs).encode("utf-8")))
                    else:
                        b_doc = max(1, len(txt.encode("utf-8")))

                    total_nll += nll_doc
                    total_bytes += b_doc
                    total_toks += max(1, len(scored_lps))
            else:
                resp = self._post_json({"model": self.model_name, "texts": chunk})
                if "total_nll_nats" in resp and "utf8_bytes" in resp:
                    nlls = resp["total_nll_nats"]
                    bts = resp["utf8_bytes"]
                    tks = resp.get("token_counts", [max(1, int(b) // 4) for b in bts])
                    for n_i, b_i, t_i in zip(nlls, bts, tks):
                        total_nll += float(n_i)
                        total_bytes += max(1, int(b_i))
                        total_toks += max(1, int(t_i))
                elif "nats_per_byte" in resp:
                    npbs = resp["nats_per_byte"]
                    for txt, npb_val in zip(chunk, npbs):
                        b_doc = max(1, len(txt.encode("utf-8")))
                        total_nll += float(npb_val) * b_doc
                        total_bytes += b_doc
                        total_toks += max(1, b_doc // 4)
                else:
                    raise ValueError(
                        f"Unexpected response schema from HTTP proxy {self.endpoint_url}: keys={list(resp.keys())}"
                    )

        npb = nll_sum_and_bytes_to_nats_per_byte(total_nll, total_bytes)
        return ProxyScoreResult(
            nats_per_byte=npb,
            total_nll_nats=total_nll,
            total_utf8_bytes=max(1, total_bytes),
            total_tokens=max(1, total_toks),
        )


def build_proxy_scorer(
    proxy_model_address: str,
    proxy_eval_mode: str = "cached_cluster_floors",
    device: Optional[str | torch.device] = None,
    offload_proxy_to_cpu: bool = True,
    max_seq_len: int = 2048,
    batch_size: int = 8,
    source_tokenizer_name: Optional[str] = None,
    http_model_name: str = "default",
    http_timeout_sec: float = 60.0,
    trust_remote_code: bool = False,
) -> BaseProxyScorer:
    """Factory resolving any `proxy_model_address` into the appropriate `BaseProxyScorer`:
      - `http://...` or `https://...` -> `HttpEndpointProxyScorer`
      - `file://...` or `*.json` / `*.npz` -> `CachedFloorsProxyScorer`
      - Directory containing `cluster64_proxy_meta.json` / `proxy_floors.json` (in cached mode)
        -> `CachedFloorsProxyScorer`
      - Local checkpoint dir (`dolomite-engine` or HuggingFace) or HF Hub repo ID
        -> `LocalModelProxyScorer`
    """
    addr = str(proxy_model_address).strip()
    if not addr:
        raise ValueError("proxy_model_address must be a non-empty path, file:// URI, HF repo ID, or HTTP(S) URL")

    if addr.startswith(("http://", "https://")):
        return HttpEndpointProxyScorer(
            endpoint_url=addr,
            model_name=http_model_name,
            timeout_sec=http_timeout_sec,
            batch_size=batch_size,
        )

    if addr.startswith("file://") or addr.lower().endswith((".json", ".npz")):
        return CachedFloorsProxyScorer(addr)

    p = Path(addr)
    if p.is_dir() and proxy_eval_mode == "cached_cluster_floors":
        for floor_file in ("cluster64_proxy_meta.json", "proxy_floors.json", "proxy_floors.npz"):
            if (p / floor_file).exists():
                return CachedFloorsProxyScorer(str(p / floor_file))

    return LocalModelProxyScorer.from_pretrained(
        address=addr,
        device=device,
        offload_to_cpu=offload_proxy_to_cpu,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        source_tokenizer_name=source_tokenizer_name,
        trust_remote_code=trust_remote_code,
    )
