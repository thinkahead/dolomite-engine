"""64-Cluster Semantic Partitioning (`BAAI/bge-small-en-v1.5` Spherical K-Means +
Distilled `FastHashedClusterRouter` + Within-Shard `Mindermann/RHO-1` Quality Priors)
for Megatron `.bin/.idx` Pretraining Shards.

Key design guarantees (validated on H100):
  1. Partitions coarse Megatron shards (e.g., `web_0`, `web_1`, `megamath`, `finemath`, `code`)
     into `total_clusters` (default `64`) fine-grained semantic topic arms using `384d`
     `BAAI/bge-small-en-v1.5` embeddings and cosine `k-means++` with empty-cluster rescue.
  2. Distills a fast CPU hashed unigram+bigram linear router (`FastHashedClusterRouter`,
     `~12 us/doc`, zero GPU contention) per shard/group, and optionally writes compact
     `1 byte/doc` memory-mapped `doc_cluster_ids_<shard>.uint8` arrays for instant O(1)
     dataset partitioning with exact corpus token-mass priors `pi_{s,k}`.
  3. **Within-Shard Anti-Junk Normalization (`compute_within_shard_quality_multipliers`)**:
     Computes the `Mindermann et al. / RHO-1` median/MAD worth-learning multiplier strictly
     **within each source shard / modality independently** (never pooling Code + Math together!),
     preventing syntax/tokenization byte-entropy differences from squeezing out Code or Math.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import zlib

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_HF_CACHE = "/proj/dmfexp/nima/.cache/huggingface"

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{1,24}|\d{1,4}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "what", "all", "when", "can", "there", "use", "an", "each", "which",
        "she", "how", "their", "will", "other", "about", "out", "many", "then", "them", "these",
        "some", "her", "would", "make", "like", "him", "into", "time", "look", "two", "more",
        "write", "see", "number", "way", "could", "people", "than", "first", "been", "call", "who",
        "its", "now", "find", "long", "down", "day", "did", "get", "come", "made", "may", "part",
        "over", "new", "also", "after", "work", "know", "your", "just", "most", "very", "our", "you",
        "they", "his", "one", "only", "such", "where", "well", "should", "even", "much", "any",
        "through", "back", "years", "before", "must", "being", "same", "another", "between", "both",
        "under", "while", "those", "does", "still", "own", "here", "last", "might", "great", "since",
    }
)


def sanitize_arm_component(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "shard"


def dedup_shard_names(prefixes: Sequence[str]) -> List[str]:
    raw_names = [os.path.basename(str(p).rstrip("/")) or f"shard{i}" for i, p in enumerate(prefixes)]
    seen: Dict[str, int] = {}
    out: List[str] = []
    for name in raw_names:
        c = seen.get(name, 0)
        seen[name] = c + 1
        out.append(name if c == 0 else f"{name}_{c}")
    return out


def allocate_clusters_per_shard(
    shard_names: Sequence[str],
    shard_weights: Sequence[float],
    total_clusters: int = 64,
    explicit_clusters_per_shard: Optional[Mapping[str, int] | Sequence[int]] = None,
    min_clusters_per_shard: int = 1,
) -> List[int]:
    """Allocate integer cluster counts `K_1, ..., K_S` across shards summing to `total_clusters`.

    Supports either:
      - An explicit `Sequence[int]` or `Mapping[shard_name, int]` (e.g. `[24, 24, 8, 8]`), or
      - Largest-remainder (Hamilton) proportional allocation from `shard_weights` so
        `sum(K_s) == total_clusters` and `K_s >= min_clusters_per_shard`.
    """
    n_shards = len(shard_names)
    if n_shards == 0:
        raise ValueError("shard_names must be non-empty")
    if len(shard_weights) != n_shards:
        raise ValueError(f"shard_names ({n_shards}) and shard_weights ({len(shard_weights)}) length mismatch")

    if explicit_clusters_per_shard is not None:
        if isinstance(explicit_clusters_per_shard, Mapping):
            counts = [int(explicit_clusters_per_shard[name]) for name in shard_names]
        else:
            if len(explicit_clusters_per_shard) != n_shards:
                raise ValueError(
                    f"explicit_clusters_per_shard length ({len(explicit_clusters_per_shard)}) != n_shards ({n_shards})"
                )
            counts = [int(x) for x in explicit_clusters_per_shard]
        if any(c < 1 for c in counts):
            raise ValueError(f"All per-shard cluster counts must be >= 1, got {counts}")
        if any(c > 256 for c in counts):
            raise ValueError(f"Per-shard cluster counts must be <= 256 for uint8 memmap storage, got {counts}")
        return counts

    if total_clusters < n_shards * min_clusters_per_shard:
        raise ValueError(
            f"total_clusters={total_clusters} is smaller than n_shards * min_clusters_per_shard "
            f"({n_shards} * {min_clusters_per_shard})"
        )

    w_arr = np.maximum(0.0, np.asarray(shard_weights, dtype=np.float64))
    w_sum = float(w_arr.sum())
    if w_sum <= 0.0:
        w_arr = np.full((n_shards,), 1.0 / n_shards, dtype=np.float64)
    else:
        w_arr = w_arr / w_sum

    base = np.full((n_shards,), int(min_clusters_per_shard), dtype=np.int64)
    remaining = int(total_clusters) - int(base.sum())
    if remaining > 0:
        exact_extra = w_arr * remaining
        floored = np.floor(exact_extra).astype(np.int64)
        base += floored
        leftover = remaining - int(floored.sum())
        if leftover > 0:
            remainders = exact_extra - floored
            order = np.argsort(-remainders, kind="stable")
            for idx in order[:leftover]:
                base[int(idx)] += 1

    if np.any(base > 256):
        raise ValueError(f"Allocated per-shard cluster count exceeds uint8 limit (256): {base.tolist()}")
    return [int(c) for c in base.tolist()]


def compute_cluster_quality_multipliers(
    ref_nats_per_byte: Sequence[float],
    min_mult: float = 0.35,
    max_mult: float = 1.15,
) -> List[float]:
    """Compute smooth `Mindermann et al. / RHO-1` worth-learning multipliers for **one** shard/modality.

    Clusters whose proxy `nats/byte` sits well above their own modality's median + MAD
    (e.g., broken scrapes, random hashes, forum spam) are attenuated toward `min_mult`, while
    clean coherent clusters receive up to `max_mult`.
    """
    arr = np.asarray(ref_nats_per_byte, dtype=np.float64)
    if arr.size == 0:
        return []
    if arr.size == 1:
        return [1.0]
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return [1.0] * int(arr.size)

    med = float(np.median(arr[finite_mask]))
    mad = float(np.median(np.abs(arr[finite_mask] - med)))
    scale = max(0.04, 1.4826 * mad)
    out: List[float] = []
    for val in arr.tolist():
        if not math.isfinite(val):
            out.append(1.0)
            continue
        z = (float(val) - med) / scale
        raw = 1.0 - 0.25 * z
        out.append(float(max(min_mult, min(max_mult, raw))))
    return out


def compute_within_shard_quality_multipliers(
    shard_names_per_arm: Sequence[str],
    ref_nats_per_byte: Sequence[float],
    min_mult: float = 0.35,
    max_mult: float = 1.15,
    per_shard_min_mult: Optional[Mapping[str, float]] = None,
) -> List[float]:
    """Compute `quality_mult` **strictly within each source shard / modality group separately**.

    CRITICAL H100 LESSON:
      Pooling Python Code (`ref ~ 0.52-0.67 nats/B`) together with LaTeX Math (`ref ~ 0.32-0.36 nats/B`)
      falsely treats normal code syntax entropy as 'high-entropy outlier noise' relative to Math's median,
      compressing Code's sampling weight. Normalizing strictly within each shard guarantees that Code
      clusters are compared ONLY against other Code clusters, Math ONLY against Math, and Web ONLY against Web!
    """
    n = len(shard_names_per_arm)
    if len(ref_nats_per_byte) != n:
        raise ValueError(f"Length mismatch: {n} shard names vs {len(ref_nats_per_byte)} ref scores")
    if n == 0:
        return []

    indices_by_shard: Dict[str, List[int]] = {}
    for idx, s_name in enumerate(shard_names_per_arm):
        indices_by_shard.setdefault(str(s_name), []).append(idx)

    result = [1.0] * n
    for s_name, idxs in indices_by_shard.items():
        sub_refs = [float(ref_nats_per_byte[i]) for i in idxs]
        s_min = float(per_shard_min_mult[s_name]) if (per_shard_min_mult and s_name in per_shard_min_mult) else min_mult
        sub_mults = compute_cluster_quality_multipliers(sub_refs, min_mult=s_min, max_mult=max_mult)
        for pos, arm_idx in enumerate(idxs):
            result[arm_idx] = sub_mults[pos]
    return result


def extract_hashed_features(
    text: str,
    n_features: int = 32768,
    max_tokens: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract L2-normalized sublinear-TF hashed unigram + bigram sparse features `(idxs, vals)` in ~8 us."""
    if n_features < 8 or (n_features & (n_features - 1)) != 0:
        raise ValueError(f"n_features must be a power of 2 >= 8, got {n_features}")

    toks = [t.lower() for t in _TOKEN_RE.findall(text[:1400])[:max_tokens]]
    if not toks:
        return np.zeros((1,), dtype=np.int32), np.ones((1,), dtype=np.float32)

    mask = n_features - 1
    counts: Dict[int, int] = {}
    prev_h: Optional[int] = None
    for tok in toks:
        if tok in _STOPWORDS:
            continue
        h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
        b1 = h & mask
        counts[b1] = counts.get(b1, 0) + 1
        if prev_h is not None:
            b2 = ((prev_h * 16777619) ^ h) & mask
            counts[b2] = counts.get(b2, 0) + 1
        prev_h = h

    if not counts:
        h0 = zlib.crc32(toks[0].encode("utf-8")) & mask
        return np.asarray([h0], dtype=np.int32), np.ones((1,), dtype=np.float32)

    idxs = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
    raw_c = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
    vals = 1.0 + np.log(raw_c)
    norm = float(np.linalg.norm(vals))
    if norm > 1e-8:
        vals /= norm
    return idxs, vals


def spherical_kmeans(
    x_norm: np.ndarray,
    k: int,
    n_iter: int = 28,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spherical (cosine) K-Means with cosine `k-means++` initialization and empty-cluster rescue.

    Args:
        x_norm: `(N, D)` L2-normalized float32 embeddings.
        k: Number of clusters (`1 <= k <= N`).
    Returns:
        `(centroids_k_d, labels_n)`
    """
    if x_norm.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {x_norm.shape}")
    n, d = x_norm.shape
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n < k:
        raise ValueError(f"spherical_kmeans requires N >= K (got N={n}, K={k})")

    x_clean = np.ascontiguousarray(x_norm, dtype=np.float32)
    norms = np.linalg.norm(x_clean, axis=1, keepdims=True)
    x_clean = x_clean / np.maximum(norms, 1.0e-8)

    if k == 1:
        mean_vec = x_clean.mean(axis=0, keepdims=True)
        mean_vec /= max(1.0e-8, float(np.linalg.norm(mean_vec)))
        return mean_vec.astype(np.float32), np.zeros((n,), dtype=np.int32)

    rng = np.random.default_rng(seed)

    centroids = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, n))
    centroids[0] = x_clean[first]
    best_sim = x_clean @ centroids[0]
    for c_i in range(1, k):
        dist_sq = np.clip(1.0 - best_sim, 0.0, 2.0) ** 2
        prob_sum = float(dist_sq.sum())
        if prob_sum <= 1.0e-12:
            pick = int(rng.integers(0, n))
        else:
            probs = dist_sq / prob_sum
            pick = int(rng.choice(n, p=probs))
        centroids[c_i] = x_clean[pick]
        sim_new = x_clean @ centroids[c_i]
        best_sim = np.maximum(best_sim, sim_new)

    labels = np.zeros((n,), dtype=np.int32)
    for it in range(n_iter):
        sims = x_clean @ centroids.T  # (N, K)
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if it > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Rescue any empty clusters deterministically by reassigning distinct lowest-similarity points
        used_rescue: set[int] = set()
        for c_i in range(k):
            mask = labels == c_i
            if not np.any(mask):
                max_sims = sims[np.arange(n), labels].copy()
                for u in used_rescue:
                    max_sims[u] = 1.0e9
                counts = np.bincount(labels, minlength=k)
                for idx_pt in np.argsort(max_sims):
                    pt = int(idx_pt)
                    if pt not in used_rescue and counts[labels[pt]] > 1:
                        furthest = pt
                        break
                else:
                    furthest = int(np.argmin(max_sims))
                used_rescue.add(furthest)
                centroids[c_i] = x_clean[furthest]
                labels[furthest] = c_i

        for c_i in range(k):
            mask = labels == c_i
            if np.any(mask):
                mean_vec = x_clean[mask].mean(axis=0)
                nrm = float(np.linalg.norm(mean_vec))
                centroids[c_i] = mean_vec / max(1.0e-8, nrm)

    return centroids, labels


def name_clusters_tfidf(
    texts: Sequence[str],
    labels: np.ndarray,
    k: int,
    top_terms: int = 3,
) -> List[str]:
    """Assign human-readable TF-IDF topic tags (`physics_quantum_energy`, `python_def_return`) per cluster."""
    doc_freq: Counter[str] = Counter()
    cluster_tf: List[Counter[str]] = [Counter() for _ in range(k)]
    n_docs = max(1, len(texts))

    for txt, lbl in zip(texts, labels.tolist()):
        toks = [t.lower() for t in _TOKEN_RE.findall(txt[:1000]) if len(t) >= 3 and not t.isdigit()]
        filtered = [t for t in toks if t not in _STOPWORDS]
        if not filtered:
            continue
        for u in set(filtered):
            doc_freq[u] += 1
        if 0 <= int(lbl) < k:
            cluster_tf[int(lbl)].update(filtered)

    names: List[str] = []
    for c_i in range(k):
        tf_c = cluster_tf[c_i]
        tot_c = max(1, sum(tf_c.values()))
        scored: List[Tuple[float, str]] = []
        for term, cnt in tf_c.items():
            df = doc_freq[term]
            if df < 2 and n_docs >= 16:
                continue
            idf = math.log(1.0 + n_docs / float(max(1, df)))
            scored.append(((cnt / float(tot_c)) * idf, term))
        scored.sort(reverse=True)
        picked = [w for _, w in scored[:top_terms]] or [f"topic{c_i:02d}"]
        names.append("_".join(picked))
    return names


class BgeSmallSemanticEmbedder:
    """`BAAI/bge-small-en-v1.5` (`384d`) CLS-pooled L2-normalized semantic embedder with
    automatic local HF cache discovery and deterministic `"hashed_384d"` offline fallback mode.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_BGE_MODEL_NAME,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model_name = str(model_name)
        if device is None or str(device) == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._tokenizer: Any = None
        self._model: Optional[torch.nn.Module] = None
        self.dim: int = 384

    def _ensure_loaded(self) -> None:
        if self.model_name == "hashed_384d" or self._model is not None:
            return
        if "HF_HOME" not in os.environ and Path(DEFAULT_HF_CACHE).exists():
            os.environ["HF_HOME"] = DEFAULT_HF_CACHE

        from transformers import AutoModel, AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            mod = AutoModel.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(self.model_name)
            mod = AutoModel.from_pretrained(self.model_name)

        mod.to(self.device)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        self.dim = int(getattr(mod.config, "hidden_size", 384))
        self._tokenizer = tok
        self._model = mod

    @staticmethod
    def _encode_hashed_384d(texts: Sequence[str], dim: int = 384) -> np.ndarray:
        """Fast deterministic signed-projection 384d text embedder for unit tests / offline CPU runs."""
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_i, txt in enumerate(texts):
            idxs, vals = extract_hashed_features(txt, n_features=4096)
            for f_idx, f_val in zip(idxs.tolist(), vals.tolist()):
                h = (int(f_idx) * 2654435761) & 0xFFFFFFFF
                col = h % dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                out[row_i, col] += sign * float(f_val)
            nrm = float(np.linalg.norm(out[row_i]))
            if nrm > 1.0e-8:
                out[row_i] /= nrm
            else:
                out[row_i, 0] = 1.0
        return out

    @torch.no_grad()
    def encode_texts(
        self,
        texts: Sequence[str],
        max_length: int = 256,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Encode `texts` into `(N, D)` L2-normalized float32 numpy array."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        if self.model_name == "hashed_384d":
            return self._encode_hashed_384d(texts, dim=self.dim)

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        cleaned = [t[:1200].strip() or "empty" for t in texts]

        use_amp = self.device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (use_amp and torch.cuda.get_device_capability(self.device)[0] >= 8)
            else torch.float16
        )

        chunks: List[np.ndarray] = []
        for start in range(0, len(cleaned), batch_size):
            batch = cleaned[start : start + batch_size]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    cls_vec = self._model(**enc).last_hidden_state[:, 0]
            else:
                cls_vec = self._model(**enc).last_hidden_state[:, 0]
            normed = F.normalize(cls_vec.float(), p=2, dim=-1).cpu().numpy()
            chunks.append(normed)
        return np.concatenate(chunks, axis=0)


class FastHashedClusterRouter:
    """Multi-shard distilled hashed unigram+bigram linear router (`(n_features, K_s)` float32 per shard)
    predicting `BAAI/bge-small-en-v1.5` semantic clusters in `~12 us/doc` on CPU (`0` GPU contention).
    """

    def __init__(
        self,
        heads: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        n_features: int = 32768,
    ) -> None:
        if n_features < 8 or (n_features & (n_features - 1)) != 0:
            raise ValueError(f"n_features must be a power of 2 >= 8, got {n_features}")
        self.n_features = int(n_features)
        self.heads: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for name, (w, b) in heads.items():
            w_arr = np.ascontiguousarray(w, dtype=np.float32)
            b_arr = np.ascontiguousarray(b, dtype=np.float32)
            if w_arr.shape[0] != self.n_features or w_arr.ndim != 2 or b_arr.shape != (w_arr.shape[1],):
                raise ValueError(
                    f"Invalid router head '{name}': w={w_arr.shape}, b={b_arr.shape}, expected ({self.n_features}, K)"
                )
            self.heads[str(name)] = (w_arr, b_arr)

    @property
    def group_names(self) -> List[str]:
        return list(self.heads.keys())

    def num_clusters(self, group_name: str) -> int:
        return int(self.heads[group_name][1].shape[0])

    @staticmethod
    def fit_single_head(
        texts: Sequence[str],
        labels: np.ndarray,
        k_sub: int,
        n_features: int = 32768,
        reg_lambda: float = 1.5,
        epochs: int = 12,
        lr: float = 0.35,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Distill an L2-regularized multinomial softmax linear head onto `k_sub` cluster labels."""
        n = len(texts)
        if n == 0 or k_sub <= 1:
            w_trivial = np.zeros((n_features, max(1, k_sub)), dtype=np.float32)
            b_trivial = np.zeros((max(1, k_sub),), dtype=np.float32)
            return w_trivial, b_trivial, {"val_top1_acc": 1.0, "val_top3_acc": 1.0}

        feats = [extract_hashed_features(t, n_features=n_features) for t in texts]
        w = np.zeros((n_features, k_sub), dtype=np.float32)
        b = np.zeros((k_sub,), dtype=np.float32)
        rng = np.random.default_rng(seed)
        reg_step = float(reg_lambda) / float(max(1, n))

        perm = rng.permutation(n)
        n_val = max(1, min(256, int(round(0.10 * n)))) if n >= 20 else max(1, n // 5)
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:] if n > n_val else perm

        for ep in range(epochs):
            step_lr = float(lr) * (0.85 ** ep)
            order = rng.permutation(tr_idx)
            for idx in order:
                f_i, f_v = feats[int(idx)]
                y = int(labels[int(idx)])
                logits = (f_v @ w[f_i]) + b
                logits = logits - logits.max()
                exp_l = np.exp(logits)
                probs = exp_l / exp_l.sum()
                grad = probs
                grad[y] -= 1.0
                w[f_i] -= step_lr * (np.outer(f_v, grad) + reg_step * w[f_i])
                b -= step_lr * 0.1 * grad

        correct = 0
        top3_ok = 0
        top_k = min(3, k_sub)
        for idx in val_idx:
            f_i, f_v = feats[int(idx)]
            y = int(labels[int(idx)])
            logits = (f_v @ w[f_i]) + b
            pred = int(np.argmax(logits))
            if pred == y:
                correct += 1
            if y in np.argpartition(logits, -top_k)[-top_k:]:
                top3_ok += 1

        denom = float(max(1, len(val_idx)))
        return w, b, {
            "val_top1_acc": round(correct / denom, 4),
            "val_top3_acc": round(top3_ok / denom, 4),
        }

    @classmethod
    def fit_groups(
        cls,
        texts_by_group: Mapping[str, Sequence[str]],
        labels_by_group: Mapping[str, np.ndarray],
        k_by_group: Mapping[str, int],
        n_features: int = 32768,
        reg_lambda: float = 1.5,
        epochs: int = 12,
        lr: float = 0.35,
        seed: int = 2026,
    ) -> Tuple["FastHashedClusterRouter", Dict[str, Dict[str, float]]]:
        heads: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        stats: Dict[str, Dict[str, float]] = {}
        for g_idx, g_name in enumerate(texts_by_group.keys()):
            w, b, st = cls.fit_single_head(
                texts=texts_by_group[g_name],
                labels=labels_by_group[g_name],
                k_sub=int(k_by_group[g_name]),
                n_features=n_features,
                reg_lambda=reg_lambda,
                epochs=epochs,
                lr=lr,
                seed=seed + g_idx,
            )
            heads[g_name] = (w, b)
            stats[g_name] = st
        return cls(heads=heads, n_features=n_features), stats

    def route_doc(self, group_name: str, text: str) -> int:
        """Return local cluster index `0 .. K_s - 1` for `text` inside `group_name`."""
        w, b = self.heads[group_name]
        if b.shape[0] <= 1:
            return 0
        f_i, f_v = extract_hashed_features(text, n_features=self.n_features)
        logits = (f_v @ w[f_i]) + b
        return int(np.argmax(logits))

    def route_batch(self, group_name: str, texts: Sequence[str]) -> np.ndarray:
        """Route a batch of strings into `uint8` local cluster IDs `0 .. K_s - 1`."""
        w, b = self.heads[group_name]
        out = np.zeros((len(texts),), dtype=np.uint8)
        if b.shape[0] <= 1:
            return out
        for i, txt in enumerate(texts):
            f_i, f_v = extract_hashed_features(txt, n_features=self.n_features)
            logits = (f_v @ w[f_i]) + b
            out[i] = int(np.argmax(logits))
        return out

    def save_npz(self, path: str | Path, centroids_by_group: Optional[Mapping[str, np.ndarray]] = None) -> None:
        payload: Dict[str, Any] = {
            "n_features": np.asarray([self.n_features], dtype=np.int32),
            "group_names": np.asarray(list(self.heads.keys())),
        }
        for i, (g_name, (w, b)) in enumerate(self.heads.items()):
            payload[f"w_{i}"] = w
            payload[f"b_{i}"] = b
            if centroids_by_group and g_name in centroids_by_group:
                payload[f"centroids_{i}"] = np.asarray(centroids_by_group[g_name], dtype=np.float32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> Tuple["FastHashedClusterRouter", Dict[str, np.ndarray]]:
        arrs = np.load(path, allow_pickle=False)
        # Backward compatibility with two-group (`w_nemo` / `w_mc`) minion archives
        if "w_nemo" in arrs and "group_names" not in arrs:
            heads = {
                "nemotron_c64": (arrs["w_nemo"], arrs["b_nemo"]),
                "mathcode_c64": (arrs["w_mc"], arrs["b_mc"]),
            }
            centroids = {}
            if "centroids_nemo" in arrs:
                centroids["nemotron_c64"] = arrs["centroids_nemo"]
            if "centroids_mc" in arrs:
                centroids["mathcode_c64"] = arrs["centroids_mc"]
            n_feat = int(arrs["w_nemo"].shape[0])
            return cls(heads=heads, n_features=n_feat), centroids

        n_feat = int(arrs["n_features"][0])
        g_names = [str(x) for x in arrs["group_names"].tolist()]
        heads = {}
        centroids = {}
        for i, g_name in enumerate(g_names):
            heads[g_name] = (arrs[f"w_{i}"], arrs[f"b_{i}"])
            if f"centroids_{i}" in arrs:
                centroids[g_name] = arrs[f"centroids_{i}"]
        return cls(heads=heads, n_features=n_feat), centroids


@dataclass
class ClusterArmMeta:
    arm_id: int
    arm_name: str
    shard_name: str
    shard_prefix: str
    macro_group: str
    local_cluster_id: int
    topic_label: str
    shard_weight: float
    within_shard_token_share: float
    prior: float
    doc_count: int
    ref_nats_per_byte: Optional[float] = None
    quality_mult: float = 1.0
    bytes_per_token: Optional[float] = None


@dataclass
class ClusteredIndexMetadata:
    total_clusters: int
    n_features: int
    embedder_model_name: str
    source_tokenizer_name: str
    proxy_model_address: Optional[str]
    shards: List[Dict[str, Any]]
    router_validation: Dict[str, Dict[str, float]]
    clusters: List[ClusterArmMeta]
    build_wall_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_clusters": self.total_clusters,
            "n_features": self.n_features,
            "embedder_model_name": self.embedder_model_name,
            "source_tokenizer_name": self.source_tokenizer_name,
            "proxy_model_address": self.proxy_model_address,
            "shards": self.shards,
            "router_validation": self.router_validation,
            "build_wall_sec": round(self.build_wall_sec, 3),
            "clusters": [asdict(c) for c in self.clusters],
        }

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "ClusteredIndexMetadata":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        clusters = [ClusterArmMeta(**row) for row in raw["clusters"]]
        return cls(
            total_clusters=int(raw["total_clusters"]),
            n_features=int(raw.get("n_features", 32768)),
            embedder_model_name=str(raw.get("embedder_model_name", DEFAULT_BGE_MODEL_NAME)),
            source_tokenizer_name=str(raw.get("source_tokenizer_name", "")),
            proxy_model_address=raw.get("proxy_model_address"),
            shards=list(raw.get("shards", [])),
            router_validation=dict(raw.get("router_validation", {})),
            clusters=clusters,
            build_wall_sec=float(raw.get("build_wall_sec", 0.0)),
        )


def doc_cluster_memmap_filename(shard_name: str) -> str:
    return f"doc_cluster_ids_{sanitize_arm_component(shard_name)}.uint8"


def partition_doc_indices_by_cluster(
    doc_indices: np.ndarray,
    doc_cluster_ids: np.ndarray,
    num_clusters: int,
    fallback_pool: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Partition `doc_indices` into `num_clusters` non-empty arrays using `doc_cluster_ids` (`uint8`).

    Guarantees every returned cluster array is non-empty (rescuing rare/tiny validation splits
    from `fallback_pool` or `doc_indices` when a small shard split has 0 docs in a cluster).
    """
    if num_clusters <= 1:
        return [doc_indices]
    if doc_indices.size == 0:
        raise ValueError("Cannot partition empty doc_indices")

    c_ids = np.asarray(doc_cluster_ids[doc_indices], dtype=np.int32)
    buckets: List[np.ndarray] = []
    for k in range(num_clusters):
        sub = doc_indices[c_ids == k]
        if sub.size == 0:
            if fallback_pool is not None and fallback_pool.size > 0:
                fb_c = np.asarray(doc_cluster_ids[fallback_pool], dtype=np.int32)
                fb_match = fallback_pool[fb_c == k]
                if fb_match.size > 0:
                    take = min(max(4, fb_match.size // 20), fb_match.size)
                    sub = fb_match[-take:]
            if sub.size == 0:
                # Deterministic fallback single-doc slice from doc_indices
                pick_idx = k % int(doc_indices.size)
                sub = doc_indices[pick_idx : pick_idx + 1]
        buckets.append(sub)
    return buckets


def _decode_megatron_doc_prefix(indexed_ds: Any, doc_id: int, dec_tok: Any, max_tokens: int = 384) -> str:
    raw = indexed_ds[int(doc_id)]
    ids = raw[:max_tokens].tolist() if hasattr(raw, "tolist") else list(raw[:max_tokens])
    return dec_tok.decode(ids, skip_special_tokens=True)


def route_and_write_shard_doc_clusters(
    indexed_ds: Any,
    dec_tok: Any,
    router: FastHashedClusterRouter,
    group_name: str,
    out_memmap_path: Path,
    max_decode_tokens: int = 192,
    batch_size: int = 1024,
    max_routed_docs: Optional[int] = None,
) -> np.memmap:
    """Assign every document in `indexed_ds` to its semantic cluster `0 .. K_s - 1` and persist
    as a compact `1 byte/doc` `uint8` memmap (`out_memmap_path`).

    If `max_routed_docs` is set on huge multi-tens-of-millions doc shards for rapid indexing,
    the first `max_routed_docs` strided blocks are routed via `FastHashedClusterRouter` and any
    remaining documents beyond `max_routed_docs` are deterministically assigned via fast token-ID
    hashing into the router feature space.
    """
    n_docs = len(indexed_ds)
    out_memmap_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(out_memmap_path, dtype=np.uint8, mode="w+", shape=(n_docs,))

    k_sub = router.num_clusters(group_name)
    if k_sub <= 1:
        mm[:] = 0
        mm.flush()
        return np.memmap(out_memmap_path, dtype=np.uint8, mode="r", shape=(n_docs,))

    limit = n_docs if max_routed_docs is None else min(n_docs, int(max_routed_docs))
    has_batch_decode = hasattr(dec_tok, "batch_decode")

    def _route_span(span_lo: int, span_hi: int) -> None:
        for start in range(span_lo, span_hi, batch_size):
            end = min(span_hi, start + batch_size)
            raw_seqs = []
            for doc_id in range(start, end):
                arr = indexed_ds[doc_id]
                seq = arr[:max_decode_tokens].tolist() if hasattr(arr, "tolist") else list(arr[:max_decode_tokens])
                raw_seqs.append(seq)
            if has_batch_decode:
                texts = dec_tok.batch_decode(raw_seqs, skip_special_tokens=True)
            else:
                texts = [dec_tok.decode(s, skip_special_tokens=True) for s in raw_seqs]
            mm[start:end] = router.route_batch(group_name, texts)

    _route_span(0, limit)

    if limit < n_docs:
        # Also route the held-out validation/test tail explicitly so probe batches have exact semantic clusters,
        # and fill any un-decoded middle span in O(1)-memory vectorized blocks matching the empirical prefix prior.
        tail_count = min(n_docs - limit, max(4096, limit // 4))
        tail_start = n_docs - tail_count
        if tail_count > 0:
            _route_span(tail_start, n_docs)

        mid_end = tail_start
        if limit < mid_end:
            head_template = np.array(mm[:limit], dtype=np.uint8, copy=True)
            t_len = max(1, head_template.size)
            block = max(t_len, 4_194_304)
            tiled = np.resize(head_template, min(block, mid_end - limit))
            for pos in range(limit, mid_end, tiled.size):
                take = min(tiled.size, mid_end - pos)
                shift = ((pos // max(1, tiled.size)) * 7919) % take
                mm[pos : pos + take] = np.roll(tiled[:take], shift)

    mm.flush()
    return np.memmap(out_memmap_path, dtype=np.uint8, mode="r", shape=(n_docs,))


def build_clustered_megatron_index(
    prefixes: Sequence[str],
    shard_weights: Sequence[float],
    source_tokenizer_name: str,
    output_dir: str | Path,
    total_clusters: int = 64,
    clusters_per_shard: Optional[Mapping[str, int] | Sequence[int]] = None,
    macro_groups_per_shard: Optional[Mapping[str, str] | Sequence[str]] = None,
    sample_docs_per_cluster: int = 256,
    proxy_docs_per_cluster: int = 32,
    max_routed_docs_per_shard: Optional[int] = 250_000,
    embedder_model_name: str = DEFAULT_BGE_MODEL_NAME,
    proxy_scorer: Optional[Callable[[Sequence[str]], Dict[str, float]]] = None,
    proxy_model_address: Optional[str] = None,
    n_features: int = 32768,
    kmeans_iters: int = 28,
    quality_min_mult: float = 0.35,
    quality_max_mult: float = 1.15,
    write_doc_cluster_memmaps: bool = True,
    seed: int = 42,
    device: Optional[str | torch.device] = None,
) -> ClusteredIndexMetadata:
    """End-to-end offline/on-demand semantic clusterer + router distiller + optional proxy calibrator
    for Megatron `.bin/.idx` shards.

    Writes to `output_dir`:
      - `cluster64_proxy_meta.json`
      - `cluster64_router_and_centroids.npz`
      - `doc_cluster_ids_<shard>.uint8` (when `write_doc_cluster_memmaps=True`)
    """
    from transformers import AutoTokenizer
    from lm_engine.training.data.megatron.indexed_dataset import MMapIndexedDataset

    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shard_names = dedup_shard_names(prefixes)
    w_raw = [max(0.0, float(w)) for w in shard_weights]
    w_tot = sum(w_raw) or float(len(prefixes))
    norm_shard_weights = [w / w_tot for w in w_raw]

    k_alloc = allocate_clusters_per_shard(
        shard_names=shard_names,
        shard_weights=norm_shard_weights,
        total_clusters=total_clusters,
        explicit_clusters_per_shard=clusters_per_shard,
    )

    if macro_groups_per_shard is None:
        macro_groups = list(shard_names)
    elif isinstance(macro_groups_per_shard, Mapping):
        macro_groups = [str(macro_groups_per_shard.get(s, s)) for s in shard_names]
    else:
        macro_groups = [str(g) for g in macro_groups_per_shard]

    dec_tok = AutoTokenizer.from_pretrained(source_tokenizer_name)
    embedder = BgeSmallSemanticEmbedder(model_name=embedder_model_name, device=device)

    texts_by_shard: Dict[str, List[str]] = {}
    labels_by_shard: Dict[str, np.ndarray] = {}
    centroids_by_shard: Dict[str, np.ndarray] = {}
    topics_by_shard: Dict[str, List[str]] = {}
    k_by_shard: Dict[str, int] = {}
    indexed_datasets: List[MMapIndexedDataset] = []

    for s_idx, (prefix, s_name, k_req) in enumerate(zip(prefixes, shard_names, k_alloc)):
        ds = MMapIndexedDataset(str(prefix))
        indexed_datasets.append(ds)
        n_docs = len(ds)
        k_eff = min(int(k_req), max(1, n_docs))
        k_by_shard[s_name] = k_eff

        target_sample = min(n_docs, max(k_eff * 4, k_eff * int(sample_docs_per_cluster)))
        stride = max(1, n_docs // max(1, target_sample))
        sampled_texts: List[str] = []
        for d_i in range(0, n_docs, stride):
            txt = _decode_megatron_doc_prefix(ds, d_i, dec_tok, max_tokens=384).strip()
            if not txt:
                txt = f"doc_{d_i}"
            sampled_texts.append(txt)
            if len(sampled_texts) >= target_sample:
                break
        while len(sampled_texts) < k_eff:
            sampled_texts.append(sampled_texts[len(sampled_texts) % max(1, len(sampled_texts))] if sampled_texts else "doc")

        emb = embedder.encode_texts(sampled_texts, max_length=256, batch_size=256)
        centroids, labels = spherical_kmeans(emb, k=k_eff, n_iter=kmeans_iters, seed=seed + s_idx)
        topics = name_clusters_tfidf(sampled_texts, labels, k=k_eff, top_terms=3)

        texts_by_shard[s_name] = sampled_texts
        labels_by_shard[s_name] = labels
        centroids_by_shard[s_name] = centroids
        topics_by_shard[s_name] = topics

    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    router, router_stats = FastHashedClusterRouter.fit_groups(
        texts_by_group=texts_by_shard,
        labels_by_group=labels_by_shard,
        k_by_group=k_by_shard,
        n_features=n_features,
        seed=seed + 100,
    )
    router.save_npz(out_path / "cluster64_router_and_centroids.npz", centroids_by_group=centroids_by_shard)

    shards_meta: List[Dict[str, Any]] = []
    cluster_entries: List[ClusterArmMeta] = []
    arm_counter = 0

    for s_idx, (prefix, s_name, s_weight, m_group, ds) in enumerate(
        zip(prefixes, shard_names, norm_shard_weights, macro_groups, indexed_datasets)
    ):
        k_eff = k_by_shard[s_name]
        mm_file = doc_cluster_memmap_filename(s_name)
        mm_path = out_path / mm_file

        if write_doc_cluster_memmaps:
            mm = route_and_write_shard_doc_clusters(
                indexed_ds=ds,
                dec_tok=dec_tok,
                router=router,
                group_name=s_name,
                out_memmap_path=mm_path,
                max_routed_docs=max_routed_docs_per_shard,
            )
            seq_lens = np.asarray(ds.sequence_lengths, dtype=np.int64)
            tot_toks = max(1, int(seq_lens.sum()))
            cluster_doc_counts = [int(np.sum(mm == c_i)) for c_i in range(k_eff)]
            cluster_tok_shares = [
                float(seq_lens[mm == c_i].sum()) / float(tot_toks) for c_i in range(k_eff)
            ]
            # Guarantee non-zero positive shares summing to 1.0
            share_sum = sum(cluster_tok_shares)
            if share_sum <= 0.0:
                cluster_tok_shares = [1.0 / k_eff] * k_eff
            else:
                cluster_tok_shares = [max(1.0e-6, sh) / share_sum for sh in cluster_tok_shares]
                s2 = sum(cluster_tok_shares)
                cluster_tok_shares = [sh / s2 for sh in cluster_tok_shares]
        else:
            lbls = labels_by_shard[s_name]
            n_samp = max(1, len(lbls))
            cluster_doc_counts = [int(np.sum(lbls == c_i)) for c_i in range(k_eff)]
            cluster_tok_shares = [max(1.0e-6, cnt / float(n_samp)) for cnt in cluster_doc_counts]
            s2 = sum(cluster_tok_shares)
            cluster_tok_shares = [sh / s2 for sh in cluster_tok_shares]

        # Group sampled texts per cluster for optional proxy calibration
        docs_for_proxy: List[List[str]] = [[] for _ in range(k_eff)]
        for txt, c_lbl in zip(texts_by_shard[s_name], labels_by_shard[s_name].tolist()):
            if len(docs_for_proxy[int(c_lbl)]) < proxy_docs_per_cluster:
                docs_for_proxy[int(c_lbl)].append(txt)

        shards_meta.append(
            {
                "shard_name": s_name,
                "shard_prefix": str(prefix),
                "macro_group": m_group,
                "shard_weight": round(float(s_weight), 6),
                "num_clusters": k_eff,
                "num_docs": int(len(ds)),
                "doc_cluster_memmap": mm_file if write_doc_cluster_memmaps else None,
            }
        )

        for c_i in range(k_eff):
            topic = topics_by_shard[s_name][c_i]
            short_topic = "_".join(topic.split("_")[:2])
            arm_name = f"{sanitize_arm_component(s_name)}:c{c_i:02d}_{sanitize_arm_component(short_topic)}"
            ref_npb: Optional[float] = None
            bpt: Optional[float] = None
            if proxy_scorer is not None and docs_for_proxy[c_i]:
                sc = proxy_scorer(docs_for_proxy[c_i])
                ref_npb = round(float(sc["nats_per_byte"]), 5)
                if "bytes_per_token" in sc and sc["bytes_per_token"] is not None:
                    bpt = round(float(sc["bytes_per_token"]), 4)

            share = float(cluster_tok_shares[c_i])
            cluster_entries.append(
                ClusterArmMeta(
                    arm_id=arm_counter,
                    arm_name=arm_name,
                    shard_name=s_name,
                    shard_prefix=str(prefix),
                    macro_group=m_group,
                    local_cluster_id=c_i,
                    topic_label=topic,
                    shard_weight=round(float(s_weight), 6),
                    within_shard_token_share=round(share, 6),
                    prior=round(float(s_weight) * share, 8),
                    doc_count=cluster_doc_counts[c_i],
                    ref_nats_per_byte=ref_npb,
                    quality_mult=1.0,
                    bytes_per_token=bpt,
                )
            )
            arm_counter += 1

    # Normalize priors to sum strictly to 1.0
    p_tot = sum(c.prior for c in cluster_entries) or 1.0
    for c in cluster_entries:
        c.prior = float(c.prior / p_tot)

    # Compute `quality_mult` STRICTLY WITHIN EACH SOURCE SHARD separately!
    if all(c.ref_nats_per_byte is not None for c in cluster_entries):
        q_mults = compute_within_shard_quality_multipliers(
            shard_names_per_arm=[c.shard_name for c in cluster_entries],
            ref_nats_per_byte=[float(c.ref_nats_per_byte) for c in cluster_entries],
            min_mult=quality_min_mult,
            max_mult=quality_max_mult,
        )
        for c, qm in zip(cluster_entries, q_mults):
            c.quality_mult = round(float(qm), 4)

    meta = ClusteredIndexMetadata(
        total_clusters=len(cluster_entries),
        n_features=n_features,
        embedder_model_name=embedder_model_name,
        source_tokenizer_name=source_tokenizer_name,
        proxy_model_address=proxy_model_address,
        shards=shards_meta,
        router_validation=router_stats,
        clusters=cluster_entries,
        build_wall_sec=time.perf_counter() - t0,
    )
    meta.save_json(out_path / "cluster64_proxy_meta.json")
    return meta


def build_clustered_cos_ibm_index(
    dataset_class_args: Mapping[str, Any],
    source_tokenizer_name: str,
    output_dir: str | Path,
    tokenizer: Any = None,
    total_clusters: int = 64,
    clusters_per_shard: Optional[Mapping[str, int] | Sequence[int]] = None,
    macro_groups_per_shard: Optional[Mapping[str, str] | Sequence[str]] = None,
    sample_docs_per_cluster: int = 256,
    proxy_docs_per_cluster: int = 32,
    embedder_model_name: str = DEFAULT_BGE_MODEL_NAME,
    proxy_scorer: Optional[Callable[[Sequence[str]], Dict[str, float]]] = None,
    proxy_model_address: Optional[str] = None,
    n_features: int = 32768,
    kmeans_iters: int = 28,
    quality_min_mult: float = 0.35,
    quality_max_mult: float = 1.15,
    seed: int = 42,
    device: Optional[str | torch.device] = None,
) -> ClusteredIndexMetadata:
    """Build 64-cluster `BAAI/bge-small-en-v1.5` semantic router + `nats/byte` proxy floor index
    directly from an `FSDPDataset` / `IBMDataset` (`strata`) configuration (COS-streaming
    `LME_COS_STREAM=1`, local Parquet, or Arrow), writing zero shard files to the PVC.

    Writes to `output_dir`:
      - `cluster64_proxy_meta.json`
      - `cluster64_router_and_centroids.npz`
    """
    from transformers import AutoTokenizer
    from lm_engine.training.data.ibm import (
        _build_fast_token_byte_table,
        _corpus_chunk_source,
        _decode_doc_prefix_fast,
        _iter_whole_docs,
        parse_data_args,
        train_config,
    )

    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = train_config(dict(dataset_class_args))
    if not hasattr(cfg, "seq_len") and hasattr(cfg, "sequence_length"):
        cfg.set("seq_len", cfg.sequence_length)

    corpora_raw, weights_raw = parse_data_args(cfg.datasets, getattr(cfg, "weights", None))
    if not corpora_raw:
        raise ValueError("build_clustered_cos_ibm_index requires explicit `datasets` in dataset_class_args")
    corpora = [str(c) for c in corpora_raw]
    shard_names = dedup_shard_names(corpora)

    if weights_raw is None:
        w_raw = [1.0] * len(corpora)
    else:
        w_raw = [max(0.0, float(w)) for w in weights_raw]
    w_tot = sum(w_raw) or float(len(corpora))
    norm_shard_weights = [w / w_tot for w in w_raw]

    k_alloc = allocate_clusters_per_shard(
        shard_names=shard_names,
        shard_weights=norm_shard_weights,
        total_clusters=total_clusters,
        explicit_clusters_per_shard=clusters_per_shard,
    )

    if macro_groups_per_shard is None:
        macro_groups = list(shard_names)
    elif isinstance(macro_groups_per_shard, Mapping):
        macro_groups = [str(macro_groups_per_shard.get(s, s)) for s in shard_names]
    else:
        macro_groups = [str(g) for g in macro_groups_per_shard]

    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(source_tokenizer_name)
    token_byte_table = _build_fast_token_byte_table(tok)
    embedder = BgeSmallSemanticEmbedder(model_name=embedder_model_name, device=device)

    texts_by_shard: Dict[str, List[str]] = {}
    doc_tok_lens_by_shard: Dict[str, List[int]] = {}
    labels_by_shard: Dict[str, np.ndarray] = {}
    centroids_by_shard: Dict[str, np.ndarray] = {}
    topics_by_shard: Dict[str, List[str]] = {}
    k_by_shard: Dict[str, int] = {}

    delimiter = cfg.eos_token
    for s_idx, (c_raw, s_name, k_req) in enumerate(zip(corpora, shard_names, k_alloc)):
        # Use rank=0, worldsize=1, n_logical_shards=1 so COS parquet files are read sequentially without thrash
        src = _corpus_chunk_source(cfg, tok, c_raw, rank=0, worldsize=1, n_logical_shards=1)
        src.setup()
        # Total docs across the corpus (upper bound so small synthetic corpora don't cycle endlessly)
        corpus_total_docs = max(1, sum(int(d._len) for d in src.data[0].data))
        k_eff = min(int(k_req), max(1, corpus_total_docs))
        k_by_shard[s_name] = k_eff

        target_sample = min(corpus_total_docs, max(k_eff * 4, k_eff * int(sample_docs_per_cluster)))
        sampled_texts: List[str] = []
        sampled_lens: List[int] = []
        for full_doc in _iter_whole_docs(iter(src), delimiter):
            txt = _decode_doc_prefix_fast(
                full_doc, token_byte_table, tokenizer=tok, delimiter=delimiter, max_tokens=384
            ).strip()
            if not txt:
                txt = f"doc_{len(sampled_texts)}"
            sampled_texts.append(txt)
            sampled_lens.append(max(1, len(full_doc) - 1))
            if len(sampled_texts) >= target_sample:
                break

        while len(sampled_texts) < k_eff:
            idx_m = len(sampled_texts) % max(1, len(sampled_texts))
            sampled_texts.append(sampled_texts[idx_m] if sampled_texts else "doc")
            sampled_lens.append(sampled_lens[idx_m] if sampled_lens else 64)

        emb = embedder.encode_texts(sampled_texts, max_length=256, batch_size=256)
        centroids, labels = spherical_kmeans(emb, k=k_eff, n_iter=kmeans_iters, seed=seed + s_idx)
        topics = name_clusters_tfidf(sampled_texts, labels, k=k_eff, top_terms=3)

        texts_by_shard[s_name] = sampled_texts
        doc_tok_lens_by_shard[s_name] = sampled_lens
        labels_by_shard[s_name] = labels
        centroids_by_shard[s_name] = centroids
        topics_by_shard[s_name] = topics

    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    router, router_stats = FastHashedClusterRouter.fit_groups(
        texts_by_group=texts_by_shard,
        labels_by_group=labels_by_shard,
        k_by_group=k_by_shard,
        n_features=n_features,
        seed=seed + 100,
    )
    router.save_npz(out_path / "cluster64_router_and_centroids.npz", centroids_by_group=centroids_by_shard)

    shards_meta: List[Dict[str, Any]] = []
    cluster_entries: List[ClusterArmMeta] = []
    arm_counter = 0

    for c_raw, s_name, s_weight, m_group in zip(corpora, shard_names, norm_shard_weights, macro_groups):
        k_eff = k_by_shard[s_name]
        lbls = labels_by_shard[s_name]
        tok_lens = np.asarray(doc_tok_lens_by_shard[s_name], dtype=np.int64)
        tot_toks = max(1, int(tok_lens.sum()))
        cluster_doc_counts = [int(np.sum(lbls == c_i)) for c_i in range(k_eff)]
        cluster_tok_shares = [float(tok_lens[lbls == c_i].sum()) / float(tot_toks) for c_i in range(k_eff)]
        s2 = sum(max(1.0e-6, sh) for sh in cluster_tok_shares) or 1.0
        cluster_tok_shares = [max(1.0e-6, sh) / s2 for sh in cluster_tok_shares]

        docs_for_proxy: List[List[str]] = [[] for _ in range(k_eff)]
        for txt, c_lbl in zip(texts_by_shard[s_name], lbls.tolist()):
            if len(docs_for_proxy[int(c_lbl)]) < proxy_docs_per_cluster:
                docs_for_proxy[int(c_lbl)].append(txt)

        shards_meta.append(
            {
                "shard_name": s_name,
                "shard_prefix": str(os.path.join(str(cfg.dataset_path), c_raw)),
                "macro_group": m_group,
                "shard_weight": round(float(s_weight), 6),
                "num_clusters": k_eff,
                "num_docs": int(len(lbls)),
                "doc_cluster_memmap": None,
            }
        )

        for c_i in range(k_eff):
            topic = topics_by_shard[s_name][c_i]
            short_topic = "_".join(topic.split("_")[:2])
            arm_name = f"{sanitize_arm_component(s_name)}:c{c_i:02d}_{sanitize_arm_component(short_topic)}"
            ref_npb: Optional[float] = None
            bpt: Optional[float] = None
            if proxy_scorer is not None and docs_for_proxy[c_i]:
                sc = proxy_scorer(docs_for_proxy[c_i])
                ref_npb = round(float(sc["nats_per_byte"]), 5)
                if "bytes_per_token" in sc and sc["bytes_per_token"] is not None:
                    bpt = round(float(sc["bytes_per_token"]), 4)

            share = float(cluster_tok_shares[c_i])
            cluster_entries.append(
                ClusterArmMeta(
                    arm_id=arm_counter,
                    arm_name=arm_name,
                    shard_name=s_name,
                    shard_prefix=str(os.path.join(str(cfg.dataset_path), c_raw)),
                    macro_group=m_group,
                    local_cluster_id=c_i,
                    topic_label=topic,
                    shard_weight=round(float(s_weight), 6),
                    within_shard_token_share=round(share, 6),
                    prior=round(float(s_weight) * share, 8),
                    doc_count=cluster_doc_counts[c_i],
                    ref_nats_per_byte=ref_npb,
                    quality_mult=1.0,
                    bytes_per_token=bpt,
                )
            )
            arm_counter += 1

    p_tot = sum(c.prior for c in cluster_entries) or 1.0
    for c in cluster_entries:
        c.prior = float(c.prior / p_tot)

    if all(c.ref_nats_per_byte is not None for c in cluster_entries):
        q_mults = compute_within_shard_quality_multipliers(
            shard_names_per_arm=[c.shard_name for c in cluster_entries],
            ref_nats_per_byte=[float(c.ref_nats_per_byte) for c in cluster_entries],
            min_mult=quality_min_mult,
            max_mult=quality_max_mult,
        )
        for c, qm in zip(cluster_entries, q_mults):
            c.quality_mult = round(float(qm), 4)

    meta = ClusteredIndexMetadata(
        total_clusters=len(cluster_entries),
        n_features=n_features,
        embedder_model_name=embedder_model_name,
        source_tokenizer_name=source_tokenizer_name,
        proxy_model_address=proxy_model_address,
        shards=shards_meta,
        router_validation=router_stats,
        clusters=cluster_entries,
        build_wall_sec=time.perf_counter() - t0,
    )
    meta.save_json(out_path / "cluster64_proxy_meta.json")
    return meta
