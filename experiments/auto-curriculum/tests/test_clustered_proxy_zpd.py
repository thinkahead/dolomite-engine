"""Comprehensive CPU Unit & Integration Test Suite for the 64-Cluster Semantic +
Configurable Proxy Model (`nats/byte`) `ZPD+LP` Auto-Curriculum.

Covers:
  1. Spherical K-Means (`k-means++` + empty-cluster rescue) and TF-IDF semantic topic naming.
  2. Multi-shard `FastHashedClusterRouter` distillation and `.npz` round-trip.
  3. 64-cluster shard allocation (`allocate_clusters_per_shard`).
  4. **Within-shard `quality_mult` normalization & macro-budget protection** (verifying Python
     Code is NEVER squeezed out by lower-entropy LaTeX Math!).
  5. **Tokenizer-agnostic `nats/byte` cross-tokenizer invariance** (proving identical `nats/byte`
     across multi-byte subword vs byte/Compact-4k tokenizations, and cross-tokenizer student/proxy probing).
  6. Polymorphic `proxy_model_address` backends:
       - Local unsharded `dolomite-engine` checkpoint (`LLMAdapter_HF` safetensors + `offload_proxy_to_cpu`),
       - Live HTTP `/v1/completions` (OpenAI/vLLM echo-logprob protocol) & `/score` endpoints,
       - Precomputed `file://.../proxy_floors.json` (`0.0%` runtime overhead).
  7. **Entropy-inversion elimination**: `StructuredSTEM` (`Delta_L > 0`) >> `NoisyWebJunk` (`Delta_L ~ 0`),
     windowed excess-loss LP, forgetting guard, and `state_dict` round-trip.
  8. End-to-end `MegatronDataset` + `RetokenizedMegatronDataset(compact4k)` `DynamicZPDLPMegatronDataset`
     `weights_shm` OS shared-memory integration & 350M production YAML config validation.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest
import torch

AUTO_CURR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = AUTO_CURR_DIR.parents[1]
for _p in (str(REPO_ROOT), str(AUTO_CURR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lm_engine.training  # noqa: E402, F401
from lm_engine.tokenizers.compact4k import ExactLUTCompact4kTokenizer  # noqa: E402
from lm_engine.training.arguments import TrainingArgs  # noqa: E402
from lm_engine.training.containers import ModelContainer  # noqa: E402
import lm_engine.training.data as lm_data  # noqa: E402
from lm_engine.training.data import get_next_batch  # noqa: E402
from lm_engine.training.data.megatron.bin import get_bin_path  # noqa: E402
from lm_engine.training.data.megatron.indexed_dataset import MMapIndexedDatasetBuilder, get_idx_path  # noqa: E402
from lm_engine.training.hf_adapter import LLMAdapter_HF  # noqa: E402
from lm_engine.training.model_wrapper import ModelWrapperForPretraining  # noqa: E402
from lm_engine.training.models import GPTBaseConfig, GPTBaseForCausalLM  # noqa: E402
from lm_engine.training.parallel import ProcessGroupManager  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from clustered_proxy_zpd import (  # noqa: E402
    BgeSmallSemanticEmbedder,
    CachedFloorsProxyScorer,
    ClusteredProxyZPDConfig,
    ClusteredProxyZPDScheduler,
    FastHashedClusterRouter,
    HttpEndpointProxyScorer,
    LocalModelProxyScorer,
    TokenByteLengthTable,
    allocate_clusters_per_shard,
    build_clustered_megatron_index,
    build_proxy_scorer,
    clustered_proxy_zpd_context,
    compute_cluster_quality_multipliers,
    compute_within_shard_quality_multipliers,
    name_clusters_tfidf,
    nll_sum_and_bytes_to_nats_per_byte,
    spherical_kmeans,
)
from train_clustered_proxy_zpd import parse_entrypoint_args  # noqa: E402


def _resolve_test_source_tokenizer() -> str:
    granite = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/tokenizers/granite-4.0-tiktoken"
    if os.path.exists(granite):
        return granite
    return str(REPO_ROOT / "tokenizers" / "utf8_bytes")


def _build_topical_megatron_shard(
    prefix: str,
    tok: Any,
    topic_templates: Sequence[str],
    docs_per_topic: int = 24,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix), dtype=np.int32)
    for t_idx, tmpl in enumerate(topic_templates):
        for d_i in range(docs_per_topic):
            text = f"{tmpl} Example variation {d_i} section {int(rng.integers(1, 50))}. " * 3
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) < 24:
                ids = (ids * (24 // max(1, len(ids)) + 2))[:36]
            builder.add_item(torch.tensor(ids, dtype=torch.int32))
            builder.end_document()
    builder.finalize(get_idx_path(prefix))


def _make_tiny_gpt_config_dict(vocab_size: int, bos_id: int, eos_id: int, pad_id: int, bpt: float = 4.5) -> Dict[str, Any]:
    return {
        "model_type": "gpt_base",
        "vocab_size": vocab_size,
        "hidden_size": 64,
        "num_layers": 2,
        "max_position_embeddings": 128,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_theta": 10000,
        "rope_scaling": None,
        "rope_dim": 16,
        "m_emb": None,
        "m_width": None,
        "m_residual": None,
        "initializer_range": 0.02,
        "init_method": "normal",
        "embedding_init_method": "normal",
        "use_depth_scaled_init": True,
        "tie_word_embeddings": True,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "bytes_per_token": bpt,
        "sequence_mixer_blocks": [
            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
        ],
        "mlp_blocks": [
            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
        ],
    }


def test_spherical_kmeans_empty_cluster_rescue_and_tfidf_naming() -> None:
    embedder = BgeSmallSemanticEmbedder(model_name="hashed_384d", device="cpu")
    docs = (
        ["Quantum mechanics wavefunction Hamiltonian Schrödinger energy eigenvalues physics."] * 25
        + ["Python def quicksort class iterator generator asyncio typing list comprehension."] * 25
        + ["Corporate balance sheet dividend equity bond portfolio valuation finance market."] * 25
        + ["Cardiovascular clinical trial insulin metabolism immunology diagnosis patients."] * 25
    )
    emb = embedder.encode_texts(docs)
    assert emb.shape == (100, 384)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)

    centroids, labels = spherical_kmeans(emb, k=4, n_iter=25, seed=7)
    assert centroids.shape == (4, 384)
    assert set(labels.tolist()) == {0, 1, 2, 3}
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5)

    # Also verify empty-cluster rescue when 95 points are nearly identical and K=6
    rng = np.random.default_rng(11)
    skewed = np.vstack(
        [
            np.tile(emb[0], (94, 1)) + 1e-4 * rng.standard_normal((94, 384)).astype(np.float32),
            emb[[25, 50, 75, 26, 51, 76]],
        ]
    )
    skewed /= np.linalg.norm(skewed, axis=1, keepdims=True)
    _, skewed_labels = spherical_kmeans(skewed, k=6, n_iter=20, seed=11)
    assert len(set(skewed_labels.tolist())) == 6, "Empty-cluster rescue must populate all K clusters"

    names = name_clusters_tfidf(docs, labels, k=4, top_terms=3)
    assert len(names) == 4
    joined = " ".join(names)
    assert "quantum" in joined or "physics" in joined
    assert "python" in joined or "def" in joined


def test_fast_hashed_cluster_router_distillation_and_npz_roundtrip() -> None:
    topics = [
        "Algebraic geometry cohomology sheaves commutative rings polynomials ideals.",
        "Python asyncio coroutine event loop socket http server client request.",
        "Photosynthesis chloroplast cellular respiration glucose mitochondria biology.",
        "Constitutional law supreme court jurisdiction statute appellate precedent.",
    ]
    texts: List[str] = []
    labels_list: List[int] = []
    for c_id, base in enumerate(topics):
        for i in range(40):
            texts.append(f"{base} Document sample {i} detailed discussion.")
            labels_list.append(c_id)
    labels = np.asarray(labels_list, dtype=np.int32)

    router, stats = FastHashedClusterRouter.fit_groups(
        texts_by_group={"web_shard": texts, "code_shard": texts[:80]},
        labels_by_group={"web_shard": labels, "code_shard": labels[:80]},
        k_by_group={"web_shard": 4, "code_shard": 2},
        n_features=4096,
        epochs=10,
    )
    assert stats["web_shard"]["val_top1_acc"] >= 0.90
    assert router.route_doc("web_shard", topics[1]) == 1
    batch_cids = router.route_batch("web_shard", topics)
    assert batch_cids.dtype == np.uint8
    assert batch_cids.tolist() == [0, 1, 2, 3]

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = Path(tmpdir) / "router.npz"
        router.save_npz(npz_path, centroids_by_group={"web_shard": np.ones((4, 16), dtype=np.float32)})
        restored, cents = FastHashedClusterRouter.load_npz(npz_path)
        assert restored.route_batch("web_shard", topics).tolist() == [0, 1, 2, 3]
        assert cents["web_shard"].shape == (4, 16)


def test_allocate_clusters_per_shard_sum_to_64() -> None:
    shards = ["web_0", "web_1", "megamath", "finemath"]
    weights = [0.35, 0.35, 0.15, 0.15]
    auto_k = allocate_clusters_per_shard(shards, weights, total_clusters=64)
    assert sum(auto_k) == 64
    assert auto_k == [22, 22, 10, 10]

    explicit_k = allocate_clusters_per_shard(shards, weights, total_clusters=64, explicit_clusters_per_shard=[24, 24, 8, 8])
    assert sum(explicit_k) == 64 and explicit_k == [24, 24, 8, 8]


def test_within_shard_quality_mult_prevents_math_squeezing_code() -> None:
    """CRITICAL H100 TEST: Verify within-shard `quality_mult` + `preserve_shard_macro_budget`
    prevents low-entropy LaTeX Math (`~0.34 nats/B`) from penalizing or squeezing out Python Code (`~0.60 nats/B`).
    """
    # Real H100 ratio: 12 Math clusters (~0.32-0.36 nats/B) + 4 Python Code clusters (~0.57-0.64 + 1 minified junk)
    math_refs = [0.32, 0.33, 0.33, 0.34, 0.34, 0.35, 0.35, 0.35, 0.36, 0.36, 0.37, 0.58]
    code_refs = [0.57, 0.59, 0.61, 0.92]  # last code cluster is minified junk

    # 1. Pooled normalization across Math (12) + Code (4) together wrongly crushes clean Python code to min_mult!
    pooled_mults = compute_cluster_quality_multipliers(math_refs + code_refs, min_mult=0.35, max_mult=1.15)
    clean_code_pooled_mean = float(np.mean(pooled_mults[12:15]))
    assert clean_code_pooled_mean < 0.45, "Pooled MAD falsely penalizes clean Python code against Math median"

    # 2. Within-shard normalization keeps clean Python code >= 1.0 while still penalizing noisy code junk!
    shard_tags = (["math_shard"] * 12) + (["code_shard"] * 4)
    within_mults = compute_within_shard_quality_multipliers(
        shard_names_per_arm=shard_tags,
        ref_nats_per_byte=math_refs + code_refs,
        min_mult=0.35,
        max_mult=1.15,
    )
    clean_code_within_mean = float(np.mean(within_mults[12:15]))
    noisy_code_mult = within_mults[15]
    noisy_math_mult = within_mults[11]
    assert clean_code_within_mean >= 0.98
    assert noisy_code_mult < 0.55
    assert noisy_math_mult < 0.55

    # 3. Verify `ClusteredProxyZPDScheduler` preserves exact Math (0.60) & Code (0.40) macro budgets!
    arm_names = [f"math:c{i:02d}" for i in range(12)] + [f"code:c{i:02d}" for i in range(4)]
    priors = ([0.60 / 12.0] * 12) + ([0.40 / 4.0] * 4)
    cfg = ClusteredProxyZPDConfig(
        total_clusters=16,
        preserve_shard_macro_budget=True,
        exploration_floor=0.15,
        max_arm_weight_mult=3.0,
    )
    sched = ClusteredProxyZPDScheduler(
        arm_names=arm_names,
        base_priors=priors,
        cfg=cfg,
        shard_names=shard_tags,
        macro_groups=shard_tags,
        initial_proxy_npb=math_refs + code_refs,
    )
    student_npb = [r + 0.35 for r in math_refs[:11]] + [0.60] + [r + 0.38 for r in code_refs[:3]] + [0.94]
    weights = sched.update(step=250, arm_losses=student_npb)
    assert math.isclose(sum(weights), 1.0, rel_tol=1e-9)
    assert math.isclose(sum(weights[:12]), 0.60, rel_tol=1e-9)
    assert math.isclose(sum(weights[12:]), 0.40, rel_tol=1e-9)
    # Clean code clusters receive much more weight than minified junk cluster!
    assert weights[12] > 2.5 * weights[15]


def test_nats_per_byte_cross_tokenizer_invariance() -> None:
    """Verify `nats/byte` is strictly invariant to tokenization granularity and enables cross-tokenizer proxy scoring."""
    sample_text = "Theorem 4.2: Every compact Riemannian manifold admits a discrete Laplace-Beltrami spectrum!"
    utf8_bytes = sample_text.encode("utf-8")
    n_bytes = len(utf8_bytes)

    # Suppose an autoregressive distribution assigns exact log-prob -0.52 nats per UTF-8 byte:
    true_npb = 0.52
    total_string_nll = true_npb * n_bytes

    # Tokenizer A: 4-byte chunks; Tokenizer B: 1-byte raw bytes -> per-token NLL differs 4x, nats/byte is IDENTICAL!
    tok_a_count = math.ceil(n_bytes / 4.0)
    tok_b_count = n_bytes
    tok_a_nll = total_string_nll / tok_a_count
    tok_b_nll = total_string_nll / tok_b_count
    assert tok_a_nll > 3.5 * tok_b_nll
    assert math.isclose(
        nll_sum_and_bytes_to_nats_per_byte(tok_a_nll * tok_a_count, n_bytes),
        nll_sum_and_bytes_to_nats_per_byte(tok_b_nll * tok_b_count, n_bytes),
        rel_tol=1e-12,
    )

    # Verify `TokenByteLengthTable` matches exact UTF-8 byte counts on real granite BPE & Compact-4k tokenizers
    src_tok_path = _resolve_test_source_tokenizer()
    bpe_tok = AutoTokenizer.from_pretrained(src_tok_path)
    bpe_table = TokenByteLengthTable.from_tokenizer(bpe_tok)
    bpe_ids = bpe_tok.encode(sample_text, add_special_tokens=False)
    assert bpe_table.count_target_bytes(np.asarray(bpe_ids)) == n_bytes

    if "granite" in src_tok_path:
        c4k_tok = ExactLUTCompact4kTokenizer(
            source_tokenizer_name=src_tok_path,
            compact_vocab_json=REPO_ROOT / "tokenizers/compact4k/compact4k_vocab.json",
        )
        c4k_table = TokenByteLengthTable.from_tokenizer(c4k_tok)
        c4k_ids = c4k_tok.encode(sample_text, add_special_tokens=False)
        assert len(c4k_ids) != len(bpe_ids), "Compact-4k and cl100k BPE produce different token counts"
        assert c4k_table.count_target_bytes(np.asarray(c4k_ids)) == n_bytes, "Exact UTF-8 byte count must match 100%"


def test_all_three_proxy_model_address_backends_local_http_and_cached_json() -> None:
    """Test local unsharded `dolomite-engine` checkpoint, live HTTP (`/v1/completions` + `/score`),
    and `file://.../proxy_floors.json` backends via `build_proxy_scorer`.
    """
    src_tok_path = _resolve_test_source_tokenizer()
    is_granite = "granite" in src_tok_path
    vocab_sz = 100352 if is_granite else 256
    bos_id = 100257 if is_granite else 0
    pad_id = 100256 if is_granite else 0

    probe_texts = [
        "Linear algebra eigenvalues symmetric matrices orthogonal diagonalization proof.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    return lo\n",
    ]

    # 1. Local unsharded `dolomite-engine` checkpoint directory
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
    ):
        ckpt_dir = Path(tmpdir) / "tiny_proxy_ckpt"
        ckpt_dir.mkdir(parents=True)
        cfg_obj = GPTBaseConfig(**_make_tiny_gpt_config_dict(vocab_sz, bos_id, bos_id, pad_id))
        tiny_model = GPTBaseForCausalLM(cfg_obj).eval()
        tok = AutoTokenizer.from_pretrained(src_tok_path)
        tok.save_pretrained(str(ckpt_dir))
        LLMAdapter_HF(tiny_model).save_pretrained(str(ckpt_dir))

        local_scorer = build_proxy_scorer(
            proxy_model_address=str(ckpt_dir),
            proxy_eval_mode="online_paired_probe",
            device="cpu",
            offload_proxy_to_cpu=True,
        )
        assert isinstance(local_scorer, LocalModelProxyScorer)
        res_local = local_scorer.score_texts(probe_texts)
        assert res_local.nats_per_byte > 0.1 and math.isfinite(res_local.nats_per_byte)
        assert res_local.total_utf8_bytes > 50

        # Cross-tokenizer check: if Compact-4k is available, feed Compact-4k student batches into the BPE proxy!
        if is_granite:
            c4k_tok = ExactLUTCompact4kTokenizer(
                source_tokenizer_name=src_tok_path,
                compact_vocab_json=REPO_ROOT / "tokenizers/compact4k/compact4k_vocab.json",
            )
            c4k_ids = c4k_tok.encode(probe_texts[0], add_special_tokens=False)
            c4k_batch = torch.tensor([c4k_ids[:24]], dtype=torch.long)
            cross_res = local_scorer.score_student_token_batches([c4k_batch], student_tokenizer=c4k_tok)
            assert cross_res.nats_per_byte > 0.1 and math.isfinite(cross_res.nats_per_byte)

        # 2. Cached JSON floor file (`file://...`) -> 0.0% runtime overhead
        floors_json = Path(tmpdir) / "proxy_floors.json"
        floors_json.write_text(
            json.dumps({"web_0:c00_science": 0.425, "web_0:c01_spam": 0.785}),
            encoding="utf-8",
        )
        cached_scorer = build_proxy_scorer(f"file://{floors_json}", proxy_eval_mode="cached_cluster_floors")
        assert isinstance(cached_scorer, CachedFloorsProxyScorer)
        assert cached_scorer.get_cached_floor("web_0:c00_science") == pytest.approx(0.425)
        assert cached_scorer.get_cached_floor("web_0:c01_spam") == pytest.approx(0.785)

    # 3. Live Mock HTTP server testing both `/v1/completions` (vLLM echo-logprob) and `/score`
    class _MockProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # silence stderr noise
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path.endswith("/v1/completions"):
                prompts = payload["prompt"]
                choices = []
                for idx, p_txt in enumerate(prompts):
                    # Deterministic -0.48 nats/byte via echo token_logprobs
                    n_b = len(p_txt.encode("utf-8"))
                    choices.append(
                        {
                            "index": idx,
                            "logprobs": {
                                "tokens": ["<bos>", p_txt],
                                "token_logprobs": [None, -0.48 * n_b],
                            },
                        }
                    )
                resp = {"choices": choices}
            else:
                texts = payload["texts"]
                resp = {"nats_per_byte": [0.48 for _ in texts]}

            out_bytes = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockProxyHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        vllm_scorer = build_proxy_scorer(f"http://127.0.0.1:{port}/v1/completions", http_model_name="mock-vllm")
        assert isinstance(vllm_scorer, HttpEndpointProxyScorer)
        r_vllm = vllm_scorer.score_texts(probe_texts)
        assert r_vllm.nats_per_byte == pytest.approx(0.48, rel=1e-4)

        custom_scorer = build_proxy_scorer(f"http://127.0.0.1:{port}/score")
        r_custom = custom_scorer.score_texts(probe_texts)
        assert r_custom.nats_per_byte == pytest.approx(0.48, rel=1e-4)
    finally:
        server.shutdown()
        server.server_close()


def test_entropy_inversion_elimination_stem_beats_noisy_web_junk_and_checkpoint_roundtrip() -> None:
    """Verify excess-loss `ZPD+LP` eliminates entropy inversion:
    Even when `NoisyWebJunk` has HIGHER raw student loss (`1.12 nats/B`) than `StructuredSTEM` (`0.82 nats/B`),
    subtracting the proxy floor (`1.10` vs `0.42 nats/B`) focuses curriculum weight strongly on `StructuredSTEM`!
    """
    arm_names = ["web:c00_stem", "web:c01_encyclopedia", "web:c02_boilerplate", "web:c03_noisy_junk"]
    priors = [0.25, 0.25, 0.25, 0.25]
    proxy_floors = [0.42, 0.45, 0.30, 1.10]  # `c03_noisy_junk` has high irreducible noise!

    cfg = ClusteredProxyZPDConfig(
        total_clusters=4,
        temperature=0.35,
        exploration_floor=0.12,
        max_arm_weight_mult=3.0,
        lp_window_probes=3,
    )
    sched = ClusteredProxyZPDScheduler(
        arm_names=arm_names,
        base_priors=priors,
        cfg=cfg,
        shard_names=["web"] * 4,
        macro_groups=["web"] * 4,
        initial_proxy_npb=proxy_floors,
    )

    # Probe 1 (step 0): Noisy junk has highest raw NLL (1.12), boilerplate is mastered (0.31), STEM has learnable gap
    w0 = sched.update(step=0, arm_losses=[0.84, 0.86, 0.31, 1.12])
    assert math.isclose(sum(w0), 1.0, rel_tol=1e-9)
    assert w0[0] > 3.0 * w0[3], f"Expected STEM ({w0[0]:.4f}) >> NoisyWebJunk ({w0[3]:.4f})"
    assert w0[0] > w0[2], f"Expected STEM ({w0[0]:.4f}) > MasteredBoilerplate ({w0[2]:.4f})"

    # Probe 2 (step 250): STEM makes genuine reducible-loss progress (0.84 -> 0.72), junk stays stuck at 1.12
    w1 = sched.update(step=250, arm_losses=[0.72, 0.83, 0.31, 1.12])
    assert sched.states[0].lp_ema > 0.20
    assert sched.states[3].lp_ema == pytest.approx(0.0, abs=1e-6)
    assert w1[0] > w1[1] > w1[3]

    # Verify forgetting guard triggers smoothly if mastered cluster regresses above min_excess_npb
    w2 = sched.update(step=500, arm_losses=[0.70, 0.81, 0.52, 1.12])
    assert sched.states[2].last_forgetting > 0.35
    assert w2[2] > w1[2]

    # Verify exact checkpoint `state_dict` -> `load_state_dict` round-trip
    saved = sched.state_dict()
    restored = ClusteredProxyZPDScheduler(
        arm_names=arm_names,
        base_priors=priors,
        cfg=cfg,
        shard_names=["web"] * 4,
        macro_groups=["web"] * 4,
        initial_proxy_npb=proxy_floors,
    )
    restored.load_state_dict(saved)
    assert restored.get_weights() == pytest.approx(sched.get_weights(), abs=1e-9)
    next_a = sched.update(step=750, arm_losses=[0.66, 0.78, 0.45, 1.11])
    next_b = restored.update(step=750, arm_losses=[0.66, 0.78, 0.45, 1.11])
    assert next_a == pytest.approx(next_b, abs=1e-9)


def test_end_to_end_megatron_and_compact4k_dataloaders_weights_shm_and_yaml_configs() -> None:
    """End-to-end integration test across:
      1) `MegatronDataset` + `online_paired_probe` (`proxy_probe_stride=2`) + `weights_shm` sync,
      2) `RetokenizedMegatronDataset(compact4k)` + `cached_cluster_floors` with cross-tokenizer BPE proxy,
      3) Both 350M production YAML configs in `experiments/auto-curriculum/configs/`.
    """
    # Validate both production 350M YAML configs parse cleanly without touching `lm_engine/`!
    for yml_name in (
        "ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml",
        "ac_350M_compact4k_conv_s1_clustered64_proxy_zpd.yml",
    ):
        yml_path = AUTO_CURR_DIR / "configs" / yml_name
        clean_dict, cp_parsed = parse_entrypoint_args(
            ["--config", str(yml_path), "--proxy-eval-mode", "online_paired_probe", "--proxy-probe-stride", "3"]
        )
        t_args = TrainingArgs(**clean_dict)
        assert cp_parsed.enabled is True
        assert cp_parsed.total_clusters == 64
        assert cp_parsed.proxy_eval_mode == "online_paired_probe"
        assert cp_parsed.proxy_probe_stride == 3
        assert t_args.zpd_lp_args.enabled is False

    src_tok_path = _resolve_test_source_tokenizer()
    is_granite = "granite" in src_tok_path
    tok = AutoTokenizer.from_pretrained(src_tok_path)
    vocab_sz = 100352 if is_granite else 256
    bos_id = 100257 if is_granite else 0
    pad_id = 100256 if is_granite else 0

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_rank(0),
    ):
        web_prefix = os.path.join(tmpdir, "web_shard")
        math_prefix = os.path.join(tmpdir, "math_shard")
        _build_topical_megatron_shard(
            web_prefix,
            tok,
            topic_templates=[
                "Thermodynamics entropy heat engine Carnot cycle physics lectures.",
                "Medieval architecture gothic cathedral stone masonry history.",
                "ERROR 502 server timeout undefined hash 99182301 broken scrape!",
                "Financial accounting cash flow statement assets liabilities.",
            ],
            docs_per_topic=20,
            seed=1,
        )
        _build_topical_megatron_shard(
            math_prefix,
            tok,
            topic_templates=[
                "Let f(x) = x^2 + 3x + 2. By factoring, the roots are x = -1 and x = -2.",
                "def gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return a",
            ],
            docs_per_topic=20,
            seed=2,
        )

        # Save a tiny unsharded BPE proxy model checkpoint to act as our configurable `proxy_model_address`!
        proxy_ckpt_dir = Path(tmpdir) / "bpe_proxy_ckpt"
        proxy_ckpt_dir.mkdir(parents=True)
        proxy_cfg = GPTBaseConfig(**_make_tiny_gpt_config_dict(vocab_sz, bos_id, bos_id, pad_id))
        proxy_model = GPTBaseForCausalLM(proxy_cfg).eval()
        tok.save_pretrained(str(proxy_ckpt_dir))
        LLMAdapter_HF(proxy_model).save_pretrained(str(proxy_ckpt_dir))

        # Build offline semantic cluster + proxy-calibrated index (4 web + 2 math = 6 arms)
        index_dir = Path(tmpdir) / "cluster_index"
        scorer = build_proxy_scorer(str(proxy_ckpt_dir), proxy_eval_mode="online_paired_probe", device="cpu")
        meta = build_clustered_megatron_index(
            prefixes=[web_prefix, math_prefix],
            shard_weights=[0.70, 0.30],
            source_tokenizer_name=src_tok_path,
            output_dir=index_dir,
            total_clusters=6,
            clusters_per_shard=[4, 2],
            sample_docs_per_cluster=16,
            proxy_docs_per_cluster=8,
            embedder_model_name="hashed_384d",
            proxy_scorer=lambda docs: scorer.score_texts(docs).to_dict(),
            proxy_model_address=str(proxy_ckpt_dir),
        )
        assert meta.total_clusters == 6
        assert all(c.ref_nats_per_byte is not None for c in meta.clusters)

        # Part A: `MegatronDataset` + `online_paired_probe` (`proxy_probe_stride=2`)
        seq_len = 24
        gpt_train_dict = {
            "datasets": [
                {
                    "class_name": "MegatronDataset",
                    "data_name": "Megatron",
                    "data_sampling_ratio": 1,
                    "class_args": {
                        "eval_steps": 2,
                        "data_cache_path": os.path.join(tmpdir, "gpt_cache"),
                        "data_path": [0.70, web_prefix, 0.30, math_prefix],
                        "split": "80,10,10",
                        "sequence_length": seq_len,
                        "num_workers": 0,
                    },
                }
            ],
            "tokenizer_args": {"tokenizer_name": src_tok_path},
            "model_args": {"pretrained_config": _make_tiny_gpt_config_dict(vocab_sz, bos_id, bos_id, pad_id)},
            "tuning_args": {"tuning_method": "pretraining"},
            "save_args": {"save_path": os.path.join(tmpdir, "ckpt_gpt"), "save_interval": 10},
            "optimizer_args": {
                "class_name": "TorchAdamW",
                "param_groups": "configs/param-groups/normal.yml",
                "class_args": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8},
            },
            "training_parameters": {
                "num_training_steps": 8,
                "eval_interval": 4,
                "eval_during_training": True,
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 1,
            },
        }
        args_gpt = TrainingArgs(**gpt_train_dict)
        args_gpt.training_parameters.reset_training_parameters(data_loading_world_size=1)

        wrapper_gpt = ModelWrapperForPretraining(
            model_name=None,
            pretrained_config=args_gpt.model_args.pretrained_config,
            dtype=torch.float32,
            efficient_initialization=False,
            use_padding_free_transformer=False,
            sequence_length=seq_len,
            micro_batch_size=2,
            sequence_parallel=False,
            num_pipeline_stages=1,
            pipeline_stage_id=0,
            tokenizer_name=src_tok_path,
            keep_in_fp32=True,
        )
        mc_gpt = ModelContainer([wrapper_gpt])

        cp_online = ClusteredProxyZPDConfig(
            enabled=True,
            cluster_index_dir=str(index_dir),
            total_clusters=6,
            clusters_per_shard=[4, 2],
            proxy_model_address=str(proxy_ckpt_dir),
            proxy_eval_mode="online_paired_probe",
            proxy_probe_stride=2,
            offload_proxy_to_cpu=True,
            probe_interval=2,
            probe_steps=1,
        )

        with clustered_proxy_zpd_context(cp_online):
            train_dl, val_dls, test_dls = lm_data.get_pretraining_dataloaders(args_gpt, wrapper_gpt.tokenizer, consumed_samples=0)
            ctrl = train_dl.zpd_lp_controller
            assert ctrl.num_arms == 6
            assert math.isclose(sum(ctrl.weights_shm.tolist()), 1.0, rel_tol=1e-6)

            # Probe 0 -> runs online proxy (`online_proxy_ran == 1.0`)
            m0 = ctrl.probe_and_update(model_container=mc_gpt, global_step=0)
            assert m0["online_proxy_ran"] == 1.0

            opt = torch.optim.AdamW(wrapper_gpt.parameters(), lr=3e-3)
            wrapper_gpt.train()
            for _ in range(2):
                opt.zero_grad()
                batch = get_next_batch(train_dl)
                assert "arm_id" in batch and batch["text"].shape == (2, seq_len + 1)
                out = wrapper_gpt(batch, lm_loss_multiplier=1.0 / (2 * seq_len))
                out["loss"].backward()
                opt.step()

            # Probe 1 -> skips online proxy (`proxy_probe_stride=2` -> `online_proxy_ran == 0.0`)
            m1 = ctrl.probe_and_update(model_container=mc_gpt, global_step=2)
            assert m1["online_proxy_ran"] == 0.0
            assert np.allclose(ctrl.weights_shm.numpy(), ctrl.scheduler.get_weights())

            # Probe 2 -> runs online proxy again (`online_proxy_ran == 1.0`)
            m2 = ctrl.probe_and_update(model_container=mc_gpt, global_step=4)
            assert m2["online_proxy_ran"] == 1.0
            assert len(val_dls) == 1 and val_dls[0] is not None
            assert len(test_dls) == 1 and test_dls[0] is not None

        # Part B: `RetokenizedMegatronDataset(compact4k)` guided by the BPE-calibrated 6-cluster index!
        if is_granite:
            c4k_train_dict = {
                "datasets": [
                    {
                        "class_name": "RetokenizedMegatronDataset",
                        "data_name": "Retok_compact4k",
                        "data_sampling_ratio": 1,
                        "class_args": {
                            "data_prefix": [0.70, web_prefix, 0.30, math_prefix],
                            "source_tokenizer_name": src_tok_path,
                            "target_mode": "compact4k",
                            "split": "80,10,10",
                            "sequence_length": seq_len,
                            "eval_steps": 2,
                            "num_workers": 0,
                            "compact_vocab_json": str(REPO_ROOT / "tokenizers/compact4k/compact4k_vocab.json"),
                        },
                    }
                ],
                "tokenizer_args": {"tokenizer_name": str(REPO_ROOT / "tokenizers/compact4k")},
                "model_args": {
                    "pretrained_config": {
                        "model_type": "learned_tokenizer",
                        "vocab_size": 4096,
                        "d_local": 32,
                        "hidden_size": 64,
                        "num_layers": 2,
                        "max_position_embeddings": 64,
                        "normalization_function": "rmsnorm",
                        "layer_norm_epsilon": 1.0e-5,
                        "position_embedding_type": "rope",
                        "rope_theta": 10000,
                        "rope_scaling": None,
                        "rope_dim": 16,
                        "m_emb": None,
                        "m_width": None,
                        "m_residual": None,
                        "initializer_range": 0.02,
                        "init_method": "normal",
                        "embedding_init_method": "normal",
                        "use_depth_scaled_init": True,
                        "tie_word_embeddings": True,
                        "bos_token_id": 4095,
                        "eos_token_id": 4095,
                        "pad_token_id": 4095,
                        "strides": [1],
                        "block_type": "conv",
                        "enc_pre_layers": 2,
                        "dec_post_layers": 1,
                        "res_kernel_size": 5,
                        "bytes_per_token": 3.326,
                        "sequence_mixer_blocks": [
                            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                        ],
                        "mlp_blocks": [
                            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                        ],
                    }
                },
                "tuning_args": {"tuning_method": "pretraining"},
                "save_args": {"save_path": os.path.join(tmpdir, "ckpt_c4k"), "save_interval": 10},
                "optimizer_args": {
                    "class_name": "TorchAdamW",
                    "param_groups": "configs/param-groups/normal.yml",
                    "class_args": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8},
                },
                "training_parameters": {
                    "num_training_steps": 6,
                    "eval_interval": 4,
                    "eval_during_training": True,
                    "micro_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                },
            }
            args_c4k = TrainingArgs(**c4k_train_dict)
            args_c4k.training_parameters.reset_training_parameters(data_loading_world_size=1)
            wrapper_c4k = ModelWrapperForPretraining(
                model_name=None,
                pretrained_config=args_c4k.model_args.pretrained_config,
                dtype=torch.float32,
                efficient_initialization=False,
                use_padding_free_transformer=False,
                sequence_length=seq_len,
                micro_batch_size=2,
                sequence_parallel=False,
                num_pipeline_stages=1,
                pipeline_stage_id=0,
                tokenizer_name=args_c4k.tokenizer_args.tokenizer_name,
                keep_in_fp32=True,
            )
            mc_c4k = ModelContainer([wrapper_c4k])
            cp_cached = ClusteredProxyZPDConfig(
                enabled=True,
                cluster_index_dir=str(index_dir),
                total_clusters=6,
                clusters_per_shard=[4, 2],
                proxy_model_address=str(index_dir / "cluster64_proxy_meta.json"),
                proxy_eval_mode="cached_cluster_floors",
                probe_interval=2,
                probe_steps=1,
            )
            with clustered_proxy_zpd_context(cp_cached):
                c4k_dl, c4k_val, _ = lm_data.get_pretraining_dataloaders(args_c4k, wrapper_c4k.tokenizer, consumed_samples=0)
                c4k_ctrl = c4k_dl.zpd_lp_controller
                mc0 = c4k_ctrl.probe_and_update(model_container=mc_c4k, global_step=0)
                assert mc0["online_proxy_ran"] == 0.0
                assert mc0["macro_student_npb"] > 0.1
                b_c4k = get_next_batch(c4k_dl)
                assert b_c4k["text"].shape == (2, seq_len + 1)
                assert len(c4k_val) == 1 and c4k_val[0] is not None


def test_offline_build_64cluster_index_cli_and_cached_bge_small() -> None:
    """Verify `scripts/build_64cluster_index.py` CLI end-to-end and cached `BAAI/bge-small-en-v1.5` embedding."""
    import subprocess

    bge_cache = Path("/proj/dmfexp/nima/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5")
    embedder_name = "BAAI/bge-small-en-v1.5" if bge_cache.exists() else "hashed_384d"

    if bge_cache.exists():
        bge = BgeSmallSemanticEmbedder(model_name="BAAI/bge-small-en-v1.5", device="cpu")
        vecs = bge.encode_texts(["Quantum electrodynamics Feynman diagrams.", "Python def main(): return 0"])
        assert vecs.shape == (2, 384)
        assert float(vecs[0] @ vecs[1]) < 0.85, "Distinct semantic domains should have distinct BGE embeddings"

    src_tok_path = _resolve_test_source_tokenizer()
    tok = AutoTokenizer.from_pretrained(src_tok_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        s_a = os.path.join(tmpdir, "web_a")
        s_b = os.path.join(tmpdir, "math_b")
        _build_topical_megatron_shard(
            s_a,
            tok,
            topic_templates=[
                "Photosynthesis plant biology chlorophyll sunlight oxygen.",
                " Macroeconomics inflation interest rates central bank monetary policy.",
            ],
            docs_per_topic=12,
            seed=10,
        )
        _build_topical_megatron_shard(
            s_b,
            tok,
            topic_templates=[
                "Integral calculus fundamental theorem derivative antiderivative.",
                "class BinaryTree:\n    def __init__(self, val):\n        self.val = val",
            ],
            docs_per_topic=12,
            seed=11,
        )
        out_idx = os.path.join(tmpdir, "cli_index")
        cmd = [
            sys.executable,
            str(AUTO_CURR_DIR / "scripts" / "build_64cluster_index.py"),
            "--data-path",
            "0.6",
            s_a,
            "0.4",
            s_b,
            "--source-tokenizer",
            src_tok_path,
            "--output-dir",
            out_idx,
            "--total-clusters",
            "4",
            "--clusters-per-shard",
            "2,2",
            "--embedder-model",
            embedder_name,
            "--proxy-model-address",
            "none",
            "--device",
            "cpu",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "[DONE]" in res.stdout
        assert (Path(out_idx) / "cluster64_proxy_meta.json").exists()
        assert (Path(out_idx) / "cluster64_router_and_centroids.npz").exists()


def test_clustered_proxy_task_crosstalk_unifies_within_shard_quality_and_cross_task_shift() -> None:
    """Verify `enable_task_crosstalk=True` in `ClusteredProxyZPDScheduler` preserves within-shard
    `quality_mult` anti-junk suppression while dynamically shifting macro budget across Web, MegaMath, and FineMath.
    """
    arms = [
        "web-nemotron-cc-hq-p2_0:c00_stem",
        "web-nemotron-cc-hq-p2_0:c01_noisy_forum",
        "web-nemotron-cc-hq-p2_1:c00_encyclopedia",
        "web-nemotron-cc-hq-p2_1:c01_ads_boilerplate",
        "megamath-web-pro_0:c00_algebra",
        "megamath-web-pro_0:c01_olympiad",
        "finemath-3plus-rewritten_0:c00_grade_math",
        "finemath-3plus-rewritten_0:c01_calculus",
    ]
    shards = [
        "web-nemotron-cc-hq-p2_0",
        "web-nemotron-cc-hq-p2_0",
        "web-nemotron-cc-hq-p2_1",
        "web-nemotron-cc-hq-p2_1",
        "megamath-web-pro_0",
        "megamath-web-pro_0",
        "finemath-3plus-rewritten_0",
        "finemath-3plus-rewritten_0",
    ]
    priors = [0.175, 0.175, 0.175, 0.175, 0.075, 0.075, 0.075, 0.075]
    # Proxy `nats/byte` floors: noisy web clusters have ~0.78 nats/B vs ~0.42 clean web; math has ~0.34 nats/B
    proxy_floors = [0.42, 0.78, 0.43, 0.77, 0.34, 0.37, 0.33, 0.36]

    cfg = ClusteredProxyZPDConfig(
        preserve_shard_macro_budget=False,
        enable_task_crosstalk=True,
        canonicalize_shard_macro_groups=True,
        crosstalk_temperature=0.38,
        crosstalk_exploration_floor=0.20,
        max_macro_weight_mult=2.0,
    )
    sched = ClusteredProxyZPDScheduler(
        arm_names=arms,
        base_priors=priors,
        cfg=cfg,
        shard_names=shards,
        initial_proxy_npb=proxy_floors,
    )
    assert list(sched._group_to_indices.keys()) == [
        "web-nemotron-cc-hq-p2",
        "megamath-web-pro",
        "finemath-3plus-rewritten",
    ]

    # Simulate math entering ZPD with strong reducible excess-loss drop while noisy web has near-zero excess gap
    sched.update(step=0, arm_losses=[0.85, 0.80, 0.86, 0.79, 0.95, 1.25, 0.82, 0.96])
    sched.update(step=250, arm_losses=[0.82, 0.80, 0.83, 0.79, 0.72, 1.05, 0.62, 0.74])
    w = sched.update(step=500, arm_losses=[0.81, 0.80, 0.82, 0.79, 0.60, 0.88, 0.52, 0.63])

    # Within Web: clean STEM/encyclopedia clusters MUST beat noisy forum/ads clusters by > 2x
    assert w[0] > 2.0 * w[1] and w[2] > 2.0 * w[3]
    # Across Tasks: MegaMath + FineMath macro share MUST expand meaningfully above static 0.30
    mw = sched.get_macro_group_weights()
    assert math.isclose(sum(mw.values()), 1.0, rel_tol=1e-9)
    assert (mw["megamath-web-pro"] + mw["finemath-3plus-rewritten"]) > 0.42
    assert mw["web-nemotron-cc-hq-p2"] >= 0.20 * 0.70 - 1e-9

    # Also verify CLI `--enable-task-crosstalk` and `ac_350M_bpe_cl100k_clustered64_crosstalk.yml` parse cleanly
    clean_cfg, cp_cfg = parse_entrypoint_args(
        [
            "--config",
            str(AUTO_CURR_DIR / "configs" / "ac_350M_bpe_cl100k_clustered64_crosstalk.yml"),
            "--enable-task-crosstalk",
        ]
    )
    assert cp_cfg.enable_task_crosstalk is True
    parsed_train = TrainingArgs(**clean_cfg)
    assert parsed_train.zpd_lp_args.enabled is False

    # Verify legacy half-chunked `[u, g]` SwiGLU checkpoint conversion in `LocalModelProxyScorer`
    legacy_ckpt = Path("/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_bpe_cl100k/unsharded_step61070")
    if legacy_ckpt.exists():
        scorer = LocalModelProxyScorer.from_pretrained(
            str(legacy_ckpt),
            device="cpu",
            offload_to_cpu=False,
            max_seq_len=128,
            batch_size=1,
            source_tokenizer_name=_resolve_test_source_tokenizer(),
        )
        res = scorer.score_texts(
            ["In mathematics, the Pythagorean theorem relates the three sides of a right triangle: a^2 + b^2 = c^2."]
        )
        assert res.bpb < 1.8, f"Expected trained 32B proxy bpb < 1.8 after SwiGLU [u,g]->[g,u] interleave, got {res.bpb:.3f}"


def test_cos_strata_64cluster_semantic_router_both_native_and_standalone(monkeypatch) -> None:
    """Verify COS-streaming `strata` (`FSDPDataset` + `COSParquetHandler` + `LME_COS_STREAM=1` + zero-placeholder
    `meta/counts.csv`) works end-to-end with 64-cluster semantic routing + proxy `nats/byte` floors + 2-level
    Task Cross-Talk across BOTH:
      1) `build_clustered_cos_ibm_index` (offline/auto index builder over COS streams),
      2) Native `lm_engine` (`get_pretraining_dataloaders` with `zpd_lp_args.cluster_index_dir` + `excess_nll`),
      3) Standalone `clustered_proxy_zpd` (`get_clustered_proxy_zpd_dataloaders` + `ClusteredProxyZPDController`),
      4) `ac_350M_bpe_cl100k_cos_clustered64_crosstalk.yml` config validation.
    """
    import csv
    from unittest.mock import patch
    import pandas as pd
    import pyarrow.fs as pafs
    from lm_engine.training.data.pretraining import get_pretraining_dataloaders
    from clustered_proxy_zpd import build_clustered_cos_ibm_index, get_clustered_proxy_zpd_dataloaders

    # 1. Validate COS 350M YAML config parses cleanly
    cos_yml = AUTO_CURR_DIR / "configs" / "ac_350M_bpe_cl100k_cos_clustered64_crosstalk.yml"
    clean_cos_dict, cp_cos_cfg = parse_entrypoint_args(["--config", str(cos_yml)])
    parsed_cos_train = TrainingArgs(**clean_cos_dict)
    assert cp_cos_cfg.enabled is True
    assert cp_cos_cfg.enable_task_crosstalk is True
    assert parsed_cos_train.datasets[0].class_name == "FSDPDataset"

    src_tok_path = _resolve_test_source_tokenizer()
    is_granite = "granite" in src_tok_path
    tok = AutoTokenizer.from_pretrained(src_tok_path)
    vocab_sz = 100352 if is_granite else 256
    eos_id = 100257 if is_granite else 0
    pad_id = 100256 if is_granite else 0

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_rank(0),
    ):
        tmp_path = Path(tmpdir)
        cos_store = tmp_path / "cos_s3"
        bucket = "vela-bucket"
        cos_root = "strata-mix"
        corpora_docs = {
            "web_0": (
                ["Thermodynamics entropy Carnot heat engine physics lecture notes. " * 6 for _ in range(20)]
                + ["Medieval gothic architecture cathedral stone masonry history. " * 6 for _ in range(20)]
                + ["ERROR 502 server gateway hash 99182301 broken noisy scrape! " * 6 for _ in range(20)]
            ),
            "web_1": (
                ["Molecular biology DNA transcription ribosome protein synthesis. " * 6 for _ in range(20)]
                + ["Macroeconomics inflation central bank interest rate monetary policy. " * 6 for _ in range(20)]
                + ["404 undefined null trace stack dump corrupted forum spam! " * 6 for _ in range(20)]
            ),
            "megamath": (
                ["Theorem: Let G be a finite group and H a normal subgroup of G. " * 6 for _ in range(25)]
                + ["Lemma: Every compact metric space is complete and totally bounded. " * 6 for _ in range(25)]
            ),
            "finemath": (
                ["Step 1: Add 4 to both sides of 2x - 4 = 10 to obtain 2x = 14, so x = 7. " * 6 for _ in range(25)]
                + ["Compute the area of a triangle with base 8 cm and height 5 cm: A = 20 cm^2. " * 6 for _ in range(25)]
            ),
        }

        # Zero-placeholder PVC manifest dir (`meta/counts.csv` + empty subdirs; 0 parquet files on PVC!)
        pvc_dir = tmp_path / "pvc_manifest"
        (pvc_dir / "meta").mkdir(parents=True)
        rows_csv = []
        for cname, docs in corpora_docs.items():
            (pvc_dir / cname).mkdir(parents=True, exist_ok=True)
            out_pq = cos_store / bucket / cos_root / cname / "part_000.parquet"
            out_pq.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"contents": docs}).to_parquet(out_pq, index=False)
            rows_csv.append(
                {
                    "dataset/filename": f"/cos/{cname}/part_000.parquet",
                    "documents": len(docs),
                    "tokens": len(docs) * 64,
                    "size": out_pq.stat().st_size,
                }
            )
        with open(pvc_dir / "meta" / "counts.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["dataset/filename", "documents", "tokens", "size"])
            writer.writeheader()
            writer.writerows(rows_csv)

        local_s3_fs = pafs.SubTreeFileSystem(str(cos_store), pafs.LocalFileSystem())
        monkeypatch.setenv("LME_COS_STREAM", "1")
        monkeypatch.setenv("LME_PRELOAD_BUFFER", "16")

        # Save a tiny unsharded proxy checkpoint to score `ref_nats_per_byte` floors
        proxy_ckpt_dir = tmp_path / "proxy_ckpt"
        proxy_ckpt_dir.mkdir(parents=True)
        proxy_cfg = GPTBaseConfig(**_make_tiny_gpt_config_dict(vocab_sz, eos_id, eos_id, pad_id))
        proxy_model = GPTBaseForCausalLM(proxy_cfg).eval()
        tok.save_pretrained(str(proxy_ckpt_dir))
        LLMAdapter_HF(proxy_model).save_pretrained(str(proxy_ckpt_dir))
        scorer = build_proxy_scorer(str(proxy_ckpt_dir), proxy_eval_mode="online_paired_probe", device="cpu")

        seq_len = 24
        cos_class_args = {
            "dataset_path": str(pvc_dir),
            "datasets": ["web_0", "web_1", "megamath", "finemath"],
            "weights": [0.35, 0.35, 0.15, 0.15],
            "sequence_length": seq_len,
            "file_type": "hf_parquet",
            "col_name": "contents",
            "cos_stream": True,
            "cos_bucket": bucket,
            "cos_root": cos_root,
            "cos_cache_dir": str(tmp_path / "cos_cache"),
            "cos_keep": 2,
            "bos_token": -1,
            "eos_token": eos_id,
            "drop_tokens": "",
            "logical_shards": 4,
            "num_workers": 0,
            "enable_checkpoint": False,
            "checkpoint_model_weights_only": True,
            "checkpoint_folder": str(tmp_path / "dl_ckp"),
        }

        index_dir = tmp_path / "cos_cluster_index"
        with patch("lm_engine.training.data.ibm.COSParquetHandler._s3", return_value=local_s3_fs):
            # A) Build heterogeneous `[3, 3, 2, 2] = 10`-cluster index directly from COS stream
            meta = build_clustered_cos_ibm_index(
                dataset_class_args=cos_class_args,
                source_tokenizer_name=src_tok_path,
                output_dir=index_dir,
                tokenizer=tok,
                total_clusters=10,
                clusters_per_shard=[3, 3, 2, 2],
                sample_docs_per_cluster=12,
                proxy_docs_per_cluster=6,
                embedder_model_name="hashed_384d",
                proxy_scorer=lambda docs: scorer.score_texts(docs).to_dict(),
                proxy_model_address=str(proxy_ckpt_dir),
            )
            assert meta.total_clusters == 10
            assert all(c.ref_nats_per_byte is not None for c in meta.clusters)
            # Zero `.uint8` memmap files written for COS streaming!
            assert not list(index_dir.glob("*.uint8"))

            base_train_dict = {
                "datasets": [
                    {
                        "class_name": "FSDPDataset",
                        "data_name": "cos_strata",
                        "data_sampling_ratio": 1,
                        "class_args": cos_class_args,
                    }
                ],
                "tokenizer_args": {"tokenizer_name": src_tok_path},
                "model_args": {"pretrained_config": _make_tiny_gpt_config_dict(vocab_sz, eos_id, eos_id, pad_id)},
                "tuning_args": {"tuning_method": "pretraining"},
                "save_args": {"save_path": str(tmp_path / "save_cos"), "save_interval": 10},
                "optimizer_args": {
                    "class_name": "TorchAdamW",
                    "param_groups": "configs/param-groups/normal.yml",
                    "class_args": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8},
                },
                "training_parameters": {
                    "num_training_steps": 8,
                    "eval_interval": 8,
                    "eval_during_training": False,
                    "micro_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                },
            }

            wrapper = ModelWrapperForPretraining(
                model_name=None,
                pretrained_config=TrainingArgs(**base_train_dict).model_args.pretrained_config,
                dtype=torch.float32,
                efficient_initialization=False,
                use_padding_free_transformer=False,
                sequence_length=seq_len,
                micro_batch_size=2,
                sequence_parallel=False,
                num_pipeline_stages=1,
                pipeline_stage_id=0,
                tokenizer_name=src_tok_path,
                keep_in_fp32=True,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            wrapper = wrapper.to(device)
            mc = ModelContainer([wrapper])

            # B) Native `lm_engine` (`zpd_lp_args.cluster_index_dir` + `enable_task_crosstalk=True`)
            native_dict = dict(base_train_dict)
            native_dict["zpd_lp_args"] = {
                "enabled": True,
                "cluster_index_dir": str(index_dir),
                "apply_cluster_quality_mult": True,
                "use_cluster_ref_floors": True,
                "probe_interval": 2,
                "probe_steps": 1,
                "enable_task_crosstalk": True,
            }
            args_native = TrainingArgs(**native_dict)
            args_native.training_parameters.reset_training_parameters(data_loading_world_size=1)

            dl_native, _, _ = get_pretraining_dataloaders(args_native, wrapper.tokenizer, consumed_samples=0)
            ctrl_native = getattr(dl_native, "zpd_lp_controller", None)
            assert ctrl_native is not None
            assert ctrl_native.num_arms == 10
            assert ctrl_native.scheduler.cfg.zpd_mode == "excess_nll"
            assert ctrl_native.scheduler.cfg.arm_ref_losses is not None and len(ctrl_native.scheduler.cfg.arm_ref_losses) == 10
            assert list(ctrl_native.scheduler._group_to_indices.keys()) == ["web", "megamath", "finemath"]

            b0 = next(dl_native).to(device)
            wrapper(b0, lm_loss_multiplier=1.0 / float(2 * seq_len))["loss"].backward()
            ctrl_native.probe_and_update(mc, global_step=0)
            m_nat = ctrl_native.probe_and_update(mc, global_step=2)
            assert "macro_group_weight/web" in m_nat
            assert math.isclose(sum(ctrl_native.weights_shm.tolist()), 1.0, rel_tol=1e-6)
            assert tuple(next(dl_native).shape) == (2, seq_len + 1)

            # C) Standalone `clustered_proxy_zpd` (`get_clustered_proxy_zpd_dataloaders` + `ClusteredProxyZPDController`)
            args_sa = TrainingArgs(**base_train_dict)
            args_sa.training_parameters.reset_training_parameters(data_loading_world_size=1)
            cp_sa = ClusteredProxyZPDConfig(
                enabled=True,
                cluster_index_dir=str(index_dir),
                total_clusters=10,
                clusters_per_shard=[3, 3, 2, 2],
                proxy_model_address=str(proxy_ckpt_dir),
                proxy_eval_mode="online_paired_probe",
                proxy_probe_stride=1,
                probe_interval=2,
                probe_steps=1,
                preserve_shard_macro_budget=False,
                enable_task_crosstalk=True,
            )
            dl_sa, _, _ = get_clustered_proxy_zpd_dataloaders(
                args=args_sa,
                tokenizer=wrapper.tokenizer,
                consumed_samples=0,
                cp_cfg=cp_sa,
            )
            ctrl_sa = getattr(dl_sa, "zpd_lp_controller", None)
            assert ctrl_sa is not None
            assert ctrl_sa.num_arms == 10
            assert list(ctrl_sa.scheduler._group_to_indices.keys()) == ["web", "megamath", "finemath"]

            ctrl_sa.probe_and_update(mc, global_step=0)
            m_sa = ctrl_sa.probe_and_update(mc, global_step=2)
            assert "macro_student_npb" in m_sa
            assert "macro_group_weight/web" in m_sa
            assert math.isclose(sum(ctrl_sa.weights_shm.tolist()), 1.0, rel_tol=1e-6)
            assert tuple(next(dl_sa).shape) == (2, seq_len + 1)




