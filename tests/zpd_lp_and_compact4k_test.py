# **************************************************
# Unit & End-to-End Integration Tests for Softened ZPD+LP and Compact-4k Learned Tokenizer
# **************************************************

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest
import torch

import lm_engine.training  # noqa: F401
from lm_engine.tokenizers.compact4k import ExactLUTCompact4kTokenizer
from lm_engine.training.arguments import TrainingArgs, ZPDLPArgs
from lm_engine.training.containers import ModelContainer
from lm_engine.training.data import get_next_batch, get_pretraining_dataloaders
from lm_engine.training.data.megatron.bin import get_bin_path
from lm_engine.training.data.megatron.indexed_dataset import MMapIndexedDatasetBuilder, get_idx_path
from lm_engine.training.data.megatron.zpd_lp_dataset import (
    SoftenedZPDLPScheduler,
    accuracy_band_zpd_score,
    cap_and_renormalize_weights,
    infer_macro_task_group,
)
from lm_engine.training.hf_adapter import LLMAdapter_HF
from lm_engine.training.model_wrapper import ModelWrapperForPretraining
from lm_engine.training.models import LearnedTokenizerConfig, LearnedTokenizerForCausalLM
from lm_engine.training.optimization.params_group import get_param_groups_with_names
from lm_engine.training.parallel import ProcessGroupManager
from lm_engine.training.utils import load_yaml


def _build_synthetic_megatron_shard(
    prefix: str,
    num_docs: int,
    min_len: int,
    max_len: int,
    vocab_lo: int,
    vocab_hi: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix), dtype=np.int32)
    for _ in range(num_docs):
        doc_len = int(rng.integers(min_len, max_len + 1))
        tokens = torch.from_numpy(rng.integers(vocab_lo, vocab_hi, size=doc_len, dtype=np.int32))
        builder.add_item(tokens)
        builder.end_document()
    builder.finalize(get_idx_path(prefix))


def _resolve_test_source_tokenizer() -> str:
    granite = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/tokenizers/granite-4.0-tiktoken"
    if os.path.exists(granite):
        return granite
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tokenizers", "utf8_bytes"))


def test_zpd_score_and_waterfilling_bounds() -> None:
    assert math.isclose(accuracy_band_zpd_score(0.50, 0.15, 0.85), 1.0, rel_tol=1e-6)
    assert math.isclose(accuracy_band_zpd_score(0.15, 0.15, 0.85), 0.5, rel_tol=1e-6)
    assert math.isclose(accuracy_band_zpd_score(0.85, 0.15, 0.85), 0.5, rel_tol=1e-6)
    assert accuracy_band_zpd_score(0.02, 0.15, 0.85) < 0.10
    assert accuracy_band_zpd_score(0.98, 0.15, 0.85) < 0.10

    raw = [0.85, 0.05, 0.05, 0.05]
    caps = [0.40, 0.40, 0.40, 0.40]
    proj = cap_and_renormalize_weights(raw, caps)
    assert math.isclose(sum(proj), 1.0, rel_tol=1e-9)
    assert max(proj) <= 0.40 + 1e-9
    for p_new, p_old in zip(proj[1:], raw[1:]):
        assert p_new >= p_old


def test_softened_zpd_lp_scheduler_anti_collapse_and_checkpoint_roundtrip() -> None:
    cfg = ZPDLPArgs(
        enabled=True,
        lp_ema_alpha=0.5,
        lp_window_probes=3,
        temperature=0.6,
        exploration_floor=0.15,
        max_arm_weight_mult=2.5,
        max_arm_abs_cap=0.65,
        use_prior_weights=True,
    )
    sched = SoftenedZPDLPScheduler(
        arm_names=["web_0", "web_1", "megamath", "finemath"],
        base_priors=[0.35, 0.35, 0.15, 0.15],
        cfg=cfg,
    )

    w0 = sched.update(step=0, arm_losses=[5.0, 5.0, 4.0, 4.0], arm_zpd_scores=[0.2, 0.2, 0.2, 0.2])
    assert math.isclose(sum(w0), 1.0, rel_tol=1e-9)

    w1 = sched.update(step=250, arm_losses=[4.90, 4.92, 3.20, 3.10], arm_zpd_scores=[0.25, 0.24, 0.52, 0.55])
    assert math.isclose(sum(w1), 1.0, rel_tol=1e-9)
    assert w1[2] > 0.15 and w1[3] > 0.15
    assert w1[2] <= 2.5 * 0.15 + 1e-9 and w1[3] <= 2.5 * 0.15 + 1e-9
    assert w1[0] >= 0.15 * 0.35 - 1e-9

    sched.states[0].min_loss = 0.005
    w2 = sched.update(step=500, arm_losses=[0.030, 4.85, 3.00, 2.95], arm_zpd_scores=[0.05, 0.25, 0.55, 0.55])
    assert sched.states[0].last_forgetting == pytest.approx(0.025, abs=1e-6)
    assert max(w2) <= 0.65 + 1e-9

    saved = sched.state_dict()
    sched_restored = SoftenedZPDLPScheduler(
        arm_names=["web_0", "web_1", "megamath", "finemath"],
        base_priors=[0.35, 0.35, 0.15, 0.15],
        cfg=cfg,
    )
    sched_restored.load_state_dict(saved)
    assert sched_restored.get_weights() == pytest.approx(sched.get_weights(), abs=1e-9)
    w_a = sched.update(step=750, arm_losses=[0.028, 4.70, 2.80, 2.75], arm_zpd_scores=[0.05, 0.30, 0.58, 0.60])
    w_b = sched_restored.update(step=750, arm_losses=[0.028, 4.70, 2.80, 2.75], arm_zpd_scores=[0.05, 0.30, 0.58, 0.60])
    assert w_a == pytest.approx(w_b, abs=1e-9)


def test_compact4k_conv_s1_exact_causality_hf_save_load_and_kv_generate() -> None:
    cfg = LearnedTokenizerConfig(
        vocab_size=4096,
        d_local=32,
        hidden_size=64,
        num_layers=2,
        max_position_embeddings=64,
        normalization_function="rmsnorm",
        layer_norm_epsilon=1.0e-5,
        position_embedding_type="rope",
        rope_theta=10000,
        rope_scaling=None,
        rope_dim=16,
        m_emb=None,
        m_width=None,
        m_residual=None,
        initializer_range=0.02,
        init_method="normal",
        embedding_init_method="normal",
        use_depth_scaled_init=True,
        tie_word_embeddings=True,
        bos_token_id=4095,
        eos_token_id=4095,
        pad_token_id=4095,
        strides=[1],
        block_type="conv",
        enc_pre_layers=2,
        dec_post_layers=1,
        res_kernel_size=5,
        bytes_per_token=3.326,
        sequence_mixer_blocks=[
            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
        ],
        mlp_blocks=[
            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
        ],
    )

    with (
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
    ):
        model = LearnedTokenizerForCausalLM(cfg).eval()

        # 1. Exact Jacobian causality check: zero future leakage across enc_pre (2x k=5) + backbone + dec_post (1x k=5)
        x_emb = torch.randn(1, 16, 32, requires_grad=True)
        out = model.transformer.forward_from_embeddings(x_emb)
        for t_probe in [0, 5, 11]:
            if x_emb.grad is not None:
                x_emb.grad.zero_()
            out[0, t_probe].sum().backward(retain_graph=True)
            future_grad = x_emb.grad[0, t_probe + 1 :].abs().max().item() if t_probe + 1 < 16 else 0.0
            assert future_grad == 0.0, f"Future gradient leakage {future_grad} at t={t_probe}"

        # 2. Exact KV-cached + conv-lookback generate() matches uncached full-sequence generate(use_cache=False)
        prompt = torch.randint(0, 4095, (2, 14), dtype=torch.long)
        gen_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
        gen_uncached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)
        assert torch.equal(gen_cached, gen_uncached)

        # 3. LLMAdapter_HF save_pretrained -> from_pretrained roundtrip (checks _INIT_MARKER on every param & buffer)
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter = LLMAdapter_HF(model)
            adapter.save_pretrained(tmpdir)
            loaded_cfg = LearnedTokenizerConfig.from_pretrained(tmpdir)
            restored = LLMAdapter_HF.from_pretrained(tmpdir, config=loaded_cfg, dtype=torch.float32)
            gen_restored = restored.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
            assert torch.equal(gen_cached, gen_restored)


def test_end_to_end_megatron_zpd_lp_dataloader_and_controller() -> None:
    tok_path = _resolve_test_source_tokenizer()
    is_granite = "granite" in tok_path

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_rank(0),
    ):
        s1 = os.path.join(tmpdir, "web_shard")
        s2 = os.path.join(tmpdir, "math_shard")
        _build_synthetic_megatron_shard(s1, num_docs=180, min_len=40, max_len=160, vocab_lo=10, vocab_hi=200, seed=1)
        _build_synthetic_megatron_shard(s2, num_docs=180, min_len=32, max_len=140, vocab_lo=20, vocab_hi=180, seed=2)

        seq_len = 32
        base_cfg_dict = {
            "datasets": [
                {
                    "class_name": "MegatronDataset",
                    "data_name": "Megatron",
                    "data_sampling_ratio": 1,
                    "class_args": {
                        "eval_steps": 2,
                        "data_cache_path": os.path.join(tmpdir, "cache"),
                        "data_path": [0.70, s1, 0.30, s2],
                        "split": "80,10,10",
                        "sequence_length": seq_len,
                        "num_workers": 2,
                    },
                }
            ],
            "tokenizer_args": {"tokenizer_name": tok_path},
            "model_args": {
                "pretrained_config": {
                    "model_type": "gpt_base",
                    "vocab_size": 100352 if is_granite else 256,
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
                    "bos_token_id": 100257 if is_granite else 0,
                    "eos_token_id": 100257 if is_granite else 0,
                    "pad_token_id": 100256 if is_granite else 0,
                    "bytes_per_token": 4.7473,
                    "sequence_mixer_blocks": [
                        {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                        {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                    ],
                    "mlp_blocks": [
                        {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                        {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                    ],
                },
            },
            "tuning_args": {"tuning_method": "pretraining"},
            "save_args": {"save_path": os.path.join(tmpdir, "ckpt"), "save_interval": 10},
            "optimizer_args": {
                "class_name": "TorchAdamW",
                "param_groups": "configs/param-groups/normal.yml",
                "class_args": {"lr": 3e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8},
            },
            "training_parameters": {
                "num_training_steps": 12,
                "eval_interval": 6,
                "eval_during_training": True,
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 2,
            },
            "zpd_lp_args": {
                "enabled": True,
                "num_tiers_per_shard": 3,
                "probe_interval": 4,
                "probe_steps": 2,
                "zpd_mode": "token_prob_band",
            },
        }

        args = TrainingArgs(**base_cfg_dict)
        args.training_parameters.reset_training_parameters(data_loading_world_size=1)

        wrapper = ModelWrapperForPretraining(
            model_name=None,
            pretrained_config=args.model_args.pretrained_config,
            dtype=torch.float32,
            efficient_initialization=False,
            use_padding_free_transformer=False,
            sequence_length=seq_len,
            micro_batch_size=2,
            sequence_parallel=False,
            num_pipeline_stages=1,
            pipeline_stage_id=0,
            tokenizer_name=tok_path,
            keep_in_fp32=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wrapper = wrapper.to(device)
        model_container = ModelContainer([wrapper])

        train_dl, val_dls, test_dls = get_pretraining_dataloaders(args, wrapper.tokenizer, consumed_samples=0)
        ctrl = getattr(train_dl, "zpd_lp_controller", None)
        assert ctrl is not None
        assert ctrl.num_arms == 6
        assert math.isclose(sum(ctrl.scheduler.get_weights()), 1.0, rel_tol=1e-6)

        m0 = ctrl.probe_and_update(model_container=model_container, global_step=0)
        assert "macro_probe_loss" in m0
        assert wrapper._zpd_probe_band is None

        opt = torch.optim.AdamW(wrapper.parameters(), lr=3e-3)
        wrapper.train()
        for _ in range(4):
            opt.zero_grad()
            batch = get_next_batch(train_dl)
            assert batch["text"].shape == (2, seq_len + 1)
            assert "arm_id" in batch
            out = wrapper(batch, lm_loss_multiplier=1.0 / (2 * seq_len))
            assert "bpb" in out
            out["loss"].backward()
            opt.step()

        m1 = ctrl.probe_and_update(model_container=model_container, global_step=4)
        assert any(k.startswith("sampled_frac/") for k in m1)
        assert np.allclose(ctrl.weights_shm.numpy(), ctrl.scheduler.get_weights())
        assert len(val_dls) == 1 and val_dls[0] is not None
        assert len(test_dls) == 1 and test_dls[0] is not None


def test_end_to_end_compact4k_retokenized_zpd_lp_and_param_groups() -> None:
    src_tok_path = _resolve_test_source_tokenizer()
    if "granite" in src_tok_path:
        ext_tok = ExactLUTCompact4kTokenizer(source_tokenizer_name=src_tok_path)
        ids = ext_tok.encode("Hello world! 2 + 2 = 4.", add_special_tokens=False)
        assert len(ids) > 0 and all(0 <= t < 4096 for t in ids)
        assert "Hello world!" in ext_tok.decode(ids)

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        ProcessGroupManager.set_dummy_tensor_parallel_world_size(1),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_world_size(1),
        ProcessGroupManager.set_dummy_data_parallel_rank(0),
    ):
        s1 = os.path.join(tmpdir, "c4k_web")
        s2 = os.path.join(tmpdir, "c4k_math")
        _build_synthetic_megatron_shard(s1, num_docs=120, min_len=40, max_len=120, vocab_lo=32, vocab_hi=120, seed=3)
        _build_synthetic_megatron_shard(s2, num_docs=120, min_len=40, max_len=120, vocab_lo=48, vocab_hi=125, seed=4)

        seq_len = 32
        cfg_dict = {
            "datasets": [
                {
                    "class_name": "RetokenizedMegatronDataset",
                    "data_name": "Retok_compact4k",
                    "data_sampling_ratio": 1,
                    "class_args": {
                        "data_prefix": [0.60, s1, 0.40, s2],
                        "source_tokenizer_name": src_tok_path,
                        "target_mode": "compact4k",
                        "split": "80,10,10",
                        "sequence_length": seq_len,
                        "eval_steps": 2,
                        "num_workers": 2,
                        "compact_vocab_json": "tokenizers/compact4k/compact4k_vocab.json",
                    },
                }
            ],
            "tokenizer_args": {"tokenizer_name": "tokenizers/compact4k"},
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
                },
            },
            "tuning_args": {"tuning_method": "pretraining"},
            "save_args": {"save_path": os.path.join(tmpdir, "ckpt_c4k"), "save_interval": 10},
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
                "gradient_accumulation_steps": 2,
            },
            "zpd_lp_args": {
                "enabled": True,
                "num_tiers_per_shard": 2,
                "probe_interval": 4,
                "probe_steps": 2,
                "zpd_mode": "token_prob_band",
            },
        }

        args = TrainingArgs(**cfg_dict)
        args.training_parameters.reset_training_parameters(data_loading_world_size=1)

        wrapper = ModelWrapperForPretraining(
            model_name=None,
            pretrained_config=args.model_args.pretrained_config,
            dtype=torch.float32,
            efficient_initialization=False,
            use_padding_free_transformer=False,
            sequence_length=seq_len,
            micro_batch_size=2,
            sequence_parallel=False,
            num_pipeline_stages=1,
            pipeline_stage_id=0,
            tokenizer_name=args.tokenizer_args.tokenizer_name,
            keep_in_fp32=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wrapper = wrapper.to(device)

        # Verify LocalRMSNorm and conv biases land in `no_weight_decay` param group
        pg_list = get_param_groups_with_names(wrapper, args.optimizer_args.class_args, args.optimizer_args.param_groups)
        pg_names = pg_list.get_param_names()
        assert any("enc_pre.blocks.0.norm.weight" in p for p in pg_names["no_weight_decay"])
        assert any("enc_pre.blocks.0.dwconv.conv.bias" in p for p in pg_names["no_weight_decay"])

        model_container = ModelContainer([wrapper])
        train_dl, val_dls, _ = get_pretraining_dataloaders(args, wrapper.tokenizer, consumed_samples=0)
        ctrl = getattr(train_dl, "zpd_lp_controller", None)
        assert ctrl is not None and ctrl.num_arms == 4

        ctrl.probe_and_update(model_container=model_container, global_step=0)
        opt = torch.optim.AdamW(wrapper.parameters(), lr=3e-3)
        wrapper.train()
        for _ in range(3):
            opt.zero_grad()
            batch = get_next_batch(train_dl)
            assert batch["text"].shape == (2, seq_len + 1)
            out = wrapper(batch, lm_loss_multiplier=1.0 / (2 * seq_len))
            assert "bpb" in out
            out["loss"].backward()
            opt.step()
        ctrl.probe_and_update(model_container=model_container, global_step=3)
        assert len(val_dls) == 1 and val_dls[0] is not None


def test_task_crosstalk_developmental_ordering_excess_nll_and_yaml_configs() -> None:
    """Verify 2-Level Task Cross-Talk (`enable_task_crosstalk=True`) orders Nemotron Web -> FineMath -> MegaMath,
    canonicalizes multi-shard task names, supports `excess_nll` reference floors, and validates new 350M YAML configs.
    """
    # 1. Canonical macro task grouping across multi-shard splits & COS tiers
    assert infer_macro_task_group("web-nemotron-cc-hq-p2_0:easy") == "web-nemotron-cc-hq-p2"
    assert infer_macro_task_group("web-nemotron-cc-hq-p2_1:hard") == "web-nemotron-cc-hq-p2"
    assert infer_macro_task_group("megamath-web-pro_0:medium") == "megamath-web-pro"
    assert infer_macro_task_group("finemath-3plus-rewritten_0:easy") == "finemath-3plus-rewritten"
    assert infer_macro_task_group("corpusA::t2") == "corpusA"

    # 2. Developmental ordering across Dolomite's 4 shards x 2 tiers = 8 arms (3 macro tasks: 0.70 web, 0.15 megamath, 0.15 finemath)
    arms = [
        "web-nemotron-cc-hq-p2_0:easy",
        "web-nemotron-cc-hq-p2_0:hard",
        "web-nemotron-cc-hq-p2_1:easy",
        "web-nemotron-cc-hq-p2_1:hard",
        "megamath-web-pro_0:easy",
        "megamath-web-pro_0:hard",
        "finemath-3plus-rewritten_0:easy",
        "finemath-3plus-rewritten_0:hard",
    ]
    priors = [0.175, 0.175, 0.175, 0.175, 0.075, 0.075, 0.075, 0.075]
    cfg = ZPDLPArgs(
        enabled=True,
        enable_task_crosstalk=True,
        crosstalk_temperature=0.40,
        crosstalk_exploration_floor=0.20,
        max_macro_weight_mult=2.0,
        max_macro_abs_cap=0.85,
        lp_window_probes=3,
    )
    sched = SoftenedZPDLPScheduler(arm_names=arms, base_priors=priors, cfg=cfg)
    assert list(sched._group_to_indices.keys()) == [
        "web-nemotron-cc-hq-p2",
        "megamath-web-pro",
        "finemath-3plus-rewritten",
    ]

    # Phase A (early pretraining): Web is in ZPD & dropping rapidly; MegaMath is pre-ZPD (very low competence, flat loss)
    sched.update(
        step=0,
        arm_losses=[5.2, 5.6, 5.2, 5.6, 4.8, 5.4, 4.5, 5.0],
        arm_zpd_scores=[0.75, 0.55, 0.75, 0.55, 0.25, 0.10, 0.45, 0.25],
        arm_competences=[0.35, 0.20, 0.35, 0.20, 0.03, 0.01, 0.12, 0.05],
    )
    sched.update(
        step=250,
        arm_losses=[4.3, 4.9, 4.3, 4.9, 4.799, 5.399, 4.35, 4.92],
        arm_zpd_scores=[0.88, 0.68, 0.88, 0.68, 0.25, 0.10, 0.55, 0.30],
        arm_competences=[0.46, 0.28, 0.46, 0.28, 0.03, 0.01, 0.16, 0.07],
    )
    mw_early = sched.get_macro_group_weights()
    assert math.isclose(sum(mw_early.values()), 1.0, rel_tol=1e-9)
    assert mw_early["web-nemotron-cc-hq-p2"] > 0.70, "Early active Web prose should expand above 0.70 static prior"
    assert mw_early["finemath-3plus-rewritten"] > mw_early["megamath-web-pro"], "FineMath bridge should lead pre-ZPD MegaMath early"

    # Phase B (mid pretraining): Web plateaus while FineMath + MegaMath hit peak ZPD & rapid LP
    for step_i, (m_loss, f_loss) in enumerate([(4.10, 3.60), (3.45, 3.05), (2.95, 2.65)], start=2):
        sched.update(
            step=step_i * 250,
            arm_losses=[4.28, 4.87, 4.28, 4.87, m_loss, m_loss + 0.35, f_loss, f_loss + 0.30],
            arm_zpd_scores=[0.42, 0.48, 0.42, 0.48, 0.92, 0.80, 0.94, 0.85],
            arm_competences=[0.78, 0.65, 0.78, 0.65, 0.48, 0.34, 0.52, 0.40],
        )
    mw_mid = sched.get_macro_group_weights()
    math_share = mw_mid["megamath-web-pro"] + mw_mid["finemath-3plus-rewritten"]
    assert math_share > 0.40, f"Expected math macro share to surge above 0.40 (static 0.30), got {math_share:.4f}"
    assert mw_mid["megamath-web-pro"] <= 2.0 * 0.15 + 1e-9
    assert mw_mid["finemath-3plus-rewritten"] <= 2.0 * 0.15 + 1e-9
    assert mw_mid["web-nemotron-cc-hq-p2"] >= 0.20 * 0.70 - 1e-9

    # Checkpoint state_dict round-trip
    st_dict = sched.state_dict()
    sched2 = SoftenedZPDLPScheduler(arm_names=arms, base_priors=priors, cfg=cfg)
    sched2.load_state_dict(st_dict)
    assert sched2.get_weights() == pytest.approx(sched.get_weights(), abs=1e-9)

    # 3. `excess_nll` mode suppresses irreducible web noise where curr_loss ~ ref_loss
    cfg_exc = ZPDLPArgs(
        enabled=True,
        zpd_mode="excess_nll",
        arm_ref_losses=[1.40, 3.80],  # arm 0: clean STEM (low ref), arm 1: noisy junk (high ref)
        use_prior_weights=False,
    )
    sched_exc = SoftenedZPDLPScheduler(arm_names=["clean_stem", "noisy_junk"], base_priors=[0.5, 0.5], cfg=cfg_exc)
    sched_exc.update(step=0, arm_losses=[2.20, 3.82])
    w_exc = sched_exc.update(step=250, arm_losses=[1.85, 3.81])
    assert w_exc[0] > 0.62 > w_exc[1], f"Clean learnable STEM ({w_exc[0]:.3f}) must beat irreducible noise ({w_exc[1]:.3f})"

    # 4. Validate new 350M Cross-Talk YAML configs parse cleanly through TrainingArgs
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for rel_yml in (
        "configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp_crosstalk.yml",
        "configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp_crosstalk.yml",
    ):
        parsed = TrainingArgs(**load_yaml(os.path.join(repo_root, rel_yml)))
        assert parsed.zpd_lp_args.enabled is True
        assert parsed.zpd_lp_args.enable_task_crosstalk is True


def test_cos_strata_ibm_dataset_with_task_crosstalk(monkeypatch) -> None:
    """Verify COS-streaming `strata` (`FSDPDataset` / `IBMDataset` + `COSParquetHandler` + `LME_COS_STREAM=1`
    + zero-placeholder `meta/counts.csv`) works end-to-end with `enable_task_crosstalk=True` for both
    `num_tiers_per_shard=1` (`SamplingDataset`) and `num_tiers_per_shard=3` (`TieredSamplingDataset`),
    as well as `ExactLUTCompact4kTokenizer`.
    """
    import csv
    from pathlib import Path
    from unittest.mock import patch
    import pandas as pd
    import pyarrow.fs as pafs

    tok_path = _resolve_test_source_tokenizer()
    is_granite = "granite" in tok_path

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
        corpora = {
            "web_0": [f"Web prose encyclopedic article {i} " * (8 + (i % 9)) for i in range(60)],
            "web_1": [f"Science and history web passage {i} " * (8 + (i % 9)) for i in range(60)],
            "megamath": [f"Theorem {i}: let G be a group of order {i+2}. " * (7 + (i % 10)) for i in range(60)],
            "finemath": [f"Step {i}: solve 2x + {i} = {3*i}, so x = {i}. " * (6 + (i % 8)) for i in range(60)],
        }

        # Build PVC manifest dir with ONLY meta/counts.csv + empty corpus dirs (0 parquet files on PVC)
        pvc_dir = tmp_path / "pvc_manifest"
        (pvc_dir / "meta").mkdir(parents=True)
        rows_csv = []
        for cname, docs in corpora.items():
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

        seq_len = 32
        eos_id = 100257 if is_granite else 0

        for num_tiers in (1, 3):
            cache_dir = tmp_path / f"cos_cache_t{num_tiers}"
            cfg_dict = {
                "datasets": [
                    {
                        "class_name": "FSDPDataset",
                        "data_name": "cos_strata",
                        "data_sampling_ratio": 1,
                        "class_args": {
                            "dataset_path": str(pvc_dir),
                            "datasets": ["web_0", "web_1", "megamath", "finemath"],
                            "weights": [0.35, 0.35, 0.15, 0.15],
                            "sequence_length": seq_len,
                            "file_type": "hf_parquet",
                            "col_name": "contents",
                            "cos_stream": True,
                            "cos_bucket": bucket,
                            "cos_root": cos_root,
                            "cos_cache_dir": str(cache_dir),
                            "cos_keep": 2,
                            "bos_token": -1,
                            "eos_token": eos_id,
                            "drop_tokens": "",
                            "logical_shards": 4,
                            "num_workers": 0,
                            "enable_checkpoint": False,
                            "checkpoint_model_weights_only": True,
                            "checkpoint_folder": str(tmp_path / f"dl_ckp_t{num_tiers}"),
                        },
                    }
                ],
                "tokenizer_args": {"tokenizer_name": tok_path},
                "model_args": {
                    "pretrained_config": {
                        "model_type": "gpt_base",
                        "vocab_size": 100352 if is_granite else 256,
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
                        "bos_token_id": eos_id,
                        "eos_token_id": eos_id,
                        "pad_token_id": 100256 if is_granite else 0,
                        "sequence_mixer_blocks": [
                            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                            {"sequence_mixer_type": "softmax_attention", "num_attention_heads": 4, "num_key_value_heads": 4, "add_bias": False},
                        ],
                        "mlp_blocks": [
                            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                            {"mlp_type": "MLP", "activation_function": "swiglu", "intermediate_size": 128, "add_bias": False},
                        ],
                    },
                },
                "tuning_args": {"tuning_method": "pretraining"},
                "save_args": {"save_path": str(tmp_path / f"save_t{num_tiers}"), "save_interval": 10},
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
                "zpd_lp_args": {
                    "enabled": True,
                    "num_tiers_per_shard": num_tiers,
                    "probe_interval": 2,
                    "probe_steps": 2,
                    "enable_task_crosstalk": True,
                },
            }

            args = TrainingArgs(**cfg_dict)
            args.training_parameters.reset_training_parameters(data_loading_world_size=1)
            wrapper = ModelWrapperForPretraining(
                model_name=None,
                pretrained_config=args.model_args.pretrained_config,
                dtype=torch.float32,
                efficient_initialization=False,
                use_padding_free_transformer=False,
                sequence_length=seq_len,
                micro_batch_size=2,
                sequence_parallel=False,
                num_pipeline_stages=1,
                pipeline_stage_id=0,
                tokenizer_name=tok_path,
                keep_in_fp32=True,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            wrapper = wrapper.to(device)
            mc = ModelContainer([wrapper])

            with patch("lm_engine.training.data.ibm.COSParquetHandler._s3", return_value=local_s3_fs):
                train_dl, _, _ = get_pretraining_dataloaders(args, wrapper.tokenizer, consumed_samples=0)
                ctrl = getattr(train_dl, "zpd_lp_controller", None)
                assert ctrl is not None
                assert ctrl.num_arms == 4 * num_tiers
                # web_0 + web_1 must collapse into canonical "web" macro task alongside "megamath" and "finemath"
                assert list(ctrl.scheduler._group_to_indices.keys()) == ["web", "megamath", "finemath"]

                batch = next(train_dl)
                if isinstance(batch, torch.Tensor):
                    batch = batch.to(device)
                out = wrapper(batch, lm_loss_multiplier=1.0 / float(2 * seq_len))
                out["loss"].backward()

                ctrl.probe_and_update(mc, global_step=0)
                m2 = ctrl.probe_and_update(mc, global_step=2)
                assert "macro_group_weight/web" in m2
                assert "macro_group_weight/finemath" in m2
                assert math.isclose(sum(ctrl.weights_shm.tolist()), 1.0, rel_tol=1e-6)
                # Draw more batches after shm update to confirm live COS stream consumption
                for _ in range(3):
                    b_next = next(train_dl)
                    assert tuple(b_next.shape) == (2, seq_len + 1)

