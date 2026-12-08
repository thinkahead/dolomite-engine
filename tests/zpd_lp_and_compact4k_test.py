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
