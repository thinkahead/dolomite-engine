# **************************************************
# Softened ZPD + Learning-Progress (ZPD+LP) Curriculum for Pretraining
# Adapted from `projects/auto-curriculum` (v2 anti-collapse Soft Flat-M formulation)
# Supports both `MegatronDataset` and `RetokenizedMegatronDataset` (`compact4k` / `bytes`)
# **************************************************

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch.distributed import ReduceOp

from ....accelerator import Accelerator
from ....tokenizers import TOKENIZER_TYPE
from ...arguments import TrainingArgs, ZPDLPArgs
from ...containers import ModelContainer
from ...defaults import INPUT_FORMAT, OUTPUT_FORMAT
from ...dtensors import dtensor_to_tensor
from ...logging_utils import ExperimentsTracker, log_rank_0
from ...parallel import ProcessGroupManager
from ..dataloader import ResumableDataLoader
from ..retokenized_megatron import RetokenizedMegatronDataset
from .blended_dataset import BlendedDataset
from .blended_megatron_dataset_builder import (
    _build_generic_dataset,
    _get_appropriate_dtype_for_range,
    _get_split_indices,
    _resolve_idx_path,
)
from .gpt_dataset import GPTDataset
from .indexed_dataset import MMapIndexedDataset
from .sampler import MegatronBatchSampler
from .utils import Split, compile_helpers, normalize, parse_and_normalize_split


def accuracy_band_zpd_score(
    p: float,
    band_low: float = 0.15,
    band_high: float = 0.85,
) -> float:
    """Smooth Zone-of-Proximal-Development (ZPD) utility in `[0, 1]` from competence `p in [0, 1]`.

    Matches `projects/auto-curriculum/src/curriculum.py`:
      - Peaks at `1.0` at the midpoint `0.5 * (band_low + band_high)` (default `0.50`).
      - Remains in `[0.5, 1.0]` throughout `[band_low, band_high]` (the edge of learnability).
      - Tapers smoothly to `0.0` at both `p -> 0` (currently intractable / irreducible noise)
        and `p -> 1` (already mastered / trivial boilerplate).
    """
    p_clamped = max(0.0, min(1.0, float(p)))
    mid = 0.5 * (band_low + band_high)
    half_width = max(1.0e-4, 0.5 * (band_high - band_low))

    if band_low <= p_clamped <= band_high:
        norm_dist = (p_clamped - mid) / half_width
        return 1.0 - 0.5 * (norm_dist * norm_dist)
    if p_clamped < band_low:
        return 0.5 * (p_clamped / max(band_low, 1.0e-4))
    return 0.5 * max(0.0, (1.0 - p_clamped) / max(1.0 - band_high, 1.0e-4))


def nll_to_competence(mean_nll: float, baseline_nll: float = 1.15, slope: float = 0.45) -> float:
    """Map scalar per-token cross-entropy NLL (nats/tok) into competence `p in (0, 1]`."""
    if not math.isfinite(mean_nll):
        return 0.50
    excess = max(0.0, float(mean_nll) - float(baseline_nll))
    return float(max(0.01, min(0.999, math.exp(-float(slope) * excess))))


def infer_macro_task_group(arm_name: str) -> str:
    """Infer canonical macro task/domain group from an arm or shard name.

    Examples:
      - `web-nemotron-cc-hq-p2_0:easy` / `web-nemotron-cc-hq-p2_1:hard` -> `web-nemotron-cc-hq-p2`
      - `megamath-web-pro_0:medium` -> `megamath-web-pro`
      - `finemath-3plus-rewritten_0:easy` -> `finemath-3plus-rewritten`
      - `corpusA::t0` / `corpusA::t2` -> `corpusA`
      - `web_0` / `web_1` -> `web`
    """
    base = str(arm_name).split("::")[0].split(":")[0].strip()
    canonical = re.sub(r"(?:[_-](?:part|shard|split)?\d+)$", "", base, flags=re.IGNORECASE)
    return canonical or base or "task"


def cap_and_renormalize_weights(
    raw_weights: Sequence[float],
    caps: Sequence[float],
) -> list[float]:
    """Iterative water-filling projection onto `{w >= 0 : sum(w) == 1, w_i <= caps_i}`."""
    n = len(raw_weights)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    eff_caps = [max(1.0e-9, float(c)) for c in caps]
    cap_sum = sum(eff_caps)
    if cap_sum < 1.0 + 1.0e-9:
        scale = (1.0 + 1.0e-6) / max(cap_sum, 1.0e-12)
        eff_caps = [min(1.0, c * scale) for c in eff_caps]

    w = [max(0.0, float(v)) for v in raw_weights]
    total = sum(w)
    if total <= 0.0:
        w = [1.0 / n] * n
    else:
        w = [v / total for v in w]

    capped = [False] * n
    for _ in range(n + 2):
        over = [i for i in range(n) if not capped[i] and w[i] > eff_caps[i] + 1.0e-12]
        if not over:
            break
        for i in over:
            w[i] = eff_caps[i]
            capped[i] = True
        capped_mass = sum(w[i] for i in range(n) if capped[i])
        rem_mass = max(0.0, 1.0 - capped_mass)
        free = [i for i in range(n) if not capped[i]]
        if not free:
            break
        free_sum = sum(w[i] for i in free)
        if free_sum <= 1.0e-12:
            share = rem_mass / float(len(free))
            for i in free:
                w[i] = share
        else:
            factor = rem_mass / free_sum
            for i in free:
                w[i] *= factor

    final_sum = sum(w)
    if final_sum > 0.0:
        w = [v / final_sum for v in w]
    return w


@dataclass
class ArmZPDState:
    name: str
    prior: float
    macro_group: str = "task"
    ref_loss: float | None = None
    probes_seen: int = 0
    loss_history: deque[float] = field(default_factory=deque)
    last_loss: float | None = None
    last_excess_loss: float | None = None
    min_loss: float | None = None
    competence_ema: float = 0.50
    lp_ema: float = 0.0
    last_raw_lp: float = 0.0
    last_norm_lp: float = 0.0
    last_raw_zpd: float = 0.0
    last_norm_zpd: float = 0.0
    last_forgetting: float = 0.0
    last_utility: float = 0.0
    weight: float = 0.0


class SoftenedZPDLPScheduler:
    """Softened anti-collapse ZPD + Learning-Progress scheduler (`auto-curriculum` v2 Soft Flat-M
    + optional 2-Level Hierarchical Task Cross-Talk `cross_task_zpd_lp`).
    """

    def __init__(
        self,
        arm_names: Sequence[str],
        base_priors: Sequence[float],
        cfg: ZPDLPArgs,
    ) -> None:
        if len(arm_names) == 0 or len(arm_names) != len(base_priors):
            raise ValueError("arm_names and base_priors must have matching non-zero length")
        self.cfg = cfg
        self.arm_names = list(arm_names)
        n = len(self.arm_names)

        if cfg.macro_groups is not None:
            if len(cfg.macro_groups) != n:
                raise ValueError(f"cfg.macro_groups length ({len(cfg.macro_groups)}) must match arm_names ({n})")
            macro_groups = [str(g) for g in cfg.macro_groups]
        else:
            macro_groups = [infer_macro_task_group(name) for name in self.arm_names]

        if cfg.arm_ref_losses is not None:
            if len(cfg.arm_ref_losses) != n:
                raise ValueError(f"cfg.arm_ref_losses length ({len(cfg.arm_ref_losses)}) must match arm_names ({n})")
            ref_losses: list[float | None] = [float(r) for r in cfg.arm_ref_losses]
        else:
            ref_losses = [None] * n

        p_sum = sum(max(0.0, float(p)) for p in base_priors)
        if p_sum <= 0.0:
            norm_priors = [1.0 / n] * n
        else:
            norm_priors = [max(0.0, float(p)) / p_sum for p in base_priors]

        eff_priors = norm_priors if cfg.use_prior_weights else [1.0 / n] * n
        self.states: list[ArmZPDState] = [
            ArmZPDState(
                name=name,
                prior=pr,
                macro_group=m_grp,
                ref_loss=r_loss,
                loss_history=deque(maxlen=cfg.lp_window_probes + 1),
                weight=pr,
            )
            for name, pr, m_grp, r_loss in zip(self.arm_names, eff_priors, macro_groups, ref_losses)
        ]

        self._group_to_indices: dict[str, list[int]] = {}
        for idx, st in enumerate(self.states):
            self._group_to_indices.setdefault(st.macro_group, []).append(idx)

        self.last_macro_weights: dict[str, float] = self.get_macro_group_weights()
        self.last_macro_lp: dict[str, float] = {g: 0.0 for g in self._group_to_indices}
        self.last_macro_zpd: dict[str, float] = {g: 0.0 for g in self._group_to_indices}
        self.last_macro_utilities: dict[str, float] = {g: 0.0 for g in self._group_to_indices}

    @property
    def is_initialized(self) -> bool:
        return any(st.probes_seen > 0 for st in self.states)

    def get_weights(self) -> list[float]:
        return [st.weight for st in self.states]

    def get_macro_group_weights(self) -> dict[str, float]:
        return {
            g: sum(self.states[i].weight for i in idxs)
            for g, idxs in self._group_to_indices.items()
        }

    def get_caps(self) -> list[float]:
        n = len(self.states)
        if n <= 1:
            return [1.0] * n
        abs_cap = max(1.0 / n + 1.0e-6, float(self.cfg.max_arm_abs_cap))
        mult = float(self.cfg.max_arm_weight_mult)
        if not self.cfg.enable_task_crosstalk or len(self._group_to_indices) <= 1:
            return [min(abs_cap, max(st.prior, mult * st.prior)) for st in self.states]

        num_groups = len(self._group_to_indices)
        macro_abs_cap = max(1.0 / num_groups + 1.0e-6, float(self.cfg.max_macro_abs_cap))
        macro_mult = float(self.cfg.max_macro_weight_mult)
        caps = [0.0] * n
        for idxs in self._group_to_indices.values():
            grp_prior = sum(self.states[i].prior for i in idxs)
            macro_cap_g = min(macro_abs_cap, max(grp_prior, macro_mult * grp_prior))
            if len(idxs) == 1:
                caps[idxs[0]] = min(1.0, macro_cap_g)
            else:
                grp_abs_cap = max(1.0 / len(idxs) + 1.0e-6, abs_cap)
                for i in idxs:
                    within_prior = self.states[i].prior / max(1.0e-12, grp_prior)
                    within_cap = min(grp_abs_cap, max(within_prior, mult * within_prior))
                    caps[i] = min(1.0, macro_cap_g * within_cap)
        return caps

    def update(
        self,
        step: int,
        arm_losses: Sequence[float],
        arm_zpd_scores: Sequence[float] | None = None,
        arm_competences: Sequence[float] | None = None,
        freeze_weights: bool = False,
    ) -> list[float]:
        n = len(self.states)
        if len(arm_losses) != n:
            raise ValueError(f"Expected {n} arm_losses, got {len(arm_losses)}")

        alpha = float(self.cfg.lp_ema_alpha)
        comp_alpha = float(self.cfg.competence_ema_alpha)
        use_excess = self.cfg.zpd_mode == "excess_nll"

        for idx, st in enumerate(self.states):
            curr_loss = float(arm_losses[idx])
            if not math.isfinite(curr_loss):
                curr_loss = st.last_loss if st.last_loss is not None else 10.0

            st.probes_seen += 1

            if use_excess:
                ref_floor = st.ref_loss if st.ref_loss is not None else float(self.cfg.nll_baseline)
                tracked_val = max(0.0, curr_loss - ref_floor - float(self.cfg.excess_margin))
                st.last_excess_loss = tracked_val
                denom_floor = 0.05
            else:
                tracked_val = curr_loss
                st.last_excess_loss = None
                denom_floor = 1.0e-4

            if len(st.loss_history) > 0:
                ref_hist = st.loss_history[0]
                raw_lp = min(1.0, max(0.0, (ref_hist - tracked_val) / max(ref_hist, denom_floor)))
            else:
                raw_lp = 0.0

            st.last_raw_lp = raw_lp
            if st.probes_seen == 1:
                st.lp_ema = 0.0
            elif st.probes_seen == 2:
                st.lp_ema = raw_lp
            else:
                st.lp_ema = alpha * raw_lp + (1.0 - alpha) * st.lp_ema

            st.loss_history.append(tracked_val)
            st.last_loss = curr_loss

            if st.min_loss is None:
                st.min_loss = tracked_val
                forgetting = 0.0
            else:
                forgetting = min(1.0, max(0.0, tracked_val - st.min_loss))
                if tracked_val < st.min_loss:
                    st.min_loss = tracked_val
            st.last_forgetting = forgetting

            if use_excess:
                inst_comp = float(max(0.01, min(0.999, math.exp(-float(self.cfg.excess_beta) * tracked_val))))
            elif arm_competences is not None and idx < len(arm_competences) and arm_competences[idx] is not None:
                inst_comp = float(max(0.0, min(1.0, float(arm_competences[idx]))))
            else:
                inst_comp = nll_to_competence(
                    curr_loss,
                    baseline_nll=self.cfg.nll_baseline,
                    slope=self.cfg.nll_slope,
                )

            if st.probes_seen == 1:
                st.competence_ema = inst_comp
            else:
                st.competence_ema = comp_alpha * inst_comp + (1.0 - comp_alpha) * st.competence_ema

            if arm_zpd_scores is not None and self.cfg.zpd_mode == "token_prob_band":
                raw_zpd = max(0.0, min(1.0, float(arm_zpd_scores[idx])))
            elif use_excess:
                raw_zpd = accuracy_band_zpd_score(
                    st.competence_ema,
                    band_low=self.cfg.acc_band_low,
                    band_high=self.cfg.acc_band_high,
                )
            else:
                comp = nll_to_competence(
                    curr_loss,
                    baseline_nll=self.cfg.nll_baseline,
                    slope=self.cfg.nll_slope,
                )
                raw_zpd = accuracy_band_zpd_score(
                    comp,
                    band_low=self.cfg.acc_band_low,
                    band_high=self.cfg.acc_band_high,
                )
            st.last_raw_zpd = raw_zpd

        if not self.cfg.enable_task_crosstalk or len(self._group_to_indices) <= 1:
            if self.cfg.normalize_signals and n > 1:
                max_lp = max(max(st.lp_ema for st in self.states), float(self.cfg.lp_noise_floor))
                max_zpd = max(max(st.last_raw_zpd for st in self.states), 0.10)
                for st in self.states:
                    st.last_norm_lp = min(1.0, st.lp_ema / max_lp) if st.probes_seen >= 2 else 0.0
                    st.last_norm_zpd = min(1.0, st.last_raw_zpd / max_zpd)
            else:
                for st in self.states:
                    st.last_norm_lp = st.lp_ema
                    st.last_norm_zpd = st.last_raw_zpd

            for st in self.states:
                st.last_utility = (
                    float(self.cfg.lp_weight) * st.last_norm_lp
                    + float(self.cfg.zpd_weight) * st.last_norm_zpd
                    + float(self.cfg.forgetting_weight) * st.last_forgetting
                )

            if not freeze_weights and n > 1:
                temp = max(1.0e-3, float(self.cfg.temperature))
                scaled_u = [st.last_utility / temp for st in self.states]
                u_max = max(scaled_u)
                weighted_exps = [st.prior * math.exp(min(20.0, u - u_max)) for st, u in zip(self.states, scaled_u)]
                exp_sum = sum(weighted_exps) or 1.0
                softmax_probs = [e / exp_sum for e in weighted_exps]

                eps = min(0.50, max(0.0, float(self.cfg.exploration_floor)))
                floored_probs = [(1.0 - eps) * p + eps * st.prior for p, st in zip(softmax_probs, self.states)]
                capped_probs = cap_and_renormalize_weights(floored_probs, self.get_caps())

                for st, w in zip(self.states, capped_probs):
                    st.weight = w

            self.last_macro_weights = self.get_macro_group_weights()
            return self.get_weights()

        # 2-Level Hierarchical Task Cross-Talk (`enable_task_crosstalk=True`):
        #   Level 1: Intra-task allocation P(arm | task) within each canonical macro task group
        #   Level 2: Macro-task allocation P(task) from active frontier ZPD + LP + anti-forgetting
        temp = max(1.0e-3, float(self.cfg.temperature))
        eps = min(0.50, max(0.0, float(self.cfg.exploration_floor)))
        mult = float(self.cfg.max_arm_weight_mult)
        abs_cap = float(self.cfg.max_arm_abs_cap)

        group_names = list(self._group_to_indices.keys())
        num_groups = len(group_names)
        intra_weights_by_group: dict[str, list[float]] = {}
        group_priors: list[float] = []
        raw_macro_lp: list[float] = []
        raw_macro_zpd: list[float] = []
        macro_forgetting: list[float] = []

        for g_name in group_names:
            grp_idxs = self._group_to_indices[g_name]
            grp_prior = sum(self.states[i].prior for i in grp_idxs)
            group_priors.append(grp_prior)

            if self.cfg.normalize_signals and len(grp_idxs) > 1:
                max_lp_g = max(max(self.states[i].lp_ema for i in grp_idxs), float(self.cfg.lp_noise_floor))
                max_zpd_g = max(max(self.states[i].last_raw_zpd for i in grp_idxs), 0.10)
                for i in grp_idxs:
                    st = self.states[i]
                    st.last_norm_lp = min(1.0, st.lp_ema / max_lp_g) if st.probes_seen >= 2 else 0.0
                    st.last_norm_zpd = min(1.0, st.last_raw_zpd / max_zpd_g)
            else:
                for i in grp_idxs:
                    st = self.states[i]
                    st.last_norm_lp = st.lp_ema if st.probes_seen >= 2 else 0.0
                    st.last_norm_zpd = st.last_raw_zpd

            for i in grp_idxs:
                st = self.states[i]
                st.last_utility = (
                    float(self.cfg.lp_weight) * st.last_norm_lp
                    + float(self.cfg.zpd_weight) * st.last_norm_zpd
                    + float(self.cfg.forgetting_weight) * st.last_forgetting
                )

            if len(grp_idxs) == 1 or grp_prior <= 0.0:
                intra_w = [1.0 / len(grp_idxs)] * len(grp_idxs)
            else:
                m_g = len(grp_idxs)
                within_priors = [self.states[i].prior / grp_prior for i in grp_idxs]
                scaled_u = [self.states[i].last_utility / temp for i in grp_idxs]
                u_max = max(scaled_u)
                exps_g = [wp * math.exp(min(20.0, u - u_max)) for wp, u in zip(within_priors, scaled_u)]
                exp_sum_g = sum(exps_g) or 1.0
                soft_g = [e / exp_sum_g for e in exps_g]
                floored_g = [(1.0 - eps) * sp + eps * wp for sp, wp in zip(soft_g, within_priors)]
                grp_abs_cap = max(1.0 / m_g + 1.0e-6, abs_cap)
                grp_caps = [min(grp_abs_cap, max(wp, mult * wp)) for wp in within_priors]
                intra_w = cap_and_renormalize_weights(floored_g, grp_caps)

            intra_weights_by_group[g_name] = intra_w

            zpd_front = sum(w_in * self.states[i].last_raw_zpd for i, w_in in zip(grp_idxs, intra_w))
            has_lp = any(self.states[i].probes_seen >= 2 for i in grp_idxs)
            if has_lp:
                lp_mean_g = sum(w_in * self.states[i].lp_ema for i, w_in in zip(grp_idxs, intra_w))
                lp_max_g = max(self.states[i].lp_ema for i in grp_idxs)
                lp_front = 0.5 * lp_mean_g + 0.5 * lp_max_g
            else:
                lp_front = 0.0
            forget_g = max(self.states[i].last_forgetting for i in grp_idxs)

            # Pre-ZPD damping for tasks whose easiest sub-arm is not yet learnable
            if (
                all(self.states[i].probes_seen >= 2 for i in grp_idxs)
                and max(self.states[i].competence_ema for i in grp_idxs) < float(self.cfg.pre_zpd_competence_threshold)
                and lp_front < 2.0 * float(self.cfg.lp_noise_floor)
                and forget_g < 0.02
            ):
                zpd_front *= float(self.cfg.pre_zpd_damping)

            raw_macro_lp.append(lp_front)
            raw_macro_zpd.append(zpd_front)
            macro_forgetting.append(forget_g)

        if self.cfg.normalize_signals and num_groups > 1:
            max_mlp = max(max(raw_macro_lp), float(self.cfg.lp_noise_floor))
            max_mzpd = max(max(raw_macro_zpd), 0.10)
            norm_macro_lp = [min(1.0, v / max_mlp) for v in raw_macro_lp]
            norm_macro_zpd = [min(1.0, v / max_mzpd) for v in raw_macro_zpd]
        else:
            norm_macro_lp = list(raw_macro_lp)
            norm_macro_zpd = list(raw_macro_zpd)

        macro_utilities = [
            float(self.cfg.crosstalk_lp_weight) * mlp
            + float(self.cfg.crosstalk_zpd_weight) * mzpd
            + float(self.cfg.crosstalk_forgetting_weight) * mfg
            for mlp, mzpd, mfg in zip(norm_macro_lp, norm_macro_zpd, macro_forgetting)
        ]

        for g_name, mlp, mzpd, mu in zip(group_names, norm_macro_lp, norm_macro_zpd, macro_utilities):
            self.last_macro_lp[g_name] = mlp
            self.last_macro_zpd[g_name] = mzpd
            self.last_macro_utilities[g_name] = mu

        if freeze_weights or n <= 1:
            self.last_macro_weights = self.get_macro_group_weights()
            return self.get_weights()

        ct_temp = max(1.0e-3, float(self.cfg.crosstalk_temperature))
        ct_eps = min(0.50, max(0.0, float(self.cfg.crosstalk_exploration_floor)))
        prior_sum = sum(group_priors) or 1.0
        norm_group_priors = [gp / prior_sum for gp in group_priors]

        scaled_mu = [mu / ct_temp for mu in macro_utilities]
        mu_max = max(scaled_mu)
        macro_exps = [gp * math.exp(min(20.0, smu - mu_max)) for gp, smu in zip(norm_group_priors, scaled_mu)]
        macro_exp_sum = sum(macro_exps) or 1.0
        macro_soft = [e / macro_exp_sum for e in macro_exps]
        macro_floored = [(1.0 - ct_eps) * ms + ct_eps * gp for ms, gp in zip(macro_soft, norm_group_priors)]

        macro_abs_cap = max(1.0 / num_groups + 1.0e-6, float(self.cfg.max_macro_abs_cap))
        macro_mult = float(self.cfg.max_macro_weight_mult)
        macro_caps = [min(macro_abs_cap, max(gp, macro_mult * gp)) for gp in norm_group_priors]
        macro_probs = cap_and_renormalize_weights(macro_floored, macro_caps)

        for g_name, p_task in zip(group_names, macro_probs):
            grp_idxs = self._group_to_indices[g_name]
            intra_w = intra_weights_by_group[g_name]
            for i, w_in in zip(grp_idxs, intra_w):
                self.states[i].weight = p_task * w_in

        w_tot = sum(st.weight for st in self.states)
        if w_tot > 0.0:
            for st in self.states:
                st.weight /= w_tot

        self.last_macro_weights = self.get_macro_group_weights()
        return self.get_weights()

    def state_dict(self) -> dict[str, Any]:
        return {
            "arm_names": list(self.arm_names),
            "enable_task_crosstalk": bool(self.cfg.enable_task_crosstalk),
            "states": [
                {
                    "name": st.name,
                    "prior": st.prior,
                    "macro_group": st.macro_group,
                    "ref_loss": st.ref_loss,
                    "probes_seen": st.probes_seen,
                    "loss_history": list(st.loss_history),
                    "last_loss": st.last_loss,
                    "last_excess_loss": st.last_excess_loss,
                    "min_loss": st.min_loss,
                    "competence_ema": st.competence_ema,
                    "lp_ema": st.lp_ema,
                    "last_raw_lp": st.last_raw_lp,
                    "last_norm_lp": st.last_norm_lp,
                    "last_raw_zpd": st.last_raw_zpd,
                    "last_norm_zpd": st.last_norm_zpd,
                    "last_forgetting": st.last_forgetting,
                    "last_utility": st.last_utility,
                    "weight": st.weight,
                }
                for st in self.states
            ],
        }

    def load_state_dict(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        saved_states = payload.get("states")
        if not isinstance(saved_states, list):
            return
        by_name = {item.get("name"): item for item in saved_states if isinstance(item, dict)}
        for st in self.states:
            saved = by_name.get(st.name)
            if saved is None:
                continue
            st.probes_seen = int(saved.get("probes_seen", st.probes_seen))
            hist = saved.get("loss_history", [])
            st.loss_history = deque(
                [float(x) for x in hist],
                maxlen=self.cfg.lp_window_probes + 1,
            )
            st.last_loss = None if saved.get("last_loss") is None else float(saved["last_loss"])
            st.last_excess_loss = (
                None if saved.get("last_excess_loss") is None else float(saved["last_excess_loss"])
            )
            st.min_loss = None if saved.get("min_loss") is None else float(saved["min_loss"])
            st.competence_ema = float(saved.get("competence_ema", st.competence_ema))
            st.lp_ema = float(saved.get("lp_ema", st.lp_ema))
            st.last_raw_lp = float(saved.get("last_raw_lp", st.last_raw_lp))
            st.last_norm_lp = float(saved.get("last_norm_lp", st.last_norm_lp))
            st.last_raw_zpd = float(saved.get("last_raw_zpd", st.last_raw_zpd))
            st.last_norm_zpd = float(saved.get("last_norm_zpd", st.last_norm_zpd))
            st.last_forgetting = float(saved.get("last_forgetting", st.last_forgetting))
            st.last_utility = float(saved.get("last_utility", st.last_utility))
            st.weight = float(saved.get("weight", st.weight))
        self.last_macro_weights = self.get_macro_group_weights()


class DynamicZPDLPMegatronDataset(torch.utils.data.Dataset):
    """Dynamic curriculum wrapper over `M` dataset arms (`GPTDataset` or `RetokenizedMegatronDataset`)
    using OS shared memory (`share_memory_`) so all forked `DataLoader` worker processes immediately
    sample from updated `ZPD+LP` arm probabilities.
    """

    def __init__(
        self,
        arms: list[torch.utils.data.Dataset],
        arm_names: list[str],
        initial_weights: Sequence[float],
        size: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if len(arms) == 0 or len(arms) != len(initial_weights):
            raise ValueError("arms and initial_weights must have matching non-zero length")
        self.arms = arms
        self.arm_names = arm_names
        self.size = int(size)
        self.seed = int(seed)
        self.weights_shm = torch.tensor(list(initial_weights), dtype=torch.float64).share_memory_()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        z = (int(idx) + self.seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u01 = (z & 0xFFFFFFFF) / 4294967296.0

        w = self.weights_shm.numpy()
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        arm_id = int(np.searchsorted(cdf, u01, side="right"))
        arm_id = min(arm_id, len(self.arms) - 1)

        arm_ds = self.arms[arm_id]
        n_avail = len(arm_ds)
        epoch = int(idx) // n_avail
        arm_sample_idx = (int(idx) + epoch * 104729) % n_avail

        sample = arm_ds[arm_sample_idx]
        return {"arm_id": arm_id, **sample}


def _unwrap_model_wrapper(model: Any) -> Any:
    cur = model
    for _ in range(4):
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "_fsdp_wrapped_module"):
            cur = cur._fsdp_wrapped_module
        else:
            break
    return cur


class ZPDLPController:
    """Distributed controller coordinating held-out arm probing, `SoftenedZPDLPScheduler` updates,
    shared-memory weight synchronization, W&B telemetry, and checkpoint serialization.
    """

    _ACTIVE_INSTANCE: "ZPDLPController | None" = None

    def __init__(
        self,
        scheduler: SoftenedZPDLPScheduler,
        weights_shm: torch.Tensor | None,
        probe_batches_per_arm: list[list[torch.Tensor]] | None,
        micro_batch_size: int,
        sequence_length: int,
    ) -> None:
        self.scheduler = scheduler
        self.weights_shm = weights_shm
        self.probe_batches_per_arm = probe_batches_per_arm
        self.micro_batch_size = int(micro_batch_size)
        self.sequence_length = int(sequence_length)
        self.probe_interval = int(scheduler.cfg.probe_interval)
        self.probe_steps = int(scheduler.cfg.probe_steps)
        self.num_arms = len(scheduler.arm_names)
        self._window_sampled_counts = np.zeros(self.num_arms, dtype=np.int64)
        self._total_sampled_counts = np.zeros(self.num_arms, dtype=np.int64)

        self._sync_shm_weights()

    @classmethod
    def set_active(cls, controller: "ZPDLPController | None") -> None:
        cls._ACTIVE_INSTANCE = controller

    @classmethod
    def get_active(cls) -> "ZPDLPController | None":
        return cls._ACTIVE_INSTANCE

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

    @torch._dynamo.disable
    @torch.no_grad()
    def probe_and_update(
        self,
        model_container: ModelContainer,
        global_step: int,
        experiments_tracker: ExperimentsTracker | None = None,
        in_lr_decay_phase: bool = False,
    ) -> dict[str, float]:
        assert len(model_container) == 1, "ZPD+LP probing currently requires num_pipeline_stages == 1"
        model = model_container[0]
        wrapper = _unwrap_model_wrapper(model)
        if getattr(wrapper, "is_pipeline_parallel_enabled", False):
            raise NotImplementedError("ZPD+LP probing is not supported with pipeline parallelism")

        t0 = time.perf_counter()
        was_training = model.training
        model.eval()

        cfg = self.scheduler.cfg
        use_token_band = cfg.zpd_mode == "token_prob_band"
        lm_loss_multiplier = 1.0 / float(self.micro_batch_size * self.sequence_length)

        device = Accelerator.get_current_device()
        stats_tensor = torch.zeros((self.num_arms, 4), device=device, dtype=torch.float64)

        if use_token_band:
            wrapper._zpd_probe_band = (cfg.acc_band_low, cfg.acc_band_high)

        try:
            for arm_idx in range(self.num_arms):
                for step_idx in range(self.probe_steps):
                    if self.probe_batches_per_arm is not None:
                        raw_tokens = self.probe_batches_per_arm[arm_idx][step_idx]
                        batch = {"text": raw_tokens}
                    else:
                        batch = None

                    wrapper._last_zpd_mean_prob = None
                    out_dict = model(batch, lm_loss_multiplier=lm_loss_multiplier)
                    lm_loss_val = dtensor_to_tensor(out_dict["lm_loss"].detach()).to(torch.float64)
                    if "zpd_score" in out_dict and out_dict["zpd_score"] is not None:
                        zpd_val = dtensor_to_tensor(out_dict["zpd_score"].detach()).to(torch.float64)
                    else:
                        comp = nll_to_competence(
                            float(lm_loss_val.item()),
                            baseline_nll=cfg.nll_baseline,
                            slope=cfg.nll_slope,
                        )
                        zpd_val = torch.tensor(
                            accuracy_band_zpd_score(comp, cfg.acc_band_low, cfg.acc_band_high),
                            device=device,
                            dtype=torch.float64,
                        )

                    mean_prob_attr = getattr(wrapper, "_last_zpd_mean_prob", None)
                    if mean_prob_attr is not None:
                        comp_val = dtensor_to_tensor(mean_prob_attr.detach()).to(torch.float64)
                    else:
                        comp_val = torch.tensor(
                            nll_to_competence(
                                float(lm_loss_val.item()),
                                baseline_nll=cfg.nll_baseline,
                                slope=cfg.nll_slope,
                            ),
                            device=device,
                            dtype=torch.float64,
                        )

                    stats_tensor[arm_idx, 0] += lm_loss_val
                    stats_tensor[arm_idx, 1] += zpd_val
                    stats_tensor[arm_idx, 2] += 1.0
                    stats_tensor[arm_idx, 3] += comp_val
        finally:
            wrapper._zpd_probe_band = None
            wrapper._last_zpd_mean_prob = None
            if was_training:
                model.train()

        sampled_tensor = torch.tensor(self._window_sampled_counts, device=device, dtype=torch.float64)
        if ProcessGroupManager.is_initialized() and ProcessGroupManager.get_data_parallel_world_size() > 1:
            dp_group = ProcessGroupManager.get_data_parallel_group()
            torch.distributed.all_reduce(stats_tensor, op=ReduceOp.SUM, group=dp_group)
            torch.distributed.all_reduce(sampled_tensor, op=ReduceOp.SUM, group=dp_group)

        stats_cpu = stats_tensor.cpu().numpy()
        sampled_cpu = sampled_tensor.cpu().numpy()
        self._window_sampled_counts.fill(0)

        arm_losses = [float(stats_cpu[i, 0] / max(1.0, stats_cpu[i, 2])) for i in range(self.num_arms)]
        arm_zpd = [float(stats_cpu[i, 1] / max(1.0, stats_cpu[i, 2])) for i in range(self.num_arms)]
        arm_comp = [float(stats_cpu[i, 3] / max(1.0, stats_cpu[i, 2])) for i in range(self.num_arms)]

        freeze_now = bool(in_lr_decay_phase and cfg.freeze_during_lr_decay)
        self.scheduler.update(
            step=global_step,
            arm_losses=arm_losses,
            arm_zpd_scores=arm_zpd,
            arm_competences=arm_comp,
            freeze_weights=freeze_now,
        )
        self._sync_shm_weights()

        probe_sec = time.perf_counter() - t0
        macro_loss = sum(arm_losses) / max(1, len(arm_losses))
        prior_weighted_loss = sum(st.prior * l for st, l in zip(self.scheduler.states, arm_losses))
        total_sampled = float(sampled_cpu.sum())

        metrics: dict[str, float] = {
            "macro_probe_loss": macro_loss,
            "prior_weighted_probe_loss": prior_weighted_loss,
            "probe_time_sec": probe_sec,
        }
        for idx, st in enumerate(self.scheduler.states):
            metrics[f"weight/{st.name}"] = st.weight
            metrics[f"loss/{st.name}"] = arm_losses[idx]
            metrics[f"competence/{st.name}"] = st.competence_ema
            metrics[f"utility/{st.name}"] = st.last_utility
            metrics[f"lp/{st.name}"] = st.last_norm_lp
            metrics[f"zpd/{st.name}"] = st.last_norm_zpd
            metrics[f"forgetting/{st.name}"] = st.last_forgetting
            if total_sampled > 0:
                metrics[f"sampled_frac/{st.name}"] = float(sampled_cpu[idx]) / total_sampled

        macro_weights = self.scheduler.get_macro_group_weights()
        for g_name, g_w in macro_weights.items():
            metrics[f"macro_group_weight/{g_name}"] = g_w
            if cfg.enable_task_crosstalk:
                metrics[f"macro_group_lp/{g_name}"] = self.scheduler.last_macro_lp.get(g_name, 0.0)
                metrics[f"macro_group_zpd/{g_name}"] = self.scheduler.last_macro_zpd.get(g_name, 0.0)
                metrics[f"macro_group_utility/{g_name}"] = self.scheduler.last_macro_utilities.get(g_name, 0.0)

        grp_prefix = ""
        if len(macro_weights) >= 2:
            grp_str = ", ".join(f"{g}={w:.3f}" for g, w in macro_weights.items())
            grp_prefix = f"groups=[{grp_str}] | "

        weight_summary = ", ".join(
            f"{st.name}={st.weight:.3f} (L={arm_losses[i]:.3f}, u={st.last_utility:.2f})"
            for i, st in enumerate(self.scheduler.states)
        )
        mode_tag = "ZPD+LP-CrossTalk" if cfg.enable_task_crosstalk else "ZPD+LP"
        log_rank_0(
            logging.INFO,
            f"[{mode_tag} step={global_step} | {probe_sec:.2f}s{' | FROZEN' if freeze_now else ''}] "
            f"macro_loss={macro_loss:.4f} | {grp_prefix}{weight_summary}",
        )

        if experiments_tracker is not None:
            experiments_tracker.track(metrics, step=global_step, context="zpd_lp")

        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "scheduler": self.scheduler.state_dict(),
            "total_sampled_counts": self._total_sampled_counts.tolist(),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        self.scheduler.load_state_dict(state.get("scheduler"))
        counts = state.get("total_sampled_counts")
        if isinstance(counts, list) and len(counts) == self.num_arms:
            self._total_sampled_counts = np.asarray(counts, dtype=np.int64)
        self._sync_shm_weights()


class ZPDLPDataLoaderIterator:
    """Thin iterator wrapper over `ResumableDataLoader` recording sampled `arm_id` telemetry."""

    def __init__(self, dataloader: ResumableDataLoader, controller: ZPDLPController) -> None:
        self._dataloader = dataloader
        self._iter = iter(dataloader)
        self.zpd_lp_controller = controller

    def __iter__(self) -> "ZPDLPDataLoaderIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        batch = next(self._iter)
        if isinstance(batch, dict) and "arm_id" in batch:
            self.zpd_lp_controller.record_sampled_arms(batch["arm_id"])
        return batch


def _parse_megatron_blend(blend: str | list[Any]) -> tuple[list[str], list[float]]:
    if isinstance(blend, str):
        return [blend.strip()], [1.0]
    if isinstance(blend, list) and len(blend) == 1:
        return [str(blend[0]).strip()], [1.0]
    if isinstance(blend, list) and len(blend) >= 2 and len(blend) % 2 == 0:
        try:
            raw_w = [float(blend[i]) for i in range(0, len(blend), 2)]
            prefixes = [str(blend[i + 1]).strip() for i in range(0, len(blend), 2)]
            return prefixes, normalize(raw_w)
        except ValueError:
            pass
    if isinstance(blend, list) and len(blend) >= 1:
        prefixes = [str(x).strip() for x in blend]
        return prefixes, [1.0 / len(prefixes)] * len(prefixes)
    raise ValueError(f"Invalid Megatron data_path / blend specification: {blend!r}")


def _tier_labels(num_tiers: int) -> list[str]:
    if num_tiers == 1:
        return [""]
    if num_tiers == 2:
        return ["easy", "hard"]
    if num_tiers == 3:
        return ["easy", "medium", "hard"]
    if num_tiers == 4:
        return ["easy", "medium", "hard", "extreme"]
    return [f"tier{i}" for i in range(num_tiers)]


def _partition_indices_by_length_tiers(
    doc_indices: np.ndarray,
    sequence_lengths: np.ndarray,
    quantiles: np.ndarray,
    num_tiers: int,
) -> list[np.ndarray]:
    if num_tiers <= 1:
        return [doc_indices]

    if doc_indices.size < num_tiers:
        reps = int(math.ceil(num_tiers / max(1, doc_indices.size)))
        padded = np.tile(doc_indices, reps)[:num_tiers]
        return [padded[i : i + 1] for i in range(num_tiers)]

    lens = sequence_lengths[doc_indices]
    tiers: list[np.ndarray] = []
    for t in range(num_tiers):
        lo = -1.0 if t == 0 else float(quantiles[t])
        hi = float(quantiles[t + 1])
        if t < num_tiers - 1:
            mask = (lens >= lo) & (lens < hi)
        else:
            mask = lens >= lo
        tiers.append(doc_indices[mask])

    if any(arr.size == 0 for arr in tiers):
        order = np.argsort(lens, kind="stable")
        sorted_docs = doc_indices[order]
        tiers = [arr for arr in np.array_split(sorted_docs, num_tiers) if arr.size > 0]

    return tiers


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", name).strip("_") or "arm"


def _dedup_shard_names(prefixes: list[str]) -> list[str]:
    raw_shard_names = [os.path.basename(p.rstrip("/")) or f"shard{i}" for i, p in enumerate(prefixes)]
    seen_counts: dict[str, int] = {}
    shard_names: list[str] = []
    for sname in raw_shard_names:
        cnt = seen_counts.get(sname, 0)
        seen_counts[sname] = cnt + 1
        shard_names.append(sname if cnt == 0 else f"{sname}_{cnt}")
    return shard_names


def get_zpd_lp_megatron_dataloaders(
    args: TrainingArgs,
    tokenizer: TOKENIZER_TYPE,
    consumed_samples: int,
    zpd_lp_state: dict[str, Any] | None = None,
) -> tuple[ZPDLPDataLoaderIterator | None, list[Iterable | None], list[Iterable | None]]:
    """Build dynamic `ZPD+LP` training DataLoader alongside standard static-blend `val` & `test` DataLoaders."""
    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    assert args.datasets[0].max_input_tokens is None
    assert args.datasets[0].max_output_tokens is None
    assert args.datasets[0].input_format == INPUT_FORMAT
    assert args.datasets[0].output_format == OUTPUT_FORMAT

    zpd_cfg = args.zpd_lp_args
    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    assert num_pipeline_stages == 1, "ZPD+LP curriculum requires num_pipeline_stages == 1"

    dl_world_size = ProcessGroupManager.get_data_loading_world_size() if ProcessGroupManager.is_initialized() else 1
    dl_rank = ProcessGroupManager.get_data_loading_rank() if ProcessGroupManager.is_initialized() else 0
    is_tp_first = (not ProcessGroupManager.is_initialized()) or ProcessGroupManager.is_tensor_parallel_first_rank()

    if global_batch_size is None:
        global_batch_size = micro_batch_size * gradient_accumulation_steps * dl_world_size

    compile_helpers()

    sequence_length = int(class_args.get("sequence_length"))
    eval_steps = int(class_args.get("eval_steps", 4))
    eval_interval = args.training_parameters.eval_interval or args.training_parameters.num_training_steps
    random_seed = int(class_args.get("seed", args.random_args.seed))
    node_uses_local_storage = bool(class_args.get("node_uses_local_storage", False))
    base_cache_path = class_args.get("data_cache_path")
    split_str = class_args.get("split", "99,0.5,0.5")
    fim_rate = float(class_args.get("fim_rate", 0))
    fim_spm_rate = float(class_args.get("fim_spm_rate", 0.5))

    train_samples = args.training_parameters.num_training_steps * global_batch_size
    val_samples = (args.training_parameters.num_training_steps // max(1, eval_interval) + 1) * eval_steps * global_batch_size
    test_samples = eval_steps * global_batch_size

    blend_raw = class_args.get("data_path") or class_args.get("train_data_path")
    if blend_raw is None:
        raise ValueError("ZPD+LP MegatronDataset requires `data_path` (or `train_data_path`) in class_args")
    prefixes, shard_weights = _parse_megatron_blend(blend_raw)
    split_vector = parse_and_normalize_split(split_str)

    num_tiers = int(zpd_cfg.num_tiers_per_shard)
    tier_tags = _tier_labels(num_tiers)
    shard_names = _dedup_shard_names(prefixes)

    log_rank_0(
        logging.INFO,
        f"> building ZPD+LP curriculum ({len(prefixes)} shards x {num_tiers} tiers = "
        f"{len(prefixes) * num_tiers} arms) + standard val/test GPT datasets ...",
    )

    arm_names: list[str] = []
    arm_priors: list[float] = []
    arm_specs: list[tuple[MMapIndexedDataset | None, np.ndarray | None, np.ndarray | None, str]] = []

    val_shard_datasets: list[GPTDataset | None] = []
    test_shard_datasets: list[GPTDataset | None] = []
    val_sizes_per_shard = [int(math.ceil(val_samples * w * 1.005)) for w in shard_weights]
    test_sizes_per_shard = [int(math.ceil(test_samples * w * 1.005)) for w in shard_weights]

    for s_idx, (prefix, s_weight, s_name) in enumerate(zip(prefixes, shard_weights, shard_names)):
        idx_path = _resolve_idx_path(prefix, node_uses_local_storage, base_cache_path)

        if is_tp_first:
            indexed_dataset = MMapIndexedDataset(prefix, GPTDataset.is_multimodal(), idx_path=idx_path)
            total_elems = (
                indexed_dataset.sequence_lengths.shape[0]
                if GPTDataset.is_split_by_sequence()
                else indexed_dataset.document_indices.shape[0] - 1
            )
            bounds = _get_split_indices(split_vector, total_elems)
            idx_dtype = _get_appropriate_dtype_for_range(bounds)
            split_indices = [
                np.arange(start=bounds[i], stop=bounds[i + 1], step=1, dtype=idx_dtype)
                for i, _ in enumerate(Split)
            ]

            train_doc_idx = split_indices[Split.train.value]
            val_doc_idx = split_indices[Split.valid.value]
            if val_doc_idx.size == 0:
                n_probe_docs = min(max(16, num_tiers * 8), max(1, train_doc_idx.size // 100))
                probe_doc_idx = train_doc_idx[-n_probe_docs:]
            else:
                probe_doc_idx = val_doc_idx

            if num_tiers > 1:
                tr_lens = indexed_dataset.sequence_lengths[train_doc_idx]
                stride = max(1, tr_lens.shape[0] // 200_000)
                quantiles = np.quantile(tr_lens[::stride], np.linspace(0.0, 1.0, num_tiers + 1))
                train_tiers = _partition_indices_by_length_tiers(
                    train_doc_idx, indexed_dataset.sequence_lengths, quantiles, num_tiers
                )
                probe_tiers = _partition_indices_by_length_tiers(
                    probe_doc_idx, indexed_dataset.sequence_lengths, quantiles, num_tiers
                )
                tier_tok_totals = [
                    float(np.sum(indexed_dataset.sequence_lengths[t_arr], dtype=np.int64))
                    for t_arr in train_tiers
                ]
                tot_shard_toks = max(1.0, sum(tier_tok_totals))
                tier_shares = [tok_c / tot_shard_toks for tok_c in tier_tok_totals]
            else:
                train_tiers = [train_doc_idx]
                probe_tiers = [probe_doc_idx]
                tier_shares = [1.0]
        else:
            indexed_dataset = None
            split_indices = [None for _ in Split]
            train_tiers = [None] * num_tiers
            probe_tiers = [None] * num_tiers
            tier_shares = [1.0 / num_tiers] * num_tiers

        if ProcessGroupManager.is_initialized() and ProcessGroupManager.is_tensor_parallel_enabled():
            tier_shares = ProcessGroupManager.broadcast_object(
                tier_shares if is_tp_first else None,
                src=ProcessGroupManager.get_tensor_parallel_first_rank(),
                group=ProcessGroupManager.get_tensor_parallel_group(),
            )

        for t_idx in range(num_tiers):
            tag = tier_tags[t_idx]
            a_name = f"{s_name}:{tag}" if tag else s_name
            arm_names.append(_sanitize_name(a_name))
            arm_priors.append(float(s_weight) * float(tier_shares[t_idx]))
            arm_specs.append((indexed_dataset, train_tiers[t_idx], probe_tiers[t_idx], a_name))

        val_shard_datasets.append(
            None
            if split_vector[Split.valid.value] == 0.0
            else _build_generic_dataset(
                GPTDataset,
                node_uses_local_storage=node_uses_local_storage,
                indexed_dataset=indexed_dataset,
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
                indexed_dataset=indexed_dataset,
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

    if zpd_cfg.arm_names is not None:
        assert len(zpd_cfg.arm_names) == len(arm_names), (
            f"zpd_lp_args.arm_names length ({len(zpd_cfg.arm_names)}) must match total arms ({len(arm_names)})"
        )
        arm_names = [_sanitize_name(x) for x in zpd_cfg.arm_names]

    scheduler = SoftenedZPDLPScheduler(arm_names=arm_names, base_priors=arm_priors, cfg=zpd_cfg)
    if zpd_lp_state is not None:
        scheduler.load_state_dict(zpd_lp_state.get("scheduler"))

    caps = scheduler.get_caps()
    probe_total_samples = max(16, zpd_cfg.probe_steps * micro_batch_size * dl_world_size)

    train_arm_datasets: list[GPTDataset] = []
    probe_batches_per_arm: list[list[torch.Tensor]] | None = [] if is_tp_first else None

    for arm_idx, ((indexed_dataset, tr_idx, pr_idx, _raw_name), arm_name, prior, cap) in enumerate(
        zip(arm_specs, arm_names, arm_priors, caps)
    ):
        arm_cache = (
            os.path.join(base_cache_path, "zpd_arms", arm_name.replace(":", "_"))
            if base_cache_path is not None
            else None
        )
        arm_target_samples = max(64, int(math.ceil(train_samples * max(prior, cap) * 1.01)))
        tr_arm_ds = _build_generic_dataset(
            GPTDataset,
            node_uses_local_storage=node_uses_local_storage,
            indexed_dataset=indexed_dataset,
            indexed_indices=tr_idx,
            num_samples=arm_target_samples,
            index_split=Split.train,
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            name=f"zpd_{arm_name}",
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
            indexed_dataset=indexed_dataset,
            indexed_indices=pr_idx,
            num_samples=probe_total_samples,
            index_split=Split.valid,
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            name=f"zpd_{arm_name}",
            split=split_str,
            path_to_cache=arm_cache,
            fim_rate=fim_rate,
            fim_spm_rate=fim_spm_rate,
            random_seed=random_seed + 1009 + 17 * arm_idx,
        )
        if is_tp_first and pr_arm_ds is not None:
            n_pr = len(pr_arm_ds)
            arm_batches: list[torch.Tensor] = []
            for s in range(zpd_cfg.probe_steps):
                base_offset = (s * dl_world_size + dl_rank) * micro_batch_size
                rows = [
                    torch.as_tensor(pr_arm_ds[(base_offset + b) % n_pr]["text"], dtype=torch.long)
                    for b in range(micro_batch_size)
                ]
                arm_batches.append(torch.stack(rows, dim=0))
            probe_batches_per_arm.append(arm_batches)

    def _assemble_eval_split(shard_ds_list: list[GPTDataset | None], target_size: int):
        if all(d is None for d in shard_ds_list):
            return [None]
        if len(shard_ds_list) == 1:
            return [shard_ds_list[0]]
        blended = _build_generic_dataset(
            BlendedDataset,
            node_uses_local_storage=node_uses_local_storage,
            datasets=shard_ds_list,
            weights=shard_weights,
            size=sum(val_sizes_per_shard) if target_size == val_samples else sum(test_sizes_per_shard),
            path_to_cache=base_cache_path,
        )
        return [blended]

    val_ds_list = _assemble_eval_split(val_shard_datasets, val_samples)
    test_ds_list = _assemble_eval_split(test_shard_datasets, test_samples)

    accelerator = Accelerator.get_accelerator()
    num_workers = 0 if accelerator in [Accelerator.mps, Accelerator.trainium] else int(class_args.get("num_workers", 2))
    pin_memory = accelerator not in [Accelerator.mps, Accelerator.trainium]

    if is_tp_first:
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

    controller = ZPDLPController(
        scheduler=scheduler,
        weights_shm=weights_shm,
        probe_batches_per_arm=probe_batches_per_arm,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
    )
    if zpd_lp_state is not None:
        controller.load_state_dict(zpd_lp_state)
    ZPDLPController.set_active(controller)

    train_iter = ZPDLPDataLoaderIterator(raw_train_dl, controller) if raw_train_dl is not None else None

    def _make_eval_loader(dataset: GPTDataset | BlendedDataset | None):
        if dataset is None:
            return None
        dl = ResumableDataLoader(
            dataset,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(dataset),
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
        f"> finished creating ZPD+LP datasets: {len(arm_names)} arms "
        f"({', '.join(f'{n}:{p:.3f}' for n, p in zip(arm_names, scheduler.get_weights()))})",
    )
    return train_iter, val_loaders, test_loaders


def get_zpd_lp_retokenized_dataloaders(
    args: TrainingArgs,
    consumed_samples: int,
    zpd_lp_state: dict[str, Any] | None = None,
) -> tuple[ZPDLPDataLoaderIterator, list[Iterable], list[Iterable]]:
    """Build dynamic `ZPD+LP` training DataLoader for `RetokenizedMegatronDataset` (`compact4k` / `bytes`)
    alongside exact baseline-matched static-blend `val` & `test` DataLoaders.
    """
    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    zpd_cfg = args.zpd_lp_args
    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    assert num_pipeline_stages == 1, "ZPD+LP curriculum requires num_pipeline_stages == 1"

    dl_world_size = ProcessGroupManager.get_data_loading_world_size() if ProcessGroupManager.is_initialized() else 1
    dl_rank = ProcessGroupManager.get_data_loading_rank() if ProcessGroupManager.is_initialized() else 0
    if global_batch_size is None:
        global_batch_size = micro_batch_size * gradient_accumulation_steps * dl_world_size

    data_prefix = class_args.get("data_prefix") or class_args.get("data_path")
    assert data_prefix is not None, "RetokenizedMegatronDataset requires `data_prefix` (or `data_path`) in class_args"
    source_tokenizer_name = class_args["source_tokenizer_name"]
    target_mode = class_args["target_mode"]
    compact_vocab_json = class_args.get("compact_vocab_json", None)
    target_tokenizer_name = class_args.get("target_tokenizer_name", args.tokenizer_args.tokenizer_name)
    sequence_length = int(class_args["sequence_length"])
    random_seed = int(class_args.get("seed", args.random_args.seed))
    eval_steps = int(class_args.get("eval_steps", 4))
    num_workers = int(class_args.get("num_workers", 4))

    split_str = str(class_args.get("split", "99,0.5,0.5"))
    parts = [float(x) for x in split_str.split(",")]
    assert len(parts) == 3, f"split must have 3 comma-separated floats, got {split_str}"
    s_tot = sum(parts)
    p_tr = parts[0] / s_tot
    p_va = parts[1] / s_tot

    eval_interval = args.training_parameters.eval_interval or args.training_parameters.num_training_steps
    train_samples = args.training_parameters.num_training_steps * global_batch_size
    val_samples = (args.training_parameters.num_training_steps // max(1, eval_interval) + 2) * eval_steps * global_batch_size
    test_samples = eval_steps * global_batch_size

    prefixes, shard_weights = _parse_megatron_blend(data_prefix)
    shard_names = _dedup_shard_names(prefixes)
    num_tiers = int(zpd_cfg.num_tiers_per_shard)
    tier_tags = _tier_labels(num_tiers)

    log_rank_0(
        logging.INFO,
        f"> building ZPD+LP RetokenizedMegatronDataset ({target_mode}, {len(prefixes)} shards x {num_tiers} tiers = "
        f"{len(prefixes) * num_tiers} arms) ...",
    )

    shared_shards = [MMapIndexedDataset(p) for p in prefixes]
    arm_names: list[str] = []
    arm_priors: list[float] = []
    arm_specs: list[tuple[str, MMapIndexedDataset, np.ndarray, np.ndarray]] = []

    for prefix, indexed_ds, s_weight, s_name in zip(prefixes, shared_shards, shard_weights, shard_names):
        n_docs = len(indexed_ds)
        tr_lo = 0
        tr_hi = min(n_docs, max(1, int(round(p_tr * n_docs))))
        va_lo = int(round(p_tr * n_docs))
        va_hi = min(n_docs, max(va_lo + 1, int(round((p_tr + p_va) * n_docs))))

        train_doc_idx = np.arange(tr_lo, tr_hi, dtype=np.int64)
        probe_doc_idx = np.arange(va_lo, va_hi, dtype=np.int64)
        if probe_doc_idx.size == 0:
            n_probe_docs = min(max(16, num_tiers * 8), max(1, train_doc_idx.size // 100))
            probe_doc_idx = train_doc_idx[-n_probe_docs:]

        if num_tiers > 1:
            tr_lens = indexed_ds.sequence_lengths[train_doc_idx]
            stride = max(1, tr_lens.shape[0] // 200_000)
            quantiles = np.quantile(tr_lens[::stride], np.linspace(0.0, 1.0, num_tiers + 1))
            train_tiers = _partition_indices_by_length_tiers(
                train_doc_idx, indexed_ds.sequence_lengths, quantiles, num_tiers
            )
            probe_tiers = _partition_indices_by_length_tiers(
                probe_doc_idx, indexed_ds.sequence_lengths, quantiles, num_tiers
            )
            tier_tok_totals = [
                float(np.sum(indexed_ds.sequence_lengths[t_arr], dtype=np.int64))
                for t_arr in train_tiers
            ]
            tot_shard_toks = max(1.0, sum(tier_tok_totals))
            tier_shares = [tok_c / tot_shard_toks for tok_c in tier_tok_totals]
        else:
            train_tiers = [train_doc_idx]
            probe_tiers = [probe_doc_idx]
            tier_shares = [1.0]

        for t_idx in range(num_tiers):
            tag = tier_tags[t_idx]
            a_name = f"{s_name}:{tag}" if tag else s_name
            arm_names.append(_sanitize_name(a_name))
            arm_priors.append(float(s_weight) * float(tier_shares[t_idx]))
            arm_specs.append((prefix, indexed_ds, train_tiers[t_idx], probe_tiers[t_idx]))

    if zpd_cfg.arm_names is not None:
        assert len(zpd_cfg.arm_names) == len(arm_names), (
            f"zpd_lp_args.arm_names length ({len(zpd_cfg.arm_names)}) must match total arms ({len(arm_names)})"
        )
        arm_names = [_sanitize_name(x) for x in zpd_cfg.arm_names]

    scheduler = SoftenedZPDLPScheduler(arm_names=arm_names, base_priors=arm_priors, cfg=zpd_cfg)
    if zpd_lp_state is not None:
        scheduler.load_state_dict(zpd_lp_state.get("scheduler"))

    caps = scheduler.get_caps()
    probe_total_samples = max(16, zpd_cfg.probe_steps * micro_batch_size * dl_world_size)

    train_arm_datasets: list[RetokenizedMegatronDataset] = []
    probe_batches_per_arm: list[list[torch.Tensor]] = []

    for arm_idx, ((prefix, indexed_ds, tr_idx, pr_idx), prior, cap) in enumerate(zip(arm_specs, arm_priors, caps)):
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
        arm_batches: list[torch.Tensor] = []
        for s in range(zpd_cfg.probe_steps):
            base_offset = (s * dl_world_size + dl_rank) * micro_batch_size
            rows = [pr_arm_ds[(base_offset + b) % n_pr]["text"] for b in range(micro_batch_size)]
            arm_batches.append(torch.stack(rows, dim=0))
        probe_batches_per_arm.append(arm_batches)

    common_eval = dict(
        data_prefix=data_prefix,
        source_tokenizer_name=source_tokenizer_name,
        target_mode=target_mode,
        sequence_length=sequence_length,
        compact_vocab_json=compact_vocab_json,
        target_tokenizer_name=target_tokenizer_name,
        shared_datasets=shared_shards,
    )
    val_ds = RetokenizedMegatronDataset(
        **common_eval, num_samples=val_samples, split_range=(p_tr, p_tr + p_va), seed=random_seed + 1, sequential=True
    )
    test_ds = RetokenizedMegatronDataset(
        **common_eval, num_samples=test_samples, split_range=(p_tr + p_va, 1.0), seed=random_seed + 2, sequential=True
    )

    accelerator = Accelerator.get_accelerator()
    eff_workers = 0 if accelerator in [Accelerator.mps, Accelerator.trainium] else num_workers
    pin_memory = accelerator not in [Accelerator.mps, Accelerator.trainium]

    dyn_train_ds = DynamicZPDLPMegatronDataset(
        arms=train_arm_datasets,
        arm_names=arm_names,
        initial_weights=scheduler.get_weights(),
        size=train_samples,
        seed=random_seed,
    )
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
        num_workers=eff_workers,
        pin_memory=pin_memory,
    )

    controller = ZPDLPController(
        scheduler=scheduler,
        weights_shm=dyn_train_ds.weights_shm,
        probe_batches_per_arm=probe_batches_per_arm,
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
    )
    if zpd_lp_state is not None:
        controller.load_state_dict(zpd_lp_state)
    ZPDLPController.set_active(controller)

    train_iter = ZPDLPDataLoaderIterator(raw_train_dl, controller)

    def _make_eval_loader(ds: RetokenizedMegatronDataset):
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
            num_workers=eff_workers,
            pin_memory=pin_memory,
        )
        return iter(dl)

    log_rank_0(
        logging.INFO,
        f"> finished creating ZPD+LP RetokenizedMegatronDataset: {len(arm_names)} arms "
        f"({', '.join(f'{n}:{p:.3f}' for n, p in zip(arm_names, scheduler.get_weights()))})",
    )
    return train_iter, [_make_eval_loader(val_ds)], [_make_eval_loader(test_ds)]
