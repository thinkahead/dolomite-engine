"""Noise-Cancelled Excess-Loss `ZPD+LP` Scheduler (`scheduler.py`) for 64-Cluster Semantic
+ Configurable Proxy Model (`nats/byte`) Auto-Curriculum.

Formulation:
  1. **Reducible Excess Loss (`nats/byte`)**:
       Delta_L_k(t) = max(0, L_student_byte(k, t) - L_proxy_byte(k, t) - margin)
     Cancels out irreducible aleatoric entropy (e.g., noisy web scrapes/hashes where both
     student and proxy incur high `nats/byte`), isolating *epistemic* learnable gap!
  2. **Noise-Cancelled Competence & ZPD Parabola**:
       p_hat_k(t) = clip_{[0.01, 0.999]}(exp(-beta * Delta_L_k(t)))
       z_k(t)     = phi_ZPD(p_hat_k(t); [band_low, band_high])
  3. **Windowed Learning Progress on Reducible Loss**:
       LP_k(t)    = clip_{[0, 1]}((Delta_L_k(t - W) - Delta_L_k(t)) / max(Delta_L_k(t - W), denom_floor))
  4. **Bounded Per-Cluster Forgetting Guard**:
       f_k(t)     = clip_{[0, 1]}(forgetting_scale * max(0, Delta_L_k(t) - min_{s < t} Delta_L_k(s)))
  5. **Within-Shard `quality_mult` Prior & Modality Macro-Budget Preservation**:
       Reallocates sampling mass within each shard / macro-modality group via a `quality_mult`-tilted
       Boltzmann distribution + exploration floor + water-filling cap, guaranteeing that Code and Math
       modalities are never squeezed by cross-modality tokenization/syntax entropy differences.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from lm_engine.training.data.megatron.zpd_lp_dataset import (
    accuracy_band_zpd_score,
    cap_and_renormalize_weights,
    infer_macro_task_group,
)

from .clustering import compute_within_shard_quality_multipliers


def excess_byte_nll_to_competence(
    student_nats_per_byte: float,
    proxy_nats_per_byte: float,
    beta: float = 1.80,
    margin_nats_per_byte: float = 0.015,
) -> float:
    """Map student vs. proxy `nats/byte` gap into noise-cancelled competence `p_hat in [0.01, 0.999]`:
      - `Delta = +0.80 nats/byte` (~3.3 nats/tok gap): `p_hat = 0.24` (hard / not yet ready)
      - `Delta = +0.38 nats/byte` (~1.6 nats/tok gap): `p_hat = 0.50` (exact peak of ZPD!)
      - `Delta = +0.12 nats/byte` (~0.5 nats/tok gap): `p_hat = 0.80` (mastering -> tapers down)
      - `Delta <= margin` (at proxy floor OR noisy web junk where student ~ proxy): `p_hat -> 0.999`
    """
    if not (math.isfinite(student_nats_per_byte) and math.isfinite(proxy_nats_per_byte)):
        return 0.50
    delta = max(0.0, float(student_nats_per_byte) - float(proxy_nats_per_byte) - float(margin_nats_per_byte))
    return float(max(0.01, min(0.999, math.exp(-float(beta) * delta))))


@dataclass
class ClusteredProxyZPDConfig:
    """Configuration for 64-Cluster Semantic + Configurable Proxy (`nats/byte`) `ZPD+LP`."""

    enabled: bool = True
    # Offline / cached semantic cluster index directory
    cluster_index_dir: Optional[str] = None
    auto_build_index_if_missing: bool = True
    total_clusters: int = 64
    clusters_per_shard: Optional[Dict[str, int] | List[int]] = None
    macro_groups_per_shard: Optional[Dict[str, str] | List[str]] = None
    embedder_model_name: str = "BAAI/bge-small-en-v1.5"
    sample_docs_per_cluster: int = 256
    proxy_docs_per_cluster: int = 32
    max_routed_docs_per_shard: Optional[int] = 250_000

    # Configurable proxy model address & low-overhead evaluation mode
    proxy_model_address: Optional[str] = None
    proxy_eval_mode: str = "cached_cluster_floors"  # "cached_cluster_floors" (0% overhead) or "online_paired_probe"
    proxy_probe_stride: int = 2  # Evaluate online proxy every `probe_interval * proxy_probe_stride` steps
    offload_proxy_to_cpu: bool = True  # Keep proxy on CPU (`0 GB` GPU VRAM) between online probes
    proxy_max_seq_len: int = 2048
    proxy_batch_size: int = 8
    http_model_name: str = "default"
    http_timeout_sec: float = 60.0
    trust_remote_code: bool = False

    # Probing cadence
    probe_interval: int = 250
    probe_steps: int = 1

    # Excess-loss ZPD + LP + Forgetting parameters
    beta: float = 1.80
    margin_nats_per_byte: float = 0.015
    acc_band_low: float = 0.20
    acc_band_high: float = 0.80
    competence_ema_alpha: float = 0.70
    lp_ema_alpha: float = 0.50
    lp_window_probes: int = 4
    excess_lp_denom_floor: float = 0.10
    lp_noise_floor: float = 1.0e-3
    forgetting_scale: float = 2.5
    normalize_signals: bool = True
    lp_weight: float = 1.0
    zpd_weight: float = 1.2
    forgetting_weight: float = 0.6

    # Simplex projection, anti-junk prior, and macro-modality budget protection
    temperature: float = 0.45
    exploration_floor: float = 0.15
    max_arm_weight_mult: float = 3.0
    max_arm_abs_cap: float = 0.65
    quality_min_mult: float = 0.35
    quality_max_mult: float = 1.15
    quality_power: float = 1.0
    preserve_shard_macro_budget: bool = True
    use_prior_weights: bool = True
    freeze_during_lr_decay: bool = True

    # Optional 2-Level Hierarchical Task Cross-Talk across macro task/modality groups
    enable_task_crosstalk: bool = False
    canonicalize_shard_macro_groups: bool = True
    crosstalk_temperature: float = 0.40
    crosstalk_exploration_floor: bool | float = 0.20
    max_macro_weight_mult: float = 2.0
    max_macro_abs_cap: float = 0.85
    crosstalk_lp_weight: float = 1.4
    crosstalk_zpd_weight: float = 1.0
    crosstalk_forgetting_weight: float = 1.6
    pre_zpd_competence_threshold: float = 0.06
    pre_zpd_damping: float = 0.35

    def __post_init__(self) -> None:
        if self.total_clusters < 1:
            raise ValueError(f"total_clusters must be >= 1, got {self.total_clusters}")
        if self.proxy_eval_mode not in ("cached_cluster_floors", "online_paired_probe"):
            raise ValueError(
                f"proxy_eval_mode must be 'cached_cluster_floors' or 'online_paired_probe', "
                f"got {self.proxy_eval_mode!r}"
            )
        if self.proxy_probe_stride < 1:
            raise ValueError(f"proxy_probe_stride must be >= 1, got {self.proxy_probe_stride}")
        if self.probe_interval < 1:
            raise ValueError(f"probe_interval must be >= 1, got {self.probe_interval}")
        if self.probe_steps < 1:
            raise ValueError(f"probe_steps must be >= 1, got {self.probe_steps}")
        if not (0.0 < self.acc_band_low < self.acc_band_high < 1.0):
            raise ValueError(f"Require 0 < acc_band_low < acc_band_high < 1, got [{self.acc_band_low}, {self.acc_band_high}]")
        if not (0.0 < self.competence_ema_alpha <= 1.0):
            raise ValueError("Require 0 < competence_ema_alpha <= 1")
        if not (0.0 < self.lp_ema_alpha <= 1.0):
            raise ValueError("Require 0 < lp_ema_alpha <= 1")
        if self.lp_window_probes < 1:
            raise ValueError("lp_window_probes must be >= 1")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if not (0.0 <= self.exploration_floor <= 0.5):
            raise ValueError("Require 0 <= exploration_floor <= 0.5")
        if self.max_arm_weight_mult < 1.0:
            raise ValueError("max_arm_weight_mult must be >= 1.0")
        if not (0.0 < self.max_arm_abs_cap <= 1.0):
            raise ValueError("Require 0 < max_arm_abs_cap <= 1.0")
        if self.crosstalk_temperature <= 0.0:
            raise ValueError("crosstalk_temperature must be > 0")
        if not (0.0 <= float(self.crosstalk_exploration_floor) <= 0.5):
            raise ValueError("Require 0 <= crosstalk_exploration_floor <= 0.5")
        if self.max_macro_weight_mult < 1.0:
            raise ValueError("max_macro_weight_mult must be >= 1.0")
        if not (0.0 < self.max_macro_abs_cap <= 1.0):
            raise ValueError("Require 0 < max_macro_abs_cap <= 1.0")

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "ClusteredProxyZPDConfig":
        if not data:
            return cls()
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown clustered_proxy_zpd_args fields: {sorted(unknown)}")
        return cls(**dict(data))


@dataclass
class ClusterArmZPDState:
    name: str
    shard_name: str
    macro_group: str
    prior: float
    quality_mult: float = 1.0
    quality_fixed: bool = False
    probes_seen: int = 0
    excess_history: deque[float] = field(default_factory=deque)
    last_student_npb: Optional[float] = None
    last_proxy_npb: Optional[float] = None
    last_excess_npb: Optional[float] = None
    min_excess_npb: Optional[float] = None
    competence_ema: float = 0.50
    lp_ema: float = 0.0
    last_raw_lp: float = 0.0
    last_norm_lp: float = 0.0
    last_raw_zpd: float = 0.0
    last_norm_zpd: float = 0.0
    last_forgetting: float = 0.0
    last_utility: float = 0.0
    weight: float = 0.0


class ClusteredProxyZPDScheduler:
    """64-Cluster Noise-Cancelled Excess-Loss `ZPD+LP` Scheduler."""

    def __init__(
        self,
        arm_names: Sequence[str],
        base_priors: Sequence[float],
        cfg: ClusteredProxyZPDConfig,
        shard_names: Optional[Sequence[str]] = None,
        macro_groups: Optional[Sequence[str]] = None,
        initial_proxy_npb: Optional[Sequence[Optional[float]]] = None,
        quality_multipliers: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        n = len(arm_names)
        if n == 0 or len(base_priors) != n:
            raise ValueError("arm_names and base_priors must have matching non-zero length")

        self.cfg = cfg
        self.arm_names = list(arm_names)

        s_names = list(shard_names) if shard_names is not None else [a.split(":")[0] for a in self.arm_names]
        raw_m_groups = list(macro_groups) if macro_groups is not None else list(s_names)
        if cfg.enable_task_crosstalk and cfg.canonicalize_shard_macro_groups and cfg.macro_groups_per_shard is None:
            m_groups = [infer_macro_task_group(g) for g in raw_m_groups]
        else:
            m_groups = raw_m_groups
        if len(s_names) != n or len(m_groups) != n:
            raise ValueError("shard_names and macro_groups must match arm_names length")

        p_sum = sum(max(0.0, float(p)) for p in base_priors)
        if p_sum <= 0.0:
            norm_priors = [1.0 / n] * n
        else:
            norm_priors = [max(0.0, float(p)) / p_sum for p in base_priors]
        eff_priors = norm_priors if cfg.use_prior_weights else [1.0 / n] * n

        # Determine initial proxy floors & within-shard quality multipliers
        init_refs: List[Optional[float]] = (
            [None if v is None else float(v) for v in initial_proxy_npb]
            if initial_proxy_npb is not None
            else [None] * n
        )
        if quality_multipliers is not None and all(q is not None for q in quality_multipliers):
            q_mults = [float(q) for q in quality_multipliers]
            q_fixed = True
        elif all(r is not None and math.isfinite(r) for r in init_refs):
            q_mults = compute_within_shard_quality_multipliers(
                shard_names_per_arm=s_names,
                ref_nats_per_byte=[float(r) for r in init_refs],
                min_mult=cfg.quality_min_mult,
                max_mult=cfg.quality_max_mult,
            )
            q_fixed = True
        else:
            q_mults = [1.0] * n
            q_fixed = False

        self.states: List[ClusterArmZPDState] = []
        for i in range(n):
            self.states.append(
                ClusterArmZPDState(
                    name=self.arm_names[i],
                    shard_name=s_names[i],
                    macro_group=m_groups[i],
                    prior=eff_priors[i],
                    quality_mult=q_mults[i],
                    quality_fixed=q_fixed,
                    excess_history=deque(maxlen=cfg.lp_window_probes + 1),
                    last_proxy_npb=init_refs[i],
                    weight=eff_priors[i],
                )
            )

        # Group indices by macro_group for fast within-modality water-filling & cross-talk
        self._group_to_indices: Dict[str, List[int]] = {}
        for idx, st in enumerate(self.states):
            self._group_to_indices.setdefault(st.macro_group, []).append(idx)
        self.last_macro_lp: Dict[str, float] = {g: 0.0 for g in self._group_to_indices}
        self.last_macro_zpd: Dict[str, float] = {g: 0.0 for g in self._group_to_indices}
        self.last_macro_utilities: Dict[str, float] = {g: 0.0 for g in self._group_to_indices}

    @property
    def is_initialized(self) -> bool:
        return any(st.probes_seen > 0 for st in self.states)

    def get_weights(self) -> List[float]:
        return [st.weight for st in self.states]

    def get_macro_group_weights(self) -> Dict[str, float]:
        return {
            g: sum(self.states[i].weight for i in idxs)
            for g, idxs in self._group_to_indices.items()
        }

    def get_caps(self) -> List[float]:
        n = len(self.states)
        if n <= 1:
            return [1.0] * n
        abs_cap = max(1.0 / n + 1.0e-6, float(self.cfg.max_arm_abs_cap))
        mult = float(self.cfg.max_arm_weight_mult)
        if self.cfg.enable_task_crosstalk and len(self._group_to_indices) > 1:
            num_groups = len(self._group_to_indices)
            macro_abs_cap = max(1.0 / num_groups + 1.0e-6, float(self.cfg.max_macro_abs_cap))
            macro_mult = float(self.cfg.max_macro_weight_mult)
            caps = [0.0] * n
            for idxs in self._group_to_indices.values():
                grp_budget = sum(self.states[i].prior for i in idxs)
                macro_cap_g = min(macro_abs_cap, max(grp_budget, macro_mult * grp_budget))
                if len(idxs) == 1:
                    caps[idxs[0]] = min(1.0, macro_cap_g)
                else:
                    for i in idxs:
                        within_prior = self.states[i].prior / max(1.0e-12, grp_budget)
                        within_cap = min(max(1.0 / len(idxs) + 1.0e-6, abs_cap), max(within_prior, mult * within_prior))
                        caps[i] = min(1.0, macro_cap_g * within_cap)
            return caps
        if not self.cfg.preserve_shard_macro_budget:
            return [min(abs_cap, max(st.prior, mult * st.prior)) for st in self.states]

        caps = [0.0] * n
        for idxs in self._group_to_indices.values():
            grp_budget = sum(self.states[i].prior for i in idxs)
            if len(idxs) == 1:
                caps[idxs[0]] = grp_budget
            else:
                for i in idxs:
                    within_prior = self.states[i].prior / max(1.0e-12, grp_budget)
                    within_cap = min(max(1.0 / len(idxs) + 1.0e-6, abs_cap), max(within_prior, mult * within_prior))
                    caps[i] = grp_budget * within_cap
        return caps

    def update(
        self,
        step: int,
        arm_losses: Sequence[float],
        arm_proxy_losses: Optional[Sequence[Optional[float]]] = None,
        freeze_weights: bool = False,
    ) -> List[float]:
        """Update scheduler from per-cluster student `nats/byte` (`arm_losses`) and optional
        paired/cached proxy `nats/byte` (`arm_proxy_losses`), returning updated simplex weights.
        """
        n = len(self.states)
        if len(arm_losses) != n:
            raise ValueError(f"Expected {n} student arm_losses (nats/byte), got {len(arm_losses)}")
        if arm_proxy_losses is not None and len(arm_proxy_losses) != n:
            raise ValueError(f"Expected {n} arm_proxy_losses (nats/byte), got {len(arm_proxy_losses)}")

        # 1. Refresh proxy reference `nats/byte` floors if supplied
        updated_any_proxy = False
        if arm_proxy_losses is not None:
            for idx, p_val in enumerate(arm_proxy_losses):
                if p_val is not None and math.isfinite(float(p_val)):
                    self.states[idx].last_proxy_npb = float(p_val)
                    updated_any_proxy = True

        # If `quality_mult` wasn't pre-calibrated offline, derive it WITHIN EACH SHARD from proxy floors!
        if updated_any_proxy and any(not st.quality_fixed for st in self.states):
            if all(st.last_proxy_npb is not None for st in self.states):
                dyn_q = compute_within_shard_quality_multipliers(
                    shard_names_per_arm=[st.shard_name for st in self.states],
                    ref_nats_per_byte=[float(st.last_proxy_npb) for st in self.states],
                    min_mult=self.cfg.quality_min_mult,
                    max_mult=self.cfg.quality_max_mult,
                )
                for st, q_val in zip(self.states, dyn_q):
                    if not st.quality_fixed:
                        st.quality_mult = float(q_val)

        # Fallback if neither offline floor nor online proxy has run yet: use within-shard 20th-percentile student floor
        fallback_floor_by_shard: Dict[str, float] = {}
        if any(st.last_proxy_npb is None for st in self.states):
            by_sh: Dict[str, List[float]] = {}
            for idx, st in enumerate(self.states):
                val = float(arm_losses[idx])
                if math.isfinite(val):
                    by_sh.setdefault(st.shard_name, []).append(val)
            for s_name, vals in by_sh.items():
                vals_sorted = sorted(vals)
                p20_idx = max(0, int(0.20 * (len(vals_sorted) - 1)))
                fallback_floor_by_shard[s_name] = max(0.10, vals_sorted[p20_idx] - 0.35)

        comp_alpha = float(self.cfg.competence_ema_alpha)
        lp_alpha = float(self.cfg.lp_ema_alpha)
        denom_floor = float(self.cfg.excess_lp_denom_floor)

        # 2. Per-cluster Excess Loss, Competence, ZPD, Windowed LP, and Bounded Forgetting
        for idx, st in enumerate(self.states):
            stu_npb = float(arm_losses[idx])
            if not math.isfinite(stu_npb):
                stu_npb = st.last_student_npb if st.last_student_npb is not None else 1.0
            ref_npb = (
                st.last_proxy_npb
                if st.last_proxy_npb is not None
                else fallback_floor_by_shard.get(st.shard_name, 0.45)
            )

            excess = max(0.0, stu_npb - float(ref_npb) - float(self.cfg.margin_nats_per_byte))
            p_inst = excess_byte_nll_to_competence(
                student_nats_per_byte=stu_npb,
                proxy_nats_per_byte=float(ref_npb),
                beta=self.cfg.beta,
                margin_nats_per_byte=self.cfg.margin_nats_per_byte,
            )

            st.probes_seen += 1
            if st.probes_seen == 1:
                st.competence_ema = p_inst
            else:
                st.competence_ema = comp_alpha * p_inst + (1.0 - comp_alpha) * st.competence_ema

            if len(st.excess_history) > 0:
                ref_excess = st.excess_history[0]
                raw_lp = min(1.0, max(0.0, (ref_excess - excess) / max(ref_excess, denom_floor)))
            else:
                raw_lp = 0.0

            st.last_raw_lp = raw_lp
            if st.probes_seen == 1:
                st.lp_ema = 0.0
            elif st.probes_seen == 2:
                st.lp_ema = raw_lp
            else:
                st.lp_ema = lp_alpha * raw_lp + (1.0 - lp_alpha) * st.lp_ema

            st.excess_history.append(excess)
            st.last_student_npb = stu_npb
            st.last_excess_npb = excess

            if st.min_excess_npb is None:
                st.min_excess_npb = excess
                forgetting = 0.0
            else:
                forgetting = min(1.0, max(0.0, float(self.cfg.forgetting_scale) * (excess - st.min_excess_npb)))
                if excess < st.min_excess_npb:
                    st.min_excess_npb = excess
            st.last_forgetting = forgetting

            st.last_raw_zpd = accuracy_band_zpd_score(
                st.competence_ema,
                band_low=self.cfg.acc_band_low,
                band_high=self.cfg.acc_band_high,
            )

        # 3. Signal normalization (within each macro-modality group if preserving budgets or cross-talking, else global)
        use_grouped_norm = self.cfg.preserve_shard_macro_budget or (
            self.cfg.enable_task_crosstalk and len(self._group_to_indices) > 1
        )
        if self.cfg.normalize_signals and n > 1:
            groups = (
                list(self._group_to_indices.values())
                if use_grouped_norm
                else [list(range(n))]
            )
            for grp_idxs in groups:
                if len(grp_idxs) <= 1:
                    i0 = grp_idxs[0]
                    self.states[i0].last_norm_lp = self.states[i0].lp_ema if self.states[i0].probes_seen >= 2 else 0.0
                    self.states[i0].last_norm_zpd = self.states[i0].last_raw_zpd
                    continue
                max_lp = max(max(self.states[i].lp_ema for i in grp_idxs), float(self.cfg.lp_noise_floor))
                max_zpd = max(max(self.states[i].last_raw_zpd for i in grp_idxs), 0.10)
                for i in grp_idxs:
                    st = self.states[i]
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

        if freeze_weights or n <= 1:
            return self.get_weights()

        # 4. Prior + `quality_mult` tilted Boltzmann softmax + exploration floor + water-filling projection
        temp = max(1.0e-3, float(self.cfg.temperature))
        eps = min(0.50, max(0.0, float(self.cfg.exploration_floor)))
        q_pow = float(self.cfg.quality_power)
        mult = float(self.cfg.max_arm_weight_mult)
        abs_cap = float(self.cfg.max_arm_abs_cap)

        if self.cfg.enable_task_crosstalk and len(self._group_to_indices) > 1:
            group_names = list(self._group_to_indices.keys())
            num_groups = len(group_names)
            intra_weights_by_group: Dict[str, List[float]] = {}
            group_priors: List[float] = []
            raw_macro_lp: List[float] = []
            raw_macro_zpd: List[float] = []
            macro_forgetting: List[float] = []

            for g_name in group_names:
                grp_idxs = self._group_to_indices[g_name]
                grp_budget = sum(self.states[i].prior for i in grp_idxs)
                group_priors.append(grp_budget)

                if len(grp_idxs) == 1 or grp_budget <= 0.0:
                    intra_w = [1.0 / len(grp_idxs)] * len(grp_idxs)
                else:
                    m_g = len(grp_idxs)
                    within_priors = [self.states[i].prior / grp_budget for i in grp_idxs]
                    scaled_u = [self.states[i].last_utility / temp for i in grp_idxs]
                    u_max = max(scaled_u)
                    tilted_exps = [
                        within_priors[pos]
                        * (max(1.0e-3, self.states[i].quality_mult) ** q_pow)
                        * math.exp(min(20.0, scaled_u[pos] - u_max))
                        for pos, i in enumerate(grp_idxs)
                    ]
                    exp_sum = sum(tilted_exps) or 1.0
                    soft_p = [e / exp_sum for e in tilted_exps]
                    floored = [(1.0 - eps) * sp + eps * wp for sp, wp in zip(soft_p, within_priors)]
                    grp_abs_cap = max(1.0 / m_g + 1.0e-6, abs_cap)
                    grp_caps = [min(grp_abs_cap, max(wp, mult * wp)) for wp in within_priors]
                    intra_w = cap_and_renormalize_weights(floored, grp_caps)

                intra_weights_by_group[g_name] = intra_w

                zpd_front = sum(w_in * self.states[i].last_raw_zpd for i, w_in in zip(grp_idxs, intra_w))
                if any(self.states[i].probes_seen >= 2 for i in grp_idxs):
                    lp_mean_g = sum(w_in * self.states[i].lp_ema for i, w_in in zip(grp_idxs, intra_w))
                    lp_max_g = max(self.states[i].lp_ema for i in grp_idxs)
                    lp_front = 0.5 * lp_mean_g + 0.5 * lp_max_g
                else:
                    lp_front = 0.0
                forget_g = max(self.states[i].last_forgetting for i in grp_idxs)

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

            ct_temp = max(1.0e-3, float(self.cfg.crosstalk_temperature))
            ct_eps = min(0.50, max(0.0, float(self.cfg.crosstalk_exploration_floor)))
            gp_sum = sum(group_priors) or 1.0
            norm_gp = [gp / gp_sum for gp in group_priors]
            scaled_mu = [mu / ct_temp for mu in macro_utilities]
            mu_max = max(scaled_mu)
            macro_exps = [gp * math.exp(min(20.0, smu - mu_max)) for gp, smu in zip(norm_gp, scaled_mu)]
            macro_exp_sum = sum(macro_exps) or 1.0
            macro_soft = [e / macro_exp_sum for e in macro_exps]
            macro_floored = [(1.0 - ct_eps) * ms + ct_eps * gp for ms, gp in zip(macro_soft, norm_gp)]
            macro_abs_cap = max(1.0 / num_groups + 1.0e-6, float(self.cfg.max_macro_abs_cap))
            macro_mult = float(self.cfg.max_macro_weight_mult)
            macro_caps = [min(macro_abs_cap, max(gp, macro_mult * gp)) for gp in norm_gp]
            macro_probs = cap_and_renormalize_weights(macro_floored, macro_caps)

            for g_name, p_task in zip(group_names, macro_probs):
                grp_idxs = self._group_to_indices[g_name]
                intra_w = intra_weights_by_group[g_name]
                for i, w_sub in zip(grp_idxs, intra_w):
                    self.states[i].weight = p_task * w_sub
        elif self.cfg.preserve_shard_macro_budget:
            for grp_idxs in self._group_to_indices.values():
                grp_budget = sum(self.states[i].prior for i in grp_idxs)
                if grp_budget <= 0.0:
                    for i in grp_idxs:
                        self.states[i].weight = 0.0
                    continue
                if len(grp_idxs) == 1:
                    self.states[grp_idxs[0]].weight = grp_budget
                    continue

                m_g = len(grp_idxs)
                within_priors = [self.states[i].prior / grp_budget for i in grp_idxs]
                scaled_u = [self.states[i].last_utility / temp for i in grp_idxs]
                u_max = max(scaled_u)
                tilted_exps = [
                    within_priors[pos]
                    * (max(1.0e-3, self.states[i].quality_mult) ** q_pow)
                    * math.exp(min(20.0, scaled_u[pos] - u_max))
                    for pos, i in enumerate(grp_idxs)
                ]
                exp_sum = sum(tilted_exps) or 1.0
                soft_p = [e / exp_sum for e in tilted_exps]
                floored = [(1.0 - eps) * sp + eps * wp for sp, wp in zip(soft_p, within_priors)]
                grp_abs_cap = max(1.0 / m_g + 1.0e-6, abs_cap)
                grp_caps = [min(grp_abs_cap, max(wp, mult * wp)) for wp in within_priors]
                projected = cap_and_renormalize_weights(floored, grp_caps)
                for i, w_sub in zip(grp_idxs, projected):
                    self.states[i].weight = grp_budget * w_sub
        else:
            scaled_u = [st.last_utility / temp for st in self.states]
            u_max = max(scaled_u)
            tilted_exps = [
                st.prior
                * (max(1.0e-3, st.quality_mult) ** q_pow)
                * math.exp(min(20.0, u - u_max))
                for st, u in zip(self.states, scaled_u)
            ]
            exp_sum = sum(tilted_exps) or 1.0
            soft_p = [e / exp_sum for e in tilted_exps]
            floored = [(1.0 - eps) * sp + eps * st.prior for sp, st in zip(soft_p, self.states)]
            projected = cap_and_renormalize_weights(floored, self.get_caps())
            for st, w_val in zip(self.states, projected):
                st.weight = w_val

        # Final numerical renormalization guard
        w_tot = sum(st.weight for st in self.states)
        if w_tot > 0.0:
            for st in self.states:
                st.weight /= w_tot

        return self.get_weights()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "scheduler_type": "ClusteredProxyZPDScheduler",
            "arm_names": list(self.arm_names),
            "states": [
                {
                    "name": st.name,
                    "shard_name": st.shard_name,
                    "macro_group": st.macro_group,
                    "prior": st.prior,
                    "quality_mult": st.quality_mult,
                    "quality_fixed": st.quality_fixed,
                    "probes_seen": st.probes_seen,
                    "excess_history": list(st.excess_history),
                    "last_student_npb": st.last_student_npb,
                    "last_proxy_npb": st.last_proxy_npb,
                    "last_excess_npb": st.last_excess_npb,
                    "min_excess_npb": st.min_excess_npb,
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

    def load_state_dict(self, payload: Optional[Mapping[str, Any]]) -> None:
        if not isinstance(payload, Mapping):
            return
        saved_states = payload.get("states")
        if not isinstance(saved_states, list):
            return
        by_name = {item.get("name"): item for item in saved_states if isinstance(item, Mapping)}
        for st in self.states:
            saved = by_name.get(st.name)
            if saved is None:
                continue
            st.quality_mult = float(saved.get("quality_mult", st.quality_mult))
            st.quality_fixed = bool(saved.get("quality_fixed", st.quality_fixed))
            st.probes_seen = int(saved.get("probes_seen", st.probes_seen))
            hist = saved.get("excess_history", [])
            st.excess_history = deque([float(x) for x in hist], maxlen=self.cfg.lp_window_probes + 1)
            st.last_student_npb = (
                None if saved.get("last_student_npb") is None else float(saved["last_student_npb"])
            )
            st.last_proxy_npb = None if saved.get("last_proxy_npb") is None else float(saved["last_proxy_npb"])
            st.last_excess_npb = (
                None if saved.get("last_excess_npb") is None else float(saved["last_excess_npb"])
            )
            st.min_excess_npb = None if saved.get("min_excess_npb") is None else float(saved["min_excess_npb"])
            st.competence_ema = float(saved.get("competence_ema", st.competence_ema))
            st.lp_ema = float(saved.get("lp_ema", st.lp_ema))
            st.last_raw_lp = float(saved.get("last_raw_lp", st.last_raw_lp))
            st.last_norm_lp = float(saved.get("last_norm_lp", st.last_norm_lp))
            st.last_raw_zpd = float(saved.get("last_raw_zpd", st.last_raw_zpd))
            st.last_norm_zpd = float(saved.get("last_norm_zpd", st.last_norm_zpd))
            st.last_forgetting = float(saved.get("last_forgetting", st.last_forgetting))
            st.last_utility = float(saved.get("last_utility", st.last_utility))
            st.weight = float(saved.get("weight", st.weight))
