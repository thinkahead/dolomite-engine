# Softened ZPD+LP Automatic Curriculum & 350M WSD Experiments in `lm_engine` (`vela-fsdp-pretrain`)

This document explains how the **Softened Zone-of-Proximal-Development + Learning-Progress (`ZPD+LP`)** automatic curriculum works inside `thinkahead/dolomite-engine` (`vela-fsdp-pretrain` branch, `lm_engine/training/`), and provides step-by-step instructions for running matched **350M Causal LM** pretraining experiments with both standard BPE (`bpe_cl100k`) and the Compact-4k learned local-convolution tokenizer (`compact4k_conv_s1`):

1. **350M `bpe_cl100k` — WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml`
2. **350M `bpe_cl100k` — WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml`
3. **350M `bpe_cl100k` — WSD + Softened `ZPD+LP` + 2-Level Task Cross-Talk:** `configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp_crosstalk.yml`
4. **350M `compact4k_conv_s1` — WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml`
5. **350M `compact4k_conv_s1` — WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml`
6. **350M `compact4k_conv_s1` — WSD + Softened `ZPD+LP` + 2-Level Task Cross-Talk:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp_crosstalk.yml`

*(Ported 400M anchor configs are also provided in `configs/learned_tokenizer/lt_400M_{bpe_cl100k,compact4k_conv_s1}.yml`, and the 64-Cluster Semantic + Proxy `nats/byte` + Task Cross-Talk extension lives in `experiments/auto-curriculum/`.)*

---

## 1. How the Softened `ZPD+LP` Automatic Curriculum Works

### 1.1 Motivation & Anti-Collapse Design (`Soft Flat-M`)
Static pretraining mixtures allocate fixed sampling ratios throughout training, spending substantial compute on:
- **Already-mastered patterns** (repetitive syntax, boilerplate, or easy shards where held-out loss has plateaued), and
- **Currently intractable or noisy tokens** (advanced mathematical derivations before foundational representations form, or high-entropy web noise).

Naive dynamic curricula suffer from two classic failure modes:
1. **Hard-gating starvation:** Locking harder arms at zero weight starves cross-domain transfer and delays circuit formation.
2. **Relative-forgetting softmax ping-pong:** Using relative regression $(\mathcal{L}_i - \mathcal{L}_i^{\min}) / \mathcal{L}_i^{\min}$ causes tiny validation jitter on a low-loss arm (e.g., `0.005 -> 0.030`) to explode its utility, seizing 80–95% of the batch and oscillating between arms.

Our **Softened `ZPD+LP` (`v2 Soft Flat-M`)** formulation eliminates both failure modes:
- Every arm starts **unlocked at Step 0** at its exact corpus token-mass prior $\pi_i$ ($\sum_{i=1}^M \pi_i = 1$).
- Held-out arm utilities combine **windowed relative Learning Progress**, **domain-entropy-invariant Token-Probability-Band ZPD**, and a **bounded absolute forgetting guard**.
- Sampling weights are updated via a **prior-tilted Boltzmann distribution**, mixed with an **exploration floor**, and projected onto a **water-filling per-arm cap** so no arm ever collapses to zero or hijacks the batch.

```mermaid
flowchart LR
    A["Disjoint Val Splits per Arm\n(M = Shards × Length Tiers)"] -->|"Every probe_interval steps\n(no_grad, <0.8% wall-clock)"| B["ModelWrapper Eval Probe\nMean NLL L_i(t) + Token Band ZPD z_i(t)"]
    B -->|"All-Reduce across DP Ranks"| C["SoftenedZPDLPScheduler\nu_i = w_lp·LP_i + w_zpd·ZPD_i + w_f·Forget_i"]
    C -->|"Prior-Tilted Softmax +\n15% Floor + Water-Filling Cap"| D["OS Shared Memory\nweights_shm (share_memory_)"]
    D -->|"Zero-Copy Read on Every idx"| E["DynamicZPDLPMegatronDataset\n(Persistent DataLoader Workers)"]
```

---

### 1.2 Arm Construction: Domain Shards & Intra-Shard Complexity Tiers (`num_tiers_per_shard`)
Given a Megatron blend `[w_0, prefix_0, w_1, prefix_1, ...]` with normalized shard weights $s_1, \dots, s_S$:
- **Per-shard arms (`num_tiers_per_shard: 1`):** Each `.bin/.idx` shard is one curriculum arm ($M = S$, prior $\pi_s = s_s$). Use this when your config already lists many fine-grained domain/difficulty shards.
- **Stratified shard $\times$ complexity tiers (`num_tiers_per_shard: K > 1`, default `3`):** On coarse blends (such as the 4-shard `granite-4-cmix-FULL` mix: `0.35 web_0 + 0.35 web_1 + 0.15 megamath + 0.15 finemath`), each shard's training and validation `.idx` document-length arrays are partitioned into $K$ disjoint quantile tiers (`easy`, `medium`, `hard` for $K=3$, giving $M = 4 \times 3 = 12$ arms) with **zero extra `.bin` disk usage**. Each `(shard s, tier k)` arm receives exact token-mass prior:
  $$\pi_{s,k} = s_s \cdot \frac{\sum_{d \in \mathcal{D}_{s,k}^{\text{train}}} \text{len}(d)}{\sum_{d \in \mathcal{D}_{s}^{\text{train}}} \text{len}(d)}$$
  so at Step 0 the curriculum reproduces the baseline's exact token distribution.
- **Supported Datasets:** Works natively with **both** `MegatronDataset` (standard pre-tokenized `.bin/.idx` shards) and `RetokenizedMegatronDataset` (zero-disk on-the-fly LUT retokenization for `compact4k_conv_s1` and `bytes`).

---

### 1.3 Mathematical Formulation of `SoftenedZPDLPScheduler`

Every `probe_interval` training steps (default `250`), `ZPDLPController.probe_and_update` switches the model to `eval()` and runs `probe_steps` (default `2`) `torch.no_grad()` micro-batches per DP rank on each arm's **disjoint validation split** (`Split.valid`) at the exact training `(micro_batch_size, sequence_length)` shape (preventing `torch.compile` recompilation). Across DP ranks, `all_reduce` aggregates each arm's mean per-token NLL $\mathcal{L}_i(t)$ and mean token-band ZPD score $z_i(t)$.

#### Signal 1: Windowed Relative Learning Progress ($\tilde{\Delta}_i \in [0, 1]$)
Relative NLL improvement is measured over a sliding history deque of $W = \texttt{lp\_window\_probes}$ probes (default `4` probes = `1,000` steps) and smoothed with an exponential moving average ($\alpha = \texttt{lp\_ema\_alpha} = 0.5$):
$$\text{LP}_i^{\text{raw}}(t) = \text{clip}_{[0, 1]}\!\left(\frac{\mathcal{L}_i(t - W) - \mathcal{L}_i(t)}{\max(\mathcal{L}_i(t - W),\; 10^{-4})}\right), \qquad \bar{\Delta}_i(t) = \alpha\,\text{LP}_i^{\text{raw}}(t) + (1 - \alpha)\,\bar{\Delta}_i(t - 1)$$
*(At the first probe, $\bar{\Delta}_i = 0$; at the second probe, $\bar{\Delta}_i$ initializes directly to $\text{LP}_i^{\text{raw}}$.)*

#### Signal 2: Token-Probability-Band ZPD Score ($\tilde{z}_i \in [0, 1]$)
Open-ended web text ($\sim 2.9$ nats/tok floor) and LaTeX math ($\sim 1.2$ nats/tok floor) have very different irreducible entropies, so raw NLL thresholds conflate domain entropy with learnability. With `zpd_mode: token_prob_band` (default), `_maybe_compute_zpd_probe_score` in `lm_engine/training/model_wrapper/base.py` computes per-token model confidence $p_\tau = \exp(-\ell_\tau) \in (0, 1]$ in 2,048-token `fp32` chunks (`<0.85 GB` temporary VRAM, `@torch._dynamo.disable`d so training graphs have zero overhead) and evaluates a smooth Zone-of-Proximal-Development curve over $[b_{\text{lo}}, b_{\text{hi}}] = [0.15, 0.85]$ with midpoint $m = \frac{1}{2}(b_{\text{lo}} + b_{\text{hi}}) = 0.50$ and half-width $h = \frac{1}{2}(b_{\text{hi}} - b_{\text{lo}}) = 0.35$:
$$\phi_{\text{ZPD}}(p) = \begin{cases}
1 - \frac{1}{2}\left(\frac{p - m}{h}\right)^2 & \text{if } b_{\text{lo}} \le p \le b_{\text{hi}} \quad (\text{peaks at } 1.0 \text{ for } p=0.50,\; \ge 0.5 \text{ across band}) \\[4pt]
\frac{1}{2}\,\frac{p}{b_{\text{lo}}} & \text{if } p < b_{\text{lo}} \quad (\text{currently intractable / aleatoric noise} \to 0) \\[4pt]
\frac{1}{2}\,\frac{1 - p}{1 - b_{\text{hi}}} & \text{if } p > b_{\text{hi}} \quad (\text{already mastered syntax / boilerplate} \to 0)
\end{cases}$$
Averaging $\phi_{\text{ZPD}}(p_\tau)$ over all valid tokens in arm $i$'s probe batches yields $z_i(t) \in [0, 1]$, directly measuring the density of tokens currently sitting at the model's **edge of learnability** without domain-specific magic constants. *(An alternative scalar mode `zpd_mode: nll_competence` maps $c_i = \exp(-\texttt{nll\_slope}\cdot\max(0, \mathcal{L}_i - \texttt{nll\_baseline}))$ through $\phi_{\text{ZPD}}$.)*

#### Cross-Arm Scale Normalization (`normalize_signals: true`)
To keep Learning Progress and ZPD balanced across both early liftoff (large NLL drops) and late pretraining (smaller NLL drops), both signals are normalized across the $M$ arms:
$$\tilde{\Delta}_i(t) = \min\!\left(1,\; \frac{\bar{\Delta}_i(t)}{\max(\max_j \bar{\Delta}_j(t),\; \epsilon_{\text{LP}})}\right), \qquad \tilde{z}_i(t) = \min\!\left(1,\; \frac{z_i(t)}{\max(\max_j z_j(t),\; 0.10)}\right)$$
where $\epsilon_{\text{LP}} = \texttt{lp\_noise\_floor} = 10^{-3}$ prevents amplifying pure evaluation noise when all arms are flat.

#### Signal 3: Bounded Absolute Forgetting Guard ($f_i \in [0, 1]$)
Each arm tracks its best held-out loss achieved so far, $\mathcal{L}_i^{\min}(t) = \min_{s \le t} \mathcal{L}_i(s)$, and computes:
$$f_i(t) = \min\!\big(1.0,\; \max(0.0,\; \mathcal{L}_i(t) - \mathcal{L}_i^{\min}(t - 1))\big)$$
Because $f_i(t)$ is measured in absolute nats and clamped to $[0, 1]$, small fluctuations on low-NLL arms remain tiny ($\le 0.03$), while genuine regression smoothly restores sampling weight.

#### Composite Utility, Prior-Tilted Softmax & Water-Filling Simplex Projection
1. **Utility:**
   $$u_i(t) = w_{\text{LP}}\,\tilde{\Delta}_i(t) + w_{\text{ZPD}}\,\tilde{z}_i(t) + w_{\text{forget}}\,f_i(t) \qquad (\text{defaults: } 1.0,\; 1.0,\; 0.5)$$
2. **Prior-Tilted Softmax** (temperature $\tau = \texttt{temperature} = 0.6$, or uniform prior $1/M$ if `use_prior_weights: false`):
   $$q_i(t) = \frac{\pi_i \exp(u_i(t) / \tau)}{\sum_{j=1}^M \pi_j \exp(u_j(t) / \tau)}$$
3. **Exploration Floor** ($\varepsilon = \texttt{exploration\_floor} = 0.15$):
   $$\tilde{w}_i(t) = (1 - \varepsilon)\,q_i(t) + \varepsilon\,\pi_i$$
4. **Iterative Water-Filling Cap (`cap_and_renormalize_weights`):** Projects $\tilde{w}(t)$ onto $\{w \ge 0 : \sum_i w_i = 1,\; w_i \le c_i\}$ where each arm's cap is:
   $$c_i = \min\!\big(\texttt{max\_arm\_abs\_cap},\; \max(\pi_i,\; \texttt{max\_arm\_weight\_mult}\cdot \pi_i)\big) \qquad (\text{defaults: } 0.65,\; 2.5\times)$$
   Arms exceeding $c_i$ are clamped to $c_i$ and excess mass is redistributed proportionally across uncapped arms until convergence. Because uncapped arms are only scaled upward ($\ge 1\times$), **every arm strictly satisfies $\varepsilon\,\pi_i \le w_i(t) \le c_i$** throughout training.

#### Optional 2-Level Hierarchical Task Cross-Talk (`enable_task_crosstalk: true`)
When pretraining across distinct macro domains that differ in shard count and developmental readiness—such as `granite-4-cmix-FULL` (`0.35 web-nemotron-cc-hq-p2_0 + 0.35 web-nemotron-cc-hq-p2_1 + 0.15 megamath-web-pro_0 + 0.15 finemath-3plus-rewritten_0`)—setting `enable_task_crosstalk: true` activates a **2-level hierarchical curriculum** (adapted from `projects/minion` `cross_task_zpd_lp`):
1. **Canonical Task Grouping (`infer_macro_task_group`):** Multi-shard splits of the same corpus are automatically merged into canonical macro tasks (`web-nemotron-cc-hq-p2` at $\Pi_{\text{web}} = 0.70$, `megamath-web-pro` at $\Pi_{\text{megamath}} = 0.15$, `finemath-3plus-rewritten` at $\Pi_{\text{finemath}} = 0.15$; or `corpus::t* -> corpus` on COS `IBMDataset`), or explicitly overridden via `macro_groups`.
2. **Level 1 — Intra-Task Tier Allocation $P(i \mid g)$:** Within each macro task $g$, sub-arms $i \in \mathcal{A}_g$ compete via within-group normalized `ZPD + LP + Forgetting`, prior-tilted around $\pi_i / \Pi_g$ with `exploration_floor` and water-filling caps.
3. **Level 2 — Cross-Task Frontier Allocation $P(g)$:** Across macro tasks $g \in \{1, \dots, G\}$, each task summarizes its active frontier learnability:
   $$\text{ZPD}_{\text{front}}(g) = \sum_{i \in \mathcal{A}_g} P(i \mid g)\,z_i(t), \qquad \text{LP}_{\text{front}}(g) = \frac{1}{2}\sum_{i \in \mathcal{A}_g} P(i \mid g)\,\bar{\Delta}_i(t) + \frac{1}{2}\max_{i \in \mathcal{A}_g}\bar{\Delta}_i(t), \qquad \text{Forget}_{\max}(g) = \max_{i \in \mathcal{A}_g} f_i(t)$$
   (damping $\text{ZPD}_{\text{front}}(g)$ by `pre_zpd_damping` when a task's competence is still below `pre_zpd_competence_threshold` with near-zero LP). Prior-tilted Boltzmann weights around $\Pi_g$ (`crosstalk_temperature: 0.45`) are mixed with `crosstalk_exploration_floor: 0.20` and water-fill capped by `max_macro_weight_mult: 2.0`, yielding final hierarchical weights $w_i(t) = P(g(i)) \cdot P(i \mid g(i))$.
   - Early in pretraining, foundational web prose + accessible `finemath` expand while harder `megamath` is pre-ZPD; mid-training, as web prose plateaus and mathematical derivations enter the `[0.15, 0.85]` ZPD band with steep relative LP, total math share (`finemath + megamath`) smoothly expands from `30%` up to `45%–60%` while `forgetting` + `crosstalk_exploration_floor` protect web perplexity.

---

### 1.4 Distributed Runtime, Shared-Memory Workers & Checkpointing
- **Zero-Copy Worker Updates (`DynamicZPDLPMegatronDataset`):** `weights_shm` is allocated in OS shared memory (`torch.Tensor.share_memory_()`). On each sample `idx`, persistent forked `DataLoader` workers hash `(idx, seed)` with deterministic `SplitMix64` into $u \in [0, 1)$ and binary-search the live `weights_shm` CDF — switching sampling probabilities immediately after every probe with **zero** DataLoader rebuilds or IPC locks.
- **100% Apples-to-Apples `val/loss` & `val/bpb`:** Standard `eval_interval` validation and final `test` evaluation always run on the **unmodified static-blend validation/test datasets**, so `val/loss` and `val/bpb` curves are directly comparable between static WSD baselines and `ZPD+LP` runs.
- **WSD Cooldown Weight Freeze (`freeze_during_lr_decay: true`):** During the WSD constant-LR plateau (`num_constant_steps`), inter-probe NLL drops reflect genuine data learnability without LR-decay confounding. Once `global_step > num_warmup_steps + num_constant_steps` (the final 10% cooldown), `ZPDLPController` automatically freezes $w(t)$ (`FROZEN` in logs) while continuing probe telemetry.
- **Preemption-Safe Checkpointing:** `train.py` saves `metadata["zpd_lp_state"]` (full `SoftenedZPDLPScheduler` history deques, `min_loss`, `lp_ema`, current weights, and total sampled arm counts) inside each checkpoint's `metadata.json` and restores it automatically on resume.

---

### 1.5 `zpd_lp_args` YAML Reference

| Field | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `enabled` | `bool` | `false` | Enable dynamic Softened `ZPD+LP` curriculum on `MegatronDataset` or `RetokenizedMegatronDataset` |
| `num_tiers_per_shard` | `int` | `1` | Document-length quantile complexity tiers per shard (`1` = per-shard arms; `3` = `easy`/`medium`/`hard`) |
| `arm_names` | `list[str] \| null` | `null` | Optional custom arm names (auto-derived as `<shard>:<tier>` when `null`) |
| `probe_interval` | `int` | `250` | Optimization steps between held-out arm probes and weight updates |
| `probe_steps` | `int` | `2` | Held-out validation micro-batches per DP rank evaluated per arm at each probe |
| `zpd_mode` | `str` | `"token_prob_band"` | `"token_prob_band"` (per-token confidence parabola) or `"nll_competence"` (scalar NLL mapping) |
| `acc_band_low` / `acc_band_high` | `float` | `0.15` / `0.85` | ZPD confidence band $[b_{\text{lo}}, b_{\text{hi}}]$, peaking at midpoint $0.5(b_{\text{lo}} + b_{\text{hi}})$ |
| `lp_ema_alpha` | `float` | `0.5` | EMA smoothing factor $\alpha$ for windowed relative learning progress |
| `lp_window_probes` | `int` | `4` | Sliding window $W$ (in probes) for relative NLL improvement |
| `lp_noise_floor` | `float` | `0.001` | Denominator floor $\epsilon_{\text{LP}}$ during cross-arm LP normalization |
| `normalize_signals` | `bool` | `true` | Normalize $\bar{\Delta}_i$ and $z_i$ across arms to $[0, 1]$ |
| `lp_weight` / `zpd_weight` / `forgetting_weight` | `float` | `1.0` / `1.0` / `0.5` | Utility weights $(w_{\text{LP}}, w_{\text{ZPD}}, w_{\text{forget}})$ |
| `temperature` | `float` | `0.6` | Softmax temperature $\tau$ |
| `exploration_floor` | `float` | `0.15` | Minimum prior-anchored mixture fraction $\varepsilon$ |
| `max_arm_weight_mult` | `float` | `2.5` | Per-arm cap multiplier relative to base prior ($c_i \le 2.5\,\pi_i$) |
| `max_arm_abs_cap` | `float` | `0.65` | Absolute upper cap on any single arm's sampling probability |
| `use_prior_weights` | `bool` | `true` | Tilt softmax and floor around corpus token-mass priors $\pi_i$ (`false` = uniform $1/M$) |
| `freeze_during_lr_decay` | `bool` | `false` | Freeze sampling weights once `global_step > num_warmup_steps + num_constant_steps` (`true` in 350M configs) |
| `enable_task_crosstalk` | `bool` | `false` | Enable 2-level hierarchical Task Cross-Talk across canonical macro task/domain groups |
| `macro_groups` | `list[str] \| null` | `null` | Optional explicit macro task group per arm (auto-inferred via `infer_macro_task_group` when `null`) |
| `crosstalk_temperature` | `float` | `0.45` | Macro-task Boltzmann softmax temperature $\tau_{\text{ct}}$ |
| `crosstalk_exploration_floor` | `float` | `0.20` | Minimum macro-task prior-anchored fraction $\varepsilon_{\text{ct}}$ |
| `max_macro_weight_mult` / `max_macro_abs_cap` | `float` | `2.0` / `0.85` | Water-filling macro-task cap $P(g) \le \min(\text{abs\_cap},\; \text{mult}\cdot\Pi_g)$ |
| `arm_ref_losses` | `list[float] \| null` | `null` | Optional per-arm reference/proxy NLL floors for `zpd_mode: "excess_nll"` |
| `cluster_index_dir` | `str \| null` | `null` | Optional 64-cluster semantic router + proxy-floor index dir for COS/Parquet `FSDPDataset` / `IBMDataset` (`0` PVC shard files, `0` GPU proxy) |
| `apply_cluster_quality_mult` | `bool` | `true` | Apply within-shard RHO-1/Mindermann `quality_mult` from `cluster64_proxy_meta.json` when `cluster_index_dir` is set |
| `use_cluster_ref_floors` | `bool` | `true` | Auto-populate `arm_ref_losses` + `zpd_mode: "excess_nll"` from `cluster64_proxy_meta.json` `ref_nats_per_byte` floors on COS `strata` |

### 1.6 Matched 6-Policy Benchmark on `granite-4-cmix-FULL` (`Web + MegaMath + FineMath`)

On a matched H200 `granite-4-cmix-FULL` pretraining benchmark (`84.94M` GPT, `600` steps = `9.83M` tokens/arm, WSD schedule, identical initial weights):
- **Zero-Proxy Task Cross-Talk (`dolomite_crosstalk12`, `enable_task_crosstalk: true`):** Automatically orders pedagogical `FineMath-3+` (`28.3%`) ahead of harder `MegaMath-Web-Pro` (`22.3%`) while preserving `49.5%` `Web`, lowering equal-task `Macro-3 BPB` (`2.0888 -> 2.0568`) and `Math Mean BPB` (`2.1343 -> 2.0720`) without collapsing `Web` (unlike uniform-`1/M` raw-NLL bucketing, which starves `Web` to `15.8%` and degrades blended PPL by `+6.5%`).
- **Semantic Clusters + `400M@32B` Proxy `nats/byte` + Task Cross-Talk (`experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_crosstalk.yml`):** Achieves **`1.9224` blended BPB (`340.3` PPL, `-29.0%` PPL vs. static `479.1` and `-19.7%` vs. siloed `423.8`)**, winning across every domain simultaneously (`Web: 1.9977 -> 1.9075`, `FineMath: 2.1789 -> 1.9879`, `MegaMath: 2.0897 -> 1.9267`). See `experiments/auto-curriculum/README.md` (Section 5.5) for full details.

---

## 2. 350M Architecture & Learning-Rate Scaling from the 400M Anchors

Both 350M model families scale depth cleanly from their validated 400M anchors at fixed width (`d=1024`, `I=4096` SwiGLU, `16` heads, `rope_dim=64`):

| Hyperparameter | 400M `bpe_cl100k` | **350M `bpe_cl100k`** | 400M `compact4k_conv_s1` | **350M `compact4k_conv_s1`** |
| :--- | :---: | :---: | :---: | :---: |
| `model_type` | `gpt_base` | **`gpt_base`** | `learned_tokenizer` | **`learned_tokenizer`** |
| Tokenizer (`vocab_size`) | `granite-4.0-tiktoken` (`100,352`) | **`100,352`** | `compact4k` (`4,096`, `d_local=512`) | **`4,096` (`d_local=512`)** |
| Local Conv Stack | — | — | `enc=2, dec=1, k=5, s=1` (`5.78M`) | **`enc=2, dec=1, k=5, s=1` (`5.78M`)** |
| `num_layers` (`d=1024, I=4096`) | `18` | **`15`** | `23` | **`20`** |
| Tied Embedding Params | `102.76M` | **`102.76M`** | `2.10M` | **`2.10M`** |
| Non-Embedding Backbone Params | `302.03M` | **`251.69M`** | `385.92M` | **`335.59M`** |
| **Total Unique Params** | **`404.79M`** | **`354.45M`** | **`393.80M`** | **`343.46M`** |
| Global Batch (`seq_len=4096`) | `524,288` tok/step | **`524,288` tok/step** | `786,432` pcs/step (`2.62 MB`) | **`786,432` pcs/step (`2.62 MB`)** |
| **Peak Learning Rate (`lr`)** | `1.0e-3` (`0.0010`) | **`1.1e-3` (`0.0011`)** | `1.0e-3` (`0.0010`) | **`1.1e-3` (`0.0011`)** |

### Peak LR Scaling (`0.0010` $\to$ `0.0011`)
Following inverse-square-root non-embedding backbone scaling ($\eta \propto N_{\text{bb}}^{-0.5}$, calibrated across our 400M `1.0e-3` and 1B `6.0e-4` anchors at matched global batch size):
- **`bpe_cl100k` (18L $\to$ 15L):** $1.0 \times 10^{-3} \sqrt{302.03\text{M} / 251.69\text{M}} = 1.0954 \times 10^{-3} \approx \mathbf{0.0011}$
- **`compact4k_conv_s1` (23L $\to$ 20L):** $1.0 \times 10^{-3} \sqrt{385.92\text{M} / 335.59\text{M}} = 1.0724 \times 10^{-3} \approx \mathbf{0.0011}$
- *(If changing global batch size $B$ tokens/step without `AUTO_SCALE_GA=1`, scale `lr` by $\sqrt{B / B_{\text{ref}}}$.)*

---

## 3. Native WSD (Warmup–Stable–Decay) Schedule

WSD is natively supported in `lm_engine/training/optimization/lr_scheduler/cosine.py` (`CosineScheduler`) via `num_constant_steps`:

```yaml
lr_scheduler_args:
  lr_decay_style: cosine        # "cosine" (WSD w/ cosine cooldown), "linear" (WSD w/ linear cooldown), or "constant"
  lr_decay_factor: 0.1          # final min_lr = lr_decay_factor * lr (0.1 -> 1.1e-4)
  num_warmup_steps: 2000        # Phase 1 (Warmup): linear ramp 0 -> 1.1e-3
  num_constant_steps: 52963     # Phase 2 (Stable): constant plateau at 1.1e-3 (50300 for compact4k_conv_s1)
  num_decay_steps: 6107         # Phase 3 (Decay):  final 10% cooldown 1.1e-3 -> 1.1e-4 (5811 for compact4k_conv_s1)
```

Always verify `num_warmup_steps + num_constant_steps + num_decay_steps == training_parameters.num_training_steps`.

---

## 4. Step-by-Step Instructions to Run Experiments

### Step 0: Environment & Pre-Flight Test Suite
```bash
cd /path/to/dolomite-engine   # checked out on `zpd-lp-compact4k` / `vela-fsdp-pretrain`
source /proj/dmfexp/nima/Code/nanoGPT-og/.venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Verify all config schemas, Megatron builders, Compact-4k causality, and ZPD+LP integration tests
pytest tests/configs_test.py tests/megatron_data_test.py tests/zpd_lp_and_compact4k_test.py -v
```

Before launching full 32B-token production runs under your own account, update `data_cache_path` (for `MegatronDataset`), `save_args.save_path`, `load_args.load_path`, and `logging_args.wandb_args` to writable paths under `/proj/dmfexp/$USER/...`.

### Step 1: Launch on BlueVela SLURM (`gpu-low` or `gpu-mid`, `--account=slurm_grp_ebm`)
```bash
# 1. 350M cl100k BPE — WSD Static Baseline vs. Softened ZPD+LP vs. ZPD+LP + Task Cross-Talk (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp_crosstalk.yml 8 1 gpu-low

# 2. 350M Compact-4k Conv (s=1) — WSD Static Baseline vs. Softened ZPD+LP vs. ZPD+LP + Task Cross-Talk (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp_crosstalk.yml 8 1 gpu-low
```
- `scripts/bluevela/pretrain_vela.sbatch` sets `#SBATCH --requeue` and resumes automatically from `latest_checkpointed_iteration.json` if preempted on `gpu-low` (while starting cleanly from iteration 0 when `save_path` is empty).
- If running on fewer than 8 GPUs (e.g., 4 or 2 GPUs), set `AUTO_SCALE_GA=1` before calling `submit_vela.sh` to scale `gradient_accumulation_steps` automatically and preserve the exact global token batch size.

### Step 2: Direct `torchrun` Invocation (Interactive / Non-SLURM Node)
```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    -m lm_engine.training.train \
    --config configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml
```

### Step 3: Monitoring W&B Telemetry & Unsharding Checkpoints
- **Apples-to-Apples Validation Metrics:** Compare `val/loss` and `val/bpb` (bits-per-byte) across baseline and `ZPD+LP` runs.
- **Curriculum Diagnostics (logged under `zpd_lp/` every `probe_interval` steps):**
  - `zpd_lp/weight/<arm>` & `zpd_lp/sampled_frac/<arm>`: live target vs. empirical arm sampling probabilities
  - `zpd_lp/loss/<arm>`, `zpd_lp/lp/<arm>`, `zpd_lp/zpd/<arm>`, `zpd_lp/forgetting/<arm>`, `zpd_lp/utility/<arm>`
  - `zpd_lp/macro_probe_loss`, `zpd_lp/prior_weighted_probe_loss`, `zpd_lp/probe_time_sec`
- **Unsharding for HuggingFace / Downstream Eval:**
  ```bash
  python -m lm_engine.training.unshard --config unshard_config.yml
  ```
  For `compact4k_conv_s1` checkpoints, load the exact training-matched LUT tokenizer via `from lm_engine.tokenizers import load_eval_tokenizer`.
