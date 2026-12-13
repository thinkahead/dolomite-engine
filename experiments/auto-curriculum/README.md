# Softened ZPD+LP Automatic Curriculum & 350M WSD Experiments in `lm_engine` (`vela-fsdp-pretrain`)

This document explains how the **Softened Zone-of-Proximal-Development + Learning-Progress (`ZPD+LP`)** automatic curriculum works inside `thinkahead/dolomite-engine` (`vela-fsdp-pretrain` branch, `lm_engine/training/`), and provides step-by-step instructions for running matched **350M Causal LM** pretraining experiments with both standard BPE (`bpe_cl100k`) and the Compact-4k learned local-convolution tokenizer (`compact4k_conv_s1`):

1. **350M `bpe_cl100k` — WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml`
2. **350M `bpe_cl100k` — WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml`
3. **350M `compact4k_conv_s1` — WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml`
4. **350M `compact4k_conv_s1` — WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml`

*(Ported 400M anchor configs are also provided in `configs/learned_tokenizer/lt_400M_{bpe_cl100k,compact4k_conv_s1}.yml`.)*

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
# 1. 350M cl100k BPE — WSD Static Baseline vs. Softened ZPD+LP (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml 8 1 gpu-low

# 2. 350M Compact-4k Conv (s=1) — WSD Static Baseline vs. Softened ZPD+LP (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml 8 1 gpu-low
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

---

## 5. 64-Cluster Semantic (`BAAI/bge-small-en-v1.5`) + Configurable Proxy (`nats/byte`) `ZPD+LP`

While length-stratified Softened `ZPD+LP` (`num_tiers_per_shard: 3`, 12 arms) improves over static mixtures without extra models, **surface document length + raw student NLL** still faces two fundamental limits on noisy web corpora:

1. **Aleatoric Entropy Inversion:** Short broken scrapes, server error logs, random hashes, and noisy forum threads exhibit high irreducible cross-entropy (`~0.72–0.79 nats/byte` even for a 32B-pretrained 400M model), causing raw-NLL curricula to mistake unlearnable web junk for "hard learnable concepts".
2. **Coarse Intra-Shard Topic Mixing:** A single `Nemotron-CC HQ` shard blends clean encyclopedic science, finance, medicine, and software engineering together with casual chat/forum scrapes.

To solve both cleanly—while keeping `lm_engine/` untouched—`experiments/auto-curriculum/` provides a standalone, modular **64-Cluster Semantic + Configurable Proxy (`nats/byte`) `ZPD+LP`** package (`clustered_proxy_zpd/`).

### 5.1 Architecture & Mathematical Formulation

```mermaid
flowchart LR
    A["Megatron Shards (.bin/.idx)\nweb_0, web_1, megamath, finemath, code"] -->|"BAAI/bge-small-en-v1.5\nSpherical K-Means + FastHashedClusterRouter"| B["64 Semantic Cluster Arms\ndoc_cluster_ids_<shard>.uint8\nExact Token-Mass Priors pi_{s,k}"]
    P["Configurable Proxy Address\n• Local dolomite / HF ckpt\n• HTTP vLLM /v1/completions\n• Cached JSON floors (0% cost)"] -->|"Tokenizer-Agnostic\nnats/byte"| C["Excess Loss (nats/byte)\nDelta L_k = max(0, L_stu - L_proxy - m)"]
    B -->|"Held-Out Probe\nStudent nats/byte"| C
    C -->|"Competence p_k = exp(-beta Delta L_k)\n+ Windowed Excess LP + Forget Guard\n+ Within-Shard quality_mult"| D["ClusteredProxyZPDScheduler\nModality Budget Preserved"]
    D -->|"OS Shared Memory\nweights_shm"| E["DynamicZPDLPMegatronDataset\n(MegatronDataset & Compact-4k)"]
```

- **Tokenizer-Agnostic `nats/byte` Normalization:** Both student probe loss and proxy loss are converted into **exact nats per UTF-8 byte** ($\text{total\_nll\_nats} / \text{total\_utf8\_bytes}$). Because $-\log P(\text{string } x) / \|\text{UTF8}(x)\|_1$ is invariant to vocabulary segmentation, **the proxy model does NOT need to share the student's tokenizer** (e.g., a `400M bpe_cl100k` proxy can guide a `350M compact4k_conv_s1` scratch student, or vice versa, or use an external Qwen/Llama vLLM server!).
- **Noise-Cancelled Reducible Excess Loss & Competence:**
  $$\Delta\mathcal{L}_k^{\text{byte}}(t) = \max\!\Big(0,\; \mathcal{L}_{\text{student}}^{\text{byte}}(k, t) - \mathcal{L}_{\text{proxy}}^{\text{byte}}(k, t) - m\Big), \qquad \hat{p}_k(t) = \exp\!\big(-\beta\,\Delta\mathcal{L}_k^{\text{byte}}(t)\big)$$
  Noisy web junk where both student and proxy incur high loss yields $\Delta\mathcal{L}_k^{\text{byte}} \approx 0 \implies \hat{p}_k \to 1 \implies \phi_{\text{ZPD}}(\hat{p}_k) \to 0$, whereas clean structured STEM/encyclopedia clusters with large learnable gaps sit right inside the ZPD peak ($\hat{p}_k \in [0.20, 0.80]$) and register positive **windowed reducible-loss Learning Progress**.
- **Critical Modality Invariant — Within-Shard `quality_mult` & Optional 2-Level Task Cross-Talk (`enable_task_crosstalk`):**
  Following `Mindermann et al. / RHO-1`, high-irreducible-noise outlier clusters are attenuated by a robust median/MAD multiplier $q_{s,k} \in [0.35, 1.15]$. **Crucially, $q_{s,k}$ is normalized strictly within each source shard / modality independently** (never pooling Python Code `~0.58 nats/B` together with LaTeX Math `~0.34 nats/B`). You can choose between two macro-allocation regimes:
  1. **`preserve_shard_macro_budget: true` (`enable_task_crosstalk: false`):** Locks each shard's macro token budget $S_s = \sum_{k \in s} \pi_{s,k}$ (`0.35 + 0.35 = 0.70` Web, `0.15` MegaMath, `0.15` FineMath) and reallocates strictly within each shard.
  2. **`enable_task_crosstalk: true` (`ac_350M_bpe_cl100k_clustered64_crosstalk.yml` or `--enable-task-crosstalk`):** Merges multi-part shards into canonical macro tasks (`web-nemotron-cc-hq-p2`, `megamath-web-pro`, `finemath-3plus-rewritten`), applies `quality_mult` strictly **within** each task's clusters (Level 1), and shifts macro-task budgets $P(g)$ across Web, FineMath, and MegaMath using **noise-cancelled excess-`nats/byte` frontier `ZPD_front(g) + LP_front(g) + Forget_max(g)`** (Level 2, bounded by `crosstalk_exploration_floor: 0.20` and `max_macro_weight_mult: 2.0`).

---

### 5.2 Compute & VRAM Overhead Modes (`0.0%` to `~2%`)

| `proxy_eval_mode` | Proxy Pass Cadence | Persistent Proxy GPU VRAM | Extra Proxy Compute Overhead | When to Use |
| :--- | :---: | :---: | :---: | :--- |
| **`cached_cluster_floors`** *(default)* | Offline once (`0` runtime calls) | **`0.0 GB`** | **`0.00%`** | Standard 350M–7B pretraining using pre-scored `cluster64_proxy_meta.json` floors |
| **`online_paired_probe`** (`proxy_probe_stride: 4`) | Every `1,000` steps (`250 × 4`) | **`0.0 GB`** (`offload_proxy_to_cpu: true`) | **`~0.5%`** | Cancels within-cluster sample variance on exact probe microbatches at near-zero cost |
| **`online_paired_probe`** (`proxy_probe_stride: 2`) | Every `500` steps (`250 × 2`) | **`0.0 GB`** (`offload_proxy_to_cpu: true`) | **`~1.1%`** | High-frequency paired excess-loss tracking (local ckpt or live HTTP vLLM server) |

*(Student-side `no_grad` probing of 64 arms × `probe_steps: 1` every `250` steps evaluates `131,072` tokens/cluster across 8 DP ranks and adds `~2.1%` wall-clock, or `~1.05%` at `probe_interval: 500`.)*

---

### 5.3 Colleague Quickstart: Plugging in Any `proxy_model_address`

All files live self-contained inside `experiments/auto-curriculum/`:
```text
experiments/auto-curriculum/
├── README.md
├── train_clustered_proxy_zpd.py                                  # Drop-in torchrun entrypoint (zero lm_engine edits)
├── clustered_proxy_zpd/                                          # Core Python package
│   ├── clustering.py                                             # BGE-small spherical K-means + FastHashedClusterRouter + uint8 memmaps
│   ├── proxy_scorer.py                                           # Local ckpt / HF Hub / HTTP vLLM / Cached JSON scorers in nats/byte
│   ├── scheduler.py                                              # Excess-loss ZPD+LP + within-shard quality_mult scheduler
│   └── dataset_hook.py                                           # DynamicZPDLPMegatronDataset weights_shm & controller hook
├── configs/
│   ├── ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml              # 350M cl100k BPE + 64-Cluster Proxy ZPD+LP (siloed macro budgets)
│   ├── ac_350M_bpe_cl100k_clustered64_crosstalk.yml              # 350M cl100k BPE + 64-Cluster Proxy + 2-Level Task Cross-Talk
│   ├── ac_350M_bpe_cl100k_cos_clustered64_crosstalk.yml          # 350M cl100k BPE on COS-streaming strata (FSDPDataset) + 64-Cluster + Cross-Talk
│   └── ac_350M_compact4k_conv_s1_clustered64_proxy_zpd.yml       # 350M Compact-4k Conv + 64-Cluster Proxy ZPD+LP (32B WSD)
├── scripts/
│   ├── build_64cluster_index.py                                  # Offline 64-cluster + proxy floor calibration CLI
│   └── submit_350M_clustered64_vela.sh                           # BlueVela SLURM launcher with env-var overrides
└── tests/
    └── test_clustered_proxy_zpd.py                               # CPU unit & end-to-end integration test suite
```

You can point `--proxy-model-address` (or `clustered_proxy_zpd_args.proxy_model_address` in YAML, or `PROXY_MODEL_ADDRESS=...` in `submit_350M_clustered64_vela.sh`) to **any** of four backend types:

1. **Any Unsharded `dolomite-engine` Checkpoint Directory** (e.g., 32B-pretrained 400M BPE or Compact-4k anchors):
   ```yaml
   proxy_model_address: /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_bpe_cl100k/unsharded_step61070
   # OR cross-tokenizer Compact-4k proxy:
   proxy_model_address: /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_compact4k_conv_s1/unsharded_step58111
   ```
2. **Any Local HuggingFace Model Directory or HuggingFace Hub Repo ID:**
   ```yaml
   proxy_model_address: Qwen/Qwen2.5-0.5B          # or /path/to/local_hf_model
   ```
3. **Any Live HTTP / HTTPS Inference Server (vLLM / SGLang `/v1/completions` or custom `/score`):**
   ```yaml
   proxy_model_address: http://localhost:8000/v1/completions
   http_model_name: Qwen/Qwen2.5-1.5B
   proxy_eval_mode: online_paired_probe
   ```
4. **Any Precomputed Cluster-Floor JSON / NPZ (`0.0%` Runtime Overhead):**
   ```yaml
   proxy_model_address: file:///proj/dmfexp/$USER/indices/granite_cmix_64cluster_proxy/cluster64_proxy_meta.json
   proxy_eval_mode: cached_cluster_floors
   ```

#### Step A: Build the 64-Cluster Semantic + Proxy Calibration Index Once Offline (Recommended)
```bash
python experiments/auto-curriculum/scripts/build_64cluster_index.py \
    --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml \
    --output-dir /proj/dmfexp/$USER/indices/granite_cmix_64cluster_proxy \
    --proxy-model-address /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_compact4k_conv_s1/unsharded_step58111
```
*(Because `nats/byte` is tokenizer-invariant, a **single** 64-cluster index directory can be shared across both `bpe_cl100k` and `compact4k_conv_s1` training runs! If `cluster_index_dir` does not exist yet and `auto_build_index_if_missing: true`, Rank 0 builds it automatically at startup.)*

#### Step B: Launch 350M Runs on BlueVela SLURM or Interactive `torchrun`
```bash
# BlueVela SLURM (8 GPUs each; supports optional PROXY_MODEL_ADDRESS=... env override)
experiments/auto-curriculum/scripts/submit_350M_clustered64_vela.sh \
    experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml 8 1 gpu-low

# BlueVela SLURM: 64-Cluster Proxy + 2-Level Task Cross-Talk across Web, MegaMath, and FineMath
experiments/auto-curriculum/scripts/submit_350M_clustered64_vela.sh \
    experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_crosstalk.yml 8 1 gpu-low

experiments/auto-curriculum/scripts/submit_350M_clustered64_vela.sh \
    experiments/auto-curriculum/configs/ac_350M_compact4k_conv_s1_clustered64_proxy_zpd.yml 8 1 gpu-low

# Direct interactive `torchrun` with CLI proxy override
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    experiments/auto-curriculum/train_clustered_proxy_zpd.py \
    --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml \
    --proxy-model-address http://localhost:8000/v1/completions \
    --proxy-eval-mode online_paired_probe
```

#### Step C: COS-Streaming `strata` (`FSDPDataset` / `IBMDataset` + `LME_COS_STREAM=1`)
Both the standalone `clustered_proxy_zpd` package **and** native `lm_engine.training.train` support on-the-fly IBM Cloud Object Storage (`COS`) Parquet streaming (`LME_COS_STREAM=1` + `meta/counts.csv`, `0` shard files on the PVC) via read-time CPU hashed routing (`SemanticClusterSamplingDataset` in `lm_engine/training/data/ibm.py`, `~5 us/doc`, fork-safe across `num_workers>0`):
```bash
# 1) Build the 64-cluster + proxy-floor index directly from a COS strata YAML config (sequential shard reads):
LME_COS_STREAM=1 python experiments/auto-curriculum/scripts/build_64cluster_index.py \
    --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_cos_clustered64_crosstalk.yml \
    --output-dir /mnt/pvc/indices/granite_cmix_64cluster_proxy

# 2a) Launch via standalone full `nats/byte` controller (also auto-builds index on Rank 0 if missing):
LME_COS_STREAM=1 torchrun --nnodes=$NNODES --nproc_per_node=8 \
    experiments/auto-curriculum/train_clustered_proxy_zpd.py \
    --config experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_cos_clustered64_crosstalk.yml

# 2b) OR launch via native `lm_engine.training.train` by setting `zpd_lp_args.enabled: true`
#     and `zpd_lp_args.cluster_index_dir: /mnt/pvc/indices/granite_cmix_64cluster_proxy` (0 GPU proxy cost).
```

#### Step D: Run the CPU Test Suite
```bash
PYTHONPATH=$PWD pytest experiments/auto-curriculum/tests/test_clustered_proxy_zpd.py -v
```

---

### 5.4 H100 Empirical Validation Summary (`25,600`-Doc Calibration + Matched Scratch Pretraining)

Calibrating `BAAI/bge-small-en-v1.5` 64-cluster semantic partitioning with our 32B-pretrained `lt_400M_compact4k_conv_s1` proxy across `25,600` documents (`19,200` `Nemotron-CC HQ` + `6,400` `FineMath`/`MegaMath`/`StackV3`) revealed a **`2.0×` irreducible byte-entropy spread** inside `Nemotron-CC HQ` (`0.414 nats/B` on structured business/STEM prose vs. `0.786 nats/B` on noisy forum/server-error scrapes), while the distilled `32,768`-feature CPU router achieved **`84.0%` top-3 (`28.8×` random)** agreement on 48 web clusters and **`94.1%` top-3** on 16 math/code clusters.

In strictly matched H100 scratch pretraining (`1,000` steps = `16.4M` tokens, identical seed/LR/batch):

| Held-Out Evaluation Suite | Static `uniform` (`nats/B` / PPL) | Legacy 4-Bucket Raw-NLL `zpd_lp` | **`clustered64_proxy_zpd` (64-Cluster + 400M Proxy)** | Perplexity Reduction |
| :--- | :---: | :---: | :---: | :--- |
| **`SciQ` Science Encyclopedia** | `1.1490` (`55.0`) | `1.1645` (`58.0`) | **`1.1192` (`49.6`)** | **`-14.5%` vs `zpd_lp`** / **`-9.8%` vs `uniform`** |
| **`FineWiki` Wikipedia** | `1.1075` (`50.7`) | `1.1175` (`52.6`) | **`1.0688` (`44.2`)** | **`-16.0%` vs `zpd_lp`** / **`-12.8%` vs `uniform`** |
| **`FineMath-3+` Mathematics** | `0.9269` (`21.3`) | `0.9327` (`21.7`) | **`0.8763` (`18.0`)** | **`-17.1%` vs `zpd_lp`** / **`-15.5%` vs `uniform`** |
| **`Nemotron-CC` Held-Out** | `1.0000` (`34.5`) | `1.0285` (`38.1`) | **`0.9854` (`32.7`)** | **`-14.2%` vs `zpd_lp`** / **`-5.2%` vs `uniform`** |

- **Eliminating Entropy Inversion:** Raw-NLL 4-bucket `zpd_lp` degraded `SciQ`, `Wikipedia`, and `Nemotron` vs. `uniform` by up-weighting noisy short scrapes; 64-cluster proxy excess-loss `ZPD+LP` reversed this completely (`-14.2%` to `-17.1%` PPL) while suppressing noisy forum/error clusters by **`3.5×–4.2×`**.
- **Modality Separation Fix Implemented Here:** In the pilot run, pooling Python (`ref ≈ 0.52–0.67 nats/B`) and Math (`ref ≈ 0.32–0.36 nats/B`) inside one shared MAD group compressed Python's share; `clustered_proxy_zpd` fixes this permanently via `compute_within_shard_quality_multipliers` + `preserve_shard_macro_budget: true`.

---

### 5.5 6-Policy Task Cross-Talk Benchmark on `granite-4-cmix-FULL` (H200 Matched Comparison)

On the exact Dolomite `granite-4-cmix-FULL` blend (`0.35 web_0 + 0.35 web_1 + 0.15 megamath + 0.15 finemath`, `84.94M` GPT student, `600` steps = `9.83M` tokens/arm, WSD schedule, `lt_400M_bpe_cl100k` 32B proxy floors):

| Policy | Realized Mix (`Web / Mega / Fine`) | `Web` BPB | `MegaMath` BPB | `FineMath` BPB | `Macro-3` Equal BPB | **Blended Dolomite BPB (PPL)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `static_dolomite_mix` (`0.70/0.15/0.15`) | `0.70 / 0.15 / 0.15` | `1.9977` | `2.0897` | `2.1789` | `2.0888` | `2.0387` (`479.1`) |
| `remote_bucketed_zpd_lp` (`1/M` raw-NLL) | `0.16 / 0.42 / 0.42` | `2.0987` | `1.8608` | `1.9900` | `1.9832` | `2.0467` (`510.2`, `+6.5%` PPL) |
| `dolomite_flat12_zpd_lp` (1-level `token_prob_band`) | `0.57 / 0.21 / 0.22` | `2.0166` | `2.0409` | `2.1366` | `2.0647` | `2.0382` (`482.4`) |
| **`dolomite_crosstalk12`** (`enable_task_crosstalk: true`, 0 proxy) | `0.49 / 0.22 / 0.28` | `2.0265` | `2.0244` | `2.1195` | `2.0568` | `2.0401` (`486.7`) |
| `clustered_proxy_siloed` (Semantic + Proxy, locked `0.70/0.15/0.15`) | `0.70 / 0.15 / 0.15` | `1.9649` | `2.0240` | `2.1204` | `2.0364` | `1.9971` (`423.8`, **`-11.5%` PPL**) |
| **`clustered_proxy_crosstalk`** (**Semantic + Proxy + Task Cross-Talk**) | **`0.69 / 0.10 / 0.21`** | **`1.9075`** | **`1.9267`** | **`1.9879`** | **`1.9407`** | **`1.9224` (`340.3`, `-29.0%` PPL)** |

- **Emergent Developmental Ordering & Cross-Task Transfer:** With `enable_task_crosstalk: true` (`ac_350M_bpe_cl100k_clustered64_crosstalk.yml`), Level 1 suppresses noisy web scrapes via within-shard `quality_mult` while Level 2 boosts clean STEM `Web` early (`0.850` for steps `0–125`) and then ramps pedagogical `FineMath-3+` (`0.082 -> 0.300`) ahead of harder `MegaMath-Web-Pro`. Despite sampling fewer direct `MegaMath` tokens (`10.2%` vs. `14.9%` siloed), cross-task scaffolding reduces `MegaMath` perplexity by **`-22.5%` over siloed** (`199.7 -> 154.8`) and **`-34.7%` over static** (`237.1 -> 154.8`).
- **Legacy `dolomite-engine` Checkpoint Compatibility:** `_load_dolomite_custom_checkpoint` in `clustered_proxy_zpd/proxy_scorer.py` automatically detects legacy half-chunked SwiGLU `c_fc` weights (`[u, g]`, as in `lt_400M_bpe_cl100k` and `lt_400M_compact4k_conv_s1`) and interleaves them to `vela-fsdp-pretrain`'s `[g, u]` `GLUActivation` layout for bit-exact `nats/byte` scoring.
