# Grokking — Geometry Transfer Experiments

## Overview
Research repo: Do grokked transformers learn scale-invariant geometric representations of modular arithmetic?
- **Model A (small):** 2 layers, d_model=128, d_mlp=512
- **Model B (big):** 6 layers, d_model=512, d_mlp=2048
- **Task:** (a + b) mod 97 with direct token IDs (0–96)
- **Pipeline:** `src/pipeline/` (10 active scripts + auxiliary)
- **Archive:** `archive/` (dead ends and superseded experiments)
- **Artifacts:** `artifacts/`
- **Paper:** `paper/main.tex`

## Setup
- No build system — pure Python, one script per experiment
- Virtual environment: `.venv/` — activate before running anything
- CPU-only (`DEVICE = torch.device("cpu")`)
- `matplotlib.use('Agg')` in all scripts (no display)
- No formatter/linter/typechecker config
- **Git LFS:** `artifacts/**/*.pth` and `artifacts/*labels*.npy` are LFS-tracked. Run `git lfs pull` after cloning.

## Config
Configs live in `src/model.py`:
- `CFG_SMALL` (name="small"), `CFG_BIG` (name="big")
- `SmallTransformer()` returns `Transformer(CFG_SMALL)` for backward compat

## Pipeline Orchestration
`run_pipeline.py` (repo root) runs all 8 steps for seeds 42–46, ops add+mult:
```bash
python run_pipeline.py
```
This replaces manual multi-seed orchestration. Steps can still be run individually.

## Entry Points
Every script is standalone (`if __name__ == "__main__": main()`). All scripts run from repo root.

### Active Pipeline (`src/pipeline/`, core paper results)
| Script | Purpose | Phase |
|--------|---------|-------|
| `cache_activations.py` | Run grokked model on all P² pairs; save post-block-1 activations + labels | core (step 1) |
| `train_small.py` | Train small model (add or mult, rolling window grokking detection) | auxiliary |
| `ce_projection.py` | Train W: 128→2560 via CE through frozen lm_head; compare MSE vs CE | core (step 2) |
| `l31_patch.py` | Patch W_CE/W_MSE at Phi-2 L31 — alpha sweep vs L10 | core (step 3) |
| `eval_l31_perplexity.py` | Perplexity degradation of L31 patch on WikiText-2 | core (step 4) |
| `cross_model_probe.py` | Cross-model probe: probe on W_CE-injected hidden states (bypasses BPE) | core (step 5) |
| `random_baseline.py` | Control: one-hot + random untrained network, L31 α-sweep (v4 paper numbers come from `greedy_eval.py` / `controls_probe.py`) | core (step 6) |
| `self_projection.py` | Control: train W_self from Phi-2's own L31 acts | control |
| `margin_analysis.py` | Multi-seed crossing-α + per-class + perplexity fine grid (v3.0.0 correction) | correction (step 7) |
| `cache_residuals.py` | Cache Phi-2 L31 residual (last pos) for all P² prompts + head weights | v4 (step 8a) |
| `closed_form_probe.py` | W_closed = pinv(U_ans)·W_U_slm vs W_CE; row/null-space split; α sweep on cache | v4 (step 8b) |
| `closed_form_kl.py` | Full-vocab KL, greedy accuracy, "n" vs " n" baseline on cache | v4 (step 8c) |
| `greedy_eval.py` | Core results under greedy metric; trains W_CE/closed/controls on " n" (sp) or "n" rows on cache | v4 (step 8d) |
| `pareto_eval.py` | Greedy accuracy vs full-vocab KL curves (injection ratio sweep) for W_CE / closed / one-hot MLP | v4 (step 8e) |
| `ppl_eval.py` | Last-token WikiText-2 PPL with correct L31 output + legacy reproduction | v4 (step 8f) |
| `crossing_eval.py` | Per-example crossing-α, per-class SD, flip stability on true L31 output (restricted "n" + greedy) | v4 (step 8g) |
| `cross_model_recheck.py` | Cross-model probe re-check: trained vs visible/null vs closed vs random W, probe + first-token greedy, on cached last-layer acts | v4 (step 8h) |
| `additive_probe_check.py` | Explains probe/LL = 0.000 of linear/random-net controls on add (co-occurrence argument; random-net features 99.85% additive) | v4 (check) |
| `controls_probe.py` | Probe column of v4 tab:controls on greedy_eval sp weights. **Source for tab:controls probe values** (`random_baseline.py` outputs are not kept in the repo; its v3 numbers have no artifact) | v4 (check) |
| `mse_vs_ce_check.py` | MSE vs CE bridge at α=1 (probe / restricted / greedy), 5 seeds; replaces v3 figure_b (hardcoded 0.0117) | v4 (check) |
| `logit_lens.py` | Logit lens per Phi-2 layer on plain sums / add / mult prompts → `artifacts/mid_layer/logit_lens.*` (~2 min) | mid-layer (step 1) |
| `mid_layer_bridge.py` | Closed-form class-mean bridge at L20–L31, accuracy vs KL (n=192) → `artifacts/mid_layer/bridge*` (~4 min) | mid-layer (steps 2–3) |
| `mid_layer_composition.py` | `same` / `cross`: is an injected answer used further (c'+1) or only emitted (c')? `route` / `route_late`: which positions does a later "=" read the answer from (L5–L20 / grouped, L15–L24)? (1–1.5 min each, needs `class_means.pt` from the bridge script) | mid-layer (step 4) |

### Utilities (`src/`)
| Script | Purpose |
|--------|---------|
| `model.py` | Transformer definitions (Attention, MLP, Transformer) |
| `utils.py` | Shared utilities (DEVICE, P, probes, data gen, plotting) |
| `verify_fourier.py` | Confirm circular Fourier features |

### Paper Figures
| Script | Purpose |
|--------|---------|
| `figures/generate_paper_figures.py` | Generate all 6 paper figure PNGs from `artifacts/final/` |
| `figures/generate_v4_figures.py` | v4 figures `v4_injection.png`, `v4_pareto.png` from `pareto_eval.py` CSVs (no model runs) |

### Archive (`archive/` — dead ends, superseded, one-time utilities)
| Script | Purpose | Superseded By |
|--------|---------|---------------|
| `train.py` | Train small or big (70/30 split) | `train_small.py` |
| `clean_test.py` | Small→Big (same tokenizer), MSE-based | CE training (Finding #11) |
| `experiment_a.py` | Learned projection 128→2560 (MSE), Small→Phi-2 | CE training (Finding #11) |
| `embed_patch.py` | inputs_embeds via W_emb, bypass BPE | CE+L31 approach |
| `residual_patch.py` | Inject computed state into Phi-2 residual stream (MSE) | CE+L31 (Finding #7) |
| `multi_layer_patch.py` | Inject at 5 layers simultaneously | L31 single-layer (Finding #8) |
| `nonlinear_adapter.py` | Linear/MLP adapter between W(h_A) and frozen lm_head | Dead end (Finding #9) |
| `probe_final_phi2.py` | Linear probe on Phi-2 L31 (single template) | `cross_model_probe.py` (Finding #10) |
| `cross_model_l31.py` | Cross-model L31 for Qwen2-Math | Invalidated by BPE (Finding #14) |
| `scan_models.py` | Probe Qwen2-Math, DeepSeek-Math, Phi-3 | `cross_model_probe.py` (Finding #14) |
| `probe_phi2.py` | Probe Phi-2 layers for mod arithmetic structure | `cross_model_probe.py` |
| `steering.py` | Steering vector + random orthogonal projection | Dead end (Finding #4) |
| `eval_degradation.py` | Downstream benchmark eval (needs lm_eval) | Never succeeded (network) |
| `analyze_baseline_asymmetry.py` | Phi-2 prediction distribution for add vs mult | Exploratory only |
| `trivial_baselines.py` | Few-shot (5-shot) + LoRA baselines | Exploratory only |
| `setup_phi2_cache.py` | Phi-2 model cache verification after manual download | One-time utility |
| `archive/experiments/line_a.py` | SVCCA heatmap + noise injection steering | CE+L31 (Finding #3) |
| `archive/experiments/line_b.py` | Projected probe deep-dive | CE+L31 (Finding #2) |
| `archive/experiments/main.py` | Original pipeline orchestrator | `run_pipeline.py` |
| `compile_random_baseline_summary.py` | Random baseline table compiler | Superseded by `random_baseline.py` own output |
| `compile_results.py` | Result table compiler for README | Superseded by direct CSV reporting |

See `archive/INDEX.md` for the full one-line-per-file mapping to FINDINGS.md.

## Run order
1. `src/pipeline/cache_activations.py` → must run first (produces activations for steps 2+)
2. `src/pipeline/ce_projection.py` → trains W_CE/W_MSE
3. `src/pipeline/l31_patch.py` → uses W_CE from step 2
4. `src/pipeline/eval_l31_perplexity.py` → uses W_CE from step 2
5. `src/pipeline/cross_model_probe.py` → uses W_CE from step 2
6. `src/pipeline/random_baseline.py` → standalone (only needs small model weights)
7. `src/pipeline/self_projection.py` → must run before margin_analysis.py
8. `src/pipeline/margin_analysis.py` → loads W_self/W_ce_scaled/W_ce_pca from self_projection
9. `src/pipeline/cache_residuals.py` → then `closed_form_probe.py` and `closed_form_kl.py` (need steps 1–2 + W_CE seeds)

`run_pipeline.py` automates all dependencies.

## Commands
```bash
source .venv/bin/activate

# Pipeline (8 steps, all seeds, both ops)
python run_pipeline.py

# Or individual steps:
python src/pipeline/cache_activations.py add
python src/pipeline/cache_activations.py mult
python src/pipeline/ce_projection.py 42 add
python src/pipeline/ce_projection.py 42 mult
python src/pipeline/l31_patch.py 42 add
python src/pipeline/l31_patch.py 42 mult
python src/pipeline/eval_l31_perplexity.py "42" add
python src/pipeline/eval_l31_perplexity.py "42" mult
python src/pipeline/cross_model_probe.py
python src/pipeline/random_baseline.py 42 add --partial
python src/pipeline/random_baseline.py 42 mult --partial
python src/pipeline/margin_analysis.py "42" add
python src/pipeline/margin_analysis.py "42" mult
python src/pipeline/cache_residuals.py add      # ~18 min/op, once
python src/pipeline/closed_form_probe.py add    # seconds
python src/pipeline/closed_form_kl.py add       # ~1 min (loads lm_head)
python src/pipeline/greedy_eval.py add sp        # ~40 min (trains 5 W_CE + 7 controls); "n" = v1–v3 rows
python src/pipeline/pareto_eval.py add           # ~10 min, needs greedy_eval sp + n
python src/pipeline/ppl_eval.py add              # ~3 min first time (caches 300 WikiText L31 states)

# Train from scratch
python src/pipeline/train_small.py add
python src/pipeline/train_small.py mult

# Fourier verification
python src/verify_fourier.py

# Paper figures
python figures/generate_paper_figures.py

# Archive scripts
python archive/clean_test.py
python archive/experiments/line_a.py
python archive/experiments/line_b.py
```

## Artifact Cache Map
Scripts skip computation if a cache file exists. All paths relative to repo root.

| Created By | File | Used By |
|-----------|------|---------|
| `train_small.py` | `artifacts/small{_mult}/best_model.pth` | all downstream |
| `cache_activations.py` | `artifacts/small_model_activations{_mult}.npy` | `ce_projection.py` |
| `cache_activations.py` | `artifacts/mod_arithmetic_labels{_mult}.npy` | `ce_projection.py` |
| `ce_projection.py` | `artifacts/ce_projection/phi2_L10_acts{_mult}.npy` | itself (cache) |
| `ce_projection.py` | `artifacts/ce_projection/W_mse.pth` | itself (cache) |
| `ce_projection.py` | `artifacts/ce_projection/W_ce.pth` | itself (cache) |
| `ce_projection.py` | `artifacts/ce_projection/seeds{_mult}/W_ce_seed{N}.pth` | `l31_patch.py`, `eval_l31_perplexity.py`, `cross_model_probe.py`, `margin_analysis.py` |
| `ce_projection.py` | `artifacts/ce_projection/seeds{_mult}/W_mse_seed{N}.pth` | `l31_patch.py` |
| `l31_patch.py` | `artifacts/l31_patch{_mult}/alpha_sweep_l31_seed{N}.csv` | itself (cache) |
| `l31_patch.py` | `artifacts/l31_patch{_mult}/comparison_l10_vs_l31_seed{N}.md` | itself (cache) |
| `eval_l31_perplexity.py` | `artifacts/l31_patch{_mult}/perplexity_sweep_seed{N}.csv` | itself (cache) |
| `cross_model_probe.py` | `artifacts/cross_model/probe_comparison.md` | itself (cache) |
| `cross_model_probe.py` | `artifacts/cross_model/*_L*_acts.npy` | itself (cache) |
| `self_projection.py` | `artifacts/self_projection/phi2_L31_acts{_mult}.npy` | itself (cache) |
| `self_projection.py` | `artifacts/self_projection/seeds{_mult}/W_self_seed{N}.pth` | `margin_analysis.py` |
| `self_projection.py` | `artifacts/self_projection/seeds{_mult}/alpha_sweep_seed{N}.csv` | itself (cache) |
| `self_projection.py` | `artifacts/self_projection/*` | `margin_analysis.py` |
| `margin_analysis.py` | `artifacts/margin_analysis/crossing_alpha_data{_mult}.pkl` | itself (cache) |
| `margin_analysis.py` | `artifacts/margin_analysis/crossing_alpha_hist.png` | itself (cache) |
| `margin_analysis.py` | `artifacts/margin_analysis/per_class_crossing.csv` | itself (cache) |
| `margin_analysis.py` | `artifacts/margin_analysis/perplexity_fine_grid.csv` | itself (cache) |
| `margin_analysis.py` | `artifacts/margin_analysis/perplexity_fine_grid.png` | itself (cache) |
| `cache_residuals.py` | `artifacts/residual_cache/phi2_L31_last{_mult}.npy` (9409×2560) | `closed_form_probe.py`, `closed_form_kl.py` |
| `cache_residuals.py` | `artifacts/residual_cache/phi2_head.pt` (answer lm_head rows + final LN) | `closed_form_probe.py` |
| `closed_form_probe.py` | `artifacts/closed_form/{summary,alpha_sweep,similarity}{_mult}.*` | — |
| `closed_form_kl.py` | `artifacts/closed_form/{kl_summary,kl}{_mult}.*` | — |
| `greedy_eval.py` | `artifacts/greedy_eval/{summary,greedy}_{n,sp}{_mult}.*`, `weights_{n,sp}{_mult}/*.pt` | itself (weights cache) |
| `generate_paper_figures.py` | `artifacts/final/paper_figures/*.png` | itself (cache) |

**Note:** `{_mult}` = `""` for addition, `"_mult"` for multiplication. Suffixed variants live alongside their unsuffixed counterparts. `seeds{_mult}` → `seeds/` for add, `seeds_mult/` for mult. `l31_patch{_mult}` → `l31_patch/` for add, `l31_patch_mult/` for mult.

## OpenAI Grokking Paper (Power et al. 2022) — Hyperparameters

| Parameter | Paper Value | This Repo Value | Notes |
|-----------|------------|-----------------|-------|
| Layers | 2 | 2 | Same architecture (decoder-only transformer) |
| Heads | 4 | 4 | Same |
| d_model | 128 | 128 | Same |
| d_mlp | 512 (4×) | 512 (4×) | Same ReLU MLP |
| Dropout | 0.0 | 0.0 | Same |
| Optimizer | CustomAdamW | AdamW | Paper: betas=(0.9, 0.98), eps=1e-8 |
| Max LR | 1e-3 | 1e-4 | Paper uses 10× higher LR |
| LR schedule | Linear warmup(10) + cosine anneal to 1e-4 over 100k steps (optional) | Constant | Paper's `--anneal_lr` flag |
| Weight decay | Explored 0–1.0 (default 0) | **1.0** | Paper found higher WD helps grokking |
| Train data | 5–50% (equation strings) | 30% (direct token IDs) | Different tokenization |
| Training steps | 100k (step-based) | 30k–100k (epoch-based) | Paper uses 1 epoch = 1 full data pass |
| Task format | "a+b=c" with tokenizer | [a, b] direct token IDs | Paper: seq2seq; repo: classification |

**Key difference:** The paper treats modular arithmetic as an auto-regressive sequence task ("a+b=c" → tokenize each char), while this repo uses direct token IDs [a, b] → classify the result. The paper's higher LR (1e-3) with cosine annealing and lower WD default reflect the different task format. This repo's high WD (1.0) with low constant LR (1e-4) is tuned for the direct-token-ID formulation and empirically critical for grokking to occur within reasonable epochs.

## Gotchas
- **Weight decay 1.0** is critical for grokking (L2 forces circuit formation)
- **SVCCA with k=20** required — raw CCA on 128/512 dim with N=2823 overfits to ~1.0
- **Noise calibration:** embedding norm ~22.65; use σ ∈ {0.05, 0.10, 0.20, 0.50}, not {0.5, 1.0, 2.0}
- **`seaborn` not installed** — use matplotlib for all plots
- **`nn.Linear` outputs require grad by default** — call `W.requires_grad_(False)` after loading W.pth
- **Ceiling effect:** B baseline = 1.0; use noise injection or degradation as alternative steering metrics
- **Proxy fallback:** `archive/experiments/scan_models.py` tries SOCKS5 proxy first, falls back to direct connection
- **BPE splits numbers >9 into subword tokens** — for `phi2_targets` in `archive/embed_patch.py`, take mean over all subword token embeddings per number, not just the first token
- **Qwen2-Math BPE splits all numbers >9**: Qwen2-Math's tokenizer maps 87/97 numbers to subword tokens (only digits 0–9 are single tokens). This makes lm_head-based evaluation of mod arithmetic impossible (10 unique tokens for 97 classes). For cross-model experiments, verify tokenizer first.
- **Prompt operator bug (CRITICAL):** 3 OP-aware scripts (`random_baseline.py`, `l31_patch.py`, `ce_projection.py`) hardcoded `+` in prompts. All now use `OP_SYMBOL[OP]` which is `{"add": "+", "mult": "*"}`. Addition-only scripts (`archive/experiments/*`, `archive/embed_patch.py`) remain unchanged. If extending OP support to a new script, use `OP_SYMBOL = {"add": "+", "mult": "*"}` instead of hardcoding.
- **Old multiplication baseline (0.010) was contaminated:** The wrong prompt (`+` instead of `*`) was used for all α values in the mult sweep. Corrected mult α=0.5=0.660 (was ~0.370). The claim "multiplication requires stronger injection" is weakened. When reporting multiplication results, always state which prompt was used.
- **Layernorm in W_CE training breaks α<1.0 patching (CRITICAL):** `src/pipeline/ce_projection.py` trains W_CE through `final_layernorm` by default. This is faithful to Phi-2's architecture for logit-lens evaluation but makes W_CE dependent on layernorm statistics. During L31 patching at α<1.0, the mixed signal has different statistics → alignment degrades monotonically with lower α. If patching at α<1.0 is the goal, train W_CE without layernorm (remove `final_layernorm` kwarg). Logit lens accuracy is already 1.0 in either case.
- **Multiplication model dir**: `artifacts/small_mult/best_model.pth` (not `artifacts/small/`). The `{_mult}` suffix convention applies consistently.

- **L31 = last Phi-2 layer → patch is algebra.** `logits = lm_head(final_layernorm((1-α)·h31 + α·W·f))`. Any experiment that only changes W or α should use `artifacts/residual_cache/` instead of re-running Phi-2 (cache reproduces `l31_patch.py` exactly).
- **`output_hidden_states[i]` is the INPUT to layer i (index 0 = embeddings) (CRITICAL):** `hidden_states[31]` is the output of layer 30; `hidden_states[32]` is already `final_layernorm(L31 output)`. `margin_analysis.py` used `hidden_states[31]` for both crossing-α and the PPL fine grid, i.e. scored Phi-2 with layer 31 skipped (baseline PPL 80.7 vs true 63.3; v3 "99.8 at α=0.995" reproduces only under that bug). Use a forward hook on `model.model.layers[31]` (as `l31_patch.py` / `cache_residuals.py` do). Audit (all `src/` + `archive/`): `margin_analysis.py` is the only user of `hidden_states[...]`; every other script (incl. L10 in `ce_projection.py`, `l31_patch.py`, `cross_model_probe.py`) uses forward hooks = layer output. `margin_analysis.py` also loads `ce_projection/seeds/` (add) weights for mult runs, and its controls use the add-only `cross_model/microsoft_phi_2_L31_acts.npy`; superseded by `crossing_eval.py` / `ppl_eval.py`. Its `W_ce_scaled_seed42.pth` / `W_ce_pca_seed42.pth` controls are produced by no script in git history (never in `self_projection.py`), so those results are not reproducible from the repo; `self_projection.py` itself (W_self) is OP-aware and hook-based. None of W_self / scaled / PCA are cited in `paper/main.tex`.
- **Norm ratio:** ‖W_CE f‖/‖h_L31‖ ≈ 0.14% (0.32/225.6 add). The "~0.7%" in FINDINGS 10/12 divides by ‖h_L10‖≈48.3 (the `ce_projection.py` L10 targets), not L31.
- **Probe = 0.000 below chance is structural, not a bug:** for (a+b) mod P, (a,c) fixes b, so a held-out pair's label never co-occurs with either operand in training; any additive-in-(a,b) feature map (one-hot linear, untrained SmallTransformer: R²=0.998) ranks the true class last → exactly 0 (mult: 0.025 via a=0/b=0). See `additive_probe_check.py`.
- **Answer-token convention ("n" vs " n"):** pipeline scores argmax over `tokenizer.encode(str(n))` (no space), but the prompt ends with ` =` and Phi-2 puts ~83–85% mass on " n" and ~0.1% on "n". Restricted accuracy ≠ what greedy decoding emits (e.g. add α=0.995: 0.976 restricted vs 0.842 greedy; mult 0.977 vs 0.608). Report `gen_acc` from `closed_form_kl.py` alongside.

## Key Findings
1. cos_sim between different-dim residual streams plateaus at ~0.30 regardless of conditioning
2. Linear separability partially transfers (probe = 0.93–0.94) even when cos_sim is low
3. Layers align by position, not cross-functionally (SVCCA: A[1]↔B[5] = 0.835)
4. Steering only distinguishable from random when cos_sim > ~0.7
5. Tokenizer mismatch is NOT the primary barrier (Clean Experiment confirms)
6. Grokked models compile algorithms; LLMs simulate them via language — fundamentally incommensurable (Embed Patch: cos=0.82, acc=0.01)
7. Residual patch partially works (+7% with alpha=0.5), but frozen W→logit lens gives ~0.005 — W trained with MSE doesn't align to lm_head (Residual Patch: probe=1.0, logit lens=0.005)
8. Multi-layer injection HURTS: injecting at 5 layers simultaneously degrades Phi-2 (alpha=0.3→0.105), while single-layer +7% holds. Per-layer W ≈ same W — layer-specific alignment irrelevant.
9. **Nonlinear adapter = old adapter, reformatted.** Trained Linear(2560→2560) between W(h_A) and frozen lm_head = 1.0, but this composes two linear layers → one Linear(W(h_A)→97). Identical to existing adapter=0.999. The claim "bottleneck is coordinate alignment" is not supported — lm_head is passive, gradient passes through it (Nonlinear Adapter: Linear=1.0, MLP=1.0, trainable lm_head=1.0).
10. **Single-template probe on L31 = 0.41 confirms syntactic pattern, not arithmetic encoding.** The jump from 0.04 (mixed templates) to 0.41 (single template) shows Phi-2 processes stable syntax → stable activation geometry. Different templates → different paths → structure disappears. Natural adapter conclusion (Phi-2 doesn't encode mod arithmetic linearly) stands. Template mixing was a measurement confound, not a conclusion confound (Probe Final: L31 Linear→97 = 0.41).
11. **CE-trained W resolves barrier 1: W_CE(h_A) → lm_head = 1.0.** Training W via CE through frozen lm_head + final_layernorm achieves perfect logit-lens accuracy, proving MSE was the sole cause of lm_head misalignment. However, barrier 2 persists: W_CE patched at L10 degrades text accuracy (α=0.5: 0.26 vs W_MSE 0.305) — the context/geometry incompatibility in a single residual stream remains unsolved. cos_sim=0.0 with L10 targets confirms W_CE finds directions orthogonal to Phi-2 activations (CE Projection: logit_lens=1.0, probe=1.0, cos_sim=0.0).
12. **L31 injection accuracy.**
13. **Perplexity at operating α (corrected by fine grid).**
14. **Cross-model comparison with Qwen2-Math invalidated by tokenizer mismatch.**
15. **Cross-model probe (bypasses tokenizer): probe on W_CE-injected L_last converges for all models.** **v4: not supported** — probe reads the state right after the last-layer patch; random W of equal norm matches trained W_CE (Qwen α=0.5: 0.984 vs 0.947); Phi-2 0.9996 not reproducible with current layernorm-trained W (0.713). See `cross_model_recheck.py`.
16. **Control experiments: all linear controls FAIL** under the layernorm-inclusive CE objective.
17. **Multiplication baseline bug (historical).**
18. **Multiplication label imbalance confound (CRITICAL for control interpretation).**
19. **Self-projection controls.** See `docs/FINDINGS.md` for full findings 12–19.
20. **Closed-form equivalence (v4).** W_closed = pinv(U_ans)·W_U_slm (no training) matches W_CE across the α sweep (α=1: add 1.000/1.000, mult 0.998/1.000). 84% of ‖W_CE‖² lies outside the answer-row space and is functionally inert (removing it: Δacc ≤ 0.006, KL not lower). The α S-curve is set by scale (‖W_CE f‖≈0.3 vs ‖h31‖≈230): rescaled to ‖h31‖, α=0.3 gives ≥0.995 restricted accuracy. **Under the greedy metric with " n" rows** (`greedy_eval.py`): W_CE reaches gen_acc 0.983/0.982 (add/mult) at α=0.995 vs 0.84/0.61 with v1–v3 "n" rows; closed form trails W_CE slightly (scaled α=0.2: 0.915 vs 0.955 add, 0.936 vs 0.988 mult) but at lower KL. Linear controls fail; one-hot MLP is partial (α=1: 0.90 add, 0.44 mult).
21. **Mid-layer injection works from L25, but only as next-token override; no writable intermediate-result position found.** Class-mean bridge (closed form): greedy 0.96–0.99 at KL≤2 for L25–L29, no clear Pareto gain over L31; fails at L20, partial at L23. The logit lens shows the answer emerging over the same layers. An injected c' is emitted as c', never used as c'+1. When the answer is needed later (few-shot `copy` format), swapping in Phi-2's own donor states on every position between the operands and the final "=" changes nothing, while swapping the operand states (L5–L15) moves the output to the donor's sum in 100% of prompts: the answer is recomputed from the operands. Over L18–L22 the information moves straight to the final "=" (operands + final "=" swapped together: 100% donor at every layer L15–L24; final "=" alone: 0% at L18, 100% at L24), never through the positions in between. Tables: `artifacts/mid_layer/`. Full text and limits: `docs/FINDINGS.md`, "Mid-layer injection".
