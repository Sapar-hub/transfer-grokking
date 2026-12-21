# v4 claims audit: `paper/main.tex` (v3) → corrected numbers

Branch `fix/v4-erratum`. One row per quantitative or causal claim in `main.tex`.
Status: **holds** / **number changed** / **claim withdrawn** / **remove** (decided not to recheck) / *not rechecked* (not affected by the v4 bugs; numbers taken from artifacts as they are).

**v4 rule: every number on the page has a source script in this table. No source, no number.**

Notation: restricted = argmax over the 97 rows `"n"` (v1–v3 metric); gen_acc = full-vocabulary argmax gives the correct answer (`"n"` or `" n"`), the v4 primary metric.
eval200 = 200 pairs (seed 42) from `l31_patch.py`; test = 2823 pairs. The baselines differ: add 0.235 (eval200) vs 0.248 gen / 0.257 restricted (test); mult 0.030 vs 0.044.
"scaled" = W·f rescaled to ‖h31‖, the working point α≈0.2.

## Bugs that drive the changes (erratum)
1. **Answer tokens:** scored on `"n"` rows, while Phi-2 after ` =` emits `" n"` (83–85% of the mass).
2. **Layer 31 skipped** in `margin_analysis.py` (`hidden_states[31]` = output of L30): PPL baseline 80.7 instead of 63.3; "99.8 at α=0.995" comes only from this bug.
3. **Add weights for mult** in `margin_analysis.py`, controls built from add-only activations; W_ce_scaled/W_ce_pca are produced by no script.
4. **Norm ratio:** 0.7% was computed from ‖h_L10‖; against L31 it is 0.14%.
5. **Closed form:** a trained W is equivalent to pinv(U)·W_U_slm (a new result rather than a bug, but it changes the interpretation of sec:ce/discussion).
6. **Cross-model probe** is trivial: a random W gives the same result; Qwen first emits `' '`.

## Table

| # | Location | Claim v3 | v4 | Source | Status |
|---|---|---|---|---|---|
| 1 | abstract L53–56; intro L104 | CE gives logit-lens 1.0 | 1.0 holds. But closed form pinv(U)·W_U_slm gives 1.000 add / 0.998 mult **without training** | `closed_form_probe.py` | holds, needs reframing |
| 2 | abstract L56–60; intro L109–112; fig:alpha_add caption | α≤0.7: accuracy and PPL indistinguishable from baseline; 1.0 only at α=1 | true only for raw norm and restricted. The cause is ‖W_CE f‖≈0.32 vs ‖h31‖≈226. Scaled α=0.2: gen_acc 0.955 add / 0.988 mult; raw α=0.995: 0.983/0.982 (" n") | `greedy_eval.py sp`, `closed_form_kl.py` | claim withdrawn (as a property of transfer); stays as a property of norm |
| 3 | abstract L60–64; sec:l31 L349–354 | 86% of non-baseline examples flip in α∈[0.95,1] | on the correct L31: add 85.6%, mult 97.3% | `crossing_eval.py` | holds |
| 4 | sec:l31 L351–353 | 0 non-monotonic, all flipped examples stay correct | 100% restricted; greedy add 100%, mult 99.6% | `crossing_eval.py` | holds |
| 5 | abstract L64–66; sec:l31 L356–363 | mechanism: LN-invariance → small norm | confirmed directly: rescaling to ‖h31‖ removes the threshold (α=0.3 → ≥0.995) | `closed_form_probe.py` (`*_x_h31norm`) | holds, strengthened |
| 6 | abstract L67–68; intro L115–116; sec:multitask | replicates on add and mult, "task-agnostic" | qualitatively yes. Difference: on mult CE beats closed by 3–5 points at KL 0.25–1; on add it does not | `pareto_eval.py` | holds, needs a footnote |
| 7 | abstract L69–71; discussion L483–490 | representations are "fundamentally commensurable"; generalizes to other model pairs | transfer shown **only on Phi-2**; Qwen cannot be reached by a last-position patch | `cross_model_recheck.py` | claim withdrawn |
| 8 | intro L110–112 | LM quality "unaffected at any α<1", collapse by 7–8 orders only at α=1 | α=0.995 raw: PPL 63.3→80.8 add ("n"), 95.1 add (" n"), 69.4/69.6 mult. Scaled α=0.2: 81.3 / 69.8. The main cost metric is KL (raw α=0.995 " n": 2.76 add / 0.98 mult) | `ppl_eval.py`, `greedy_eval.py` | claim withdrawn |
| 9 | sec:setup L133 | 0–96 single tokens, ids 15–6659 | true for `"n"` and `" n"`; the ids are for `"n"`. v4 uses `" n"` | `cache_residuals.py` (assert) | holds, fix ids/convention |
| 10 | sec:setup L139–140 | W maps "penultimate-layer hidden states" | `cache_activations.py`: output of block 1 (the last of 2), before unembed | — | *wording*, minor |
| 11 | sec:setup L147–148 (metrics) | logit lens / patch acc on 97 number tokens | primary metric: gen_acc (full vocab, `" n"`); restricted only for comparison with v3 | `greedy_eval.py` | number changed (metric definition) |
| 12 | sec:setup L149; app:crossmodel | probe accuracy on W(h) as a transfer metric | trivial for any injective W (random included) | `cross_model_recheck.py` | claim withdrawn (as evidence) |
| 13 | fig:cos_probe; sec:barriers L165–169; app:probe_final | Phi-2→Phi-2 probe 0.71 | 0.709 (unpatched L31, add) | `cross_model_recheck.py` | holds |
| 14 | sec:barriers L188–193; fig:mse_vs_ce | MSE: probe 1.0, LL 0.012 | not affected by the bugs | `ce_projection.py` | *not rechecked* |
| 15 | sec:ce L220–223 | "No layer-normalization layers are included" | **contradicts the code and L259**: `ce_projection.py` trains through `final_layernorm` (that is why the norm collapses) | `ce_projection.py:321` | number changed (description error) |
| 16 | sec:ce L216 (formula) | CE(LM_num · W h) | missing LN: CE(LM_num · LN(W h)); rows `"n"` in v1–v3, `" n"` in v4 | — | number changed |
| 17 | sec:ce L239–244 | W_CE "learns states along lm_head's decoding directions"; cos with L10 −0.0005 | 84% (mult 81%) of ‖W_CE‖² lies outside the answer-row space and is inert; the visible part ≈ closed form (CKA 0.91/0.88). Seeds are nearly orthogonal (cos 0.15–0.19) but their visible maps agree. cos −0.0005 with L10 and the claim it supports ("not along the Phi-2 residual's natural basis") → **remove** (an L10 recheck is not worth its cost) | `closed_form_probe.py` | claim reframed |
| 18 | tab:controls L268–274; L279–288 | linear controls (random, one-hot, wide) LL ≈ 0 / 0.015–0.019 | gen_acc α=1 (" n"): one-hot linear 0.000 add / 0.018 mult, random net 0.000 / 0.011. Probe/LL = 0.000 (below chance) is **not a bug**: for (a+b) mod P, (a,c) fixes b, so a held-out pair's answer never co-occurs with a or b in the probe's training pairs; an additive classifier (any linear map of one-hot(a)++one-hot(b); random-net features are 99.85% additive, R²) ranks the true class below every seen class → exactly 0. Mult: co-occurrence only via a=0/b=0 → 0.0248 = that fraction. Contrast: grokked features are 65% additive and linearly encode [cos,sin](2πk(a+b)/P) at their key frequencies (top-5 R² 0.94 vs 0.0008 random net, 0 one-hot). **Decision: keep the probe column** + 2–3 sentences: additive features cannot generalize to held-out pairs by construction (the correct class never co-occurs with either operand in training); grokked Fourier features contain the multiplicative interaction terms (cos·cos − sin·sin = cos(a+b)) that make the sum linearly decodable | `greedy_eval.py sp`, `additive_probe_check.py` | holds, explained, keep |
| 19 | L290–299 (nonlinear control) | one-hot MLP LL 0.700 ± 0.027 add / 0.449 ± 0.048 mult | reproduced on "n": 0.715 / 0.442 (1 seed). Correct comparison at equal KL ≤ 1: one-hot MLP **0.62 vs 0.81–0.85** (W_CE/closed) add; **0.33 vs 0.95–0.98** mult | `greedy_eval.py`, `pareto_eval.py` | number changed (replace with matched-KL) |
| 20 | L296–299 (footnote) | mult MLP: majority label ≈ 1.0, other classes 37–58% | matched-KL comparison (#19) says the same, more robustly | — | **remove** |
| 21 | sec:l31 L309–310; tab:alpha_sweep | α∈{0,.3,.5,.7,1}: add 0.235/0.250/0.265/0.288/1.0; mult 0.030×4/1.0 | eval200 restricted reproduces exactly from the cache. Under gen_acc on test, raw: add 0.248/—/0.254/—/1.000, mult 0.044/—/0.045/—/0.997. The table needs a dense grid near 1 and/or the scaled column | `closed_form_probe.py`, `greedy_eval.py sp` | number changed (metric + grid) |
| 22 | sec:l31 L360–361 | ‖W_CE h‖≈0.32 vs ‖h‖≈225.8, ratio 0.0014 | 0.319 / 225.8 | `closed_form_kl.py` | holds |
| 23 | sec:l31 L373–374 | mult: 0.25 vs ‖h‖≈225.8, ratio ≈0.0011 | 0.254 / **240.1** (mult prompts) → 0.0011 | `closed_form_kl.py` | number changed (‖h‖) |
| 24 | discussion L475–476 | norm "100–200× smaller" | 226/0.32 ≈ **700×** add, 240/0.25 ≈ 950× mult | same | number changed |
| 25 | sec:l31 L364–366; tab:seed_ppl | PPL ~63.3 through α=0.7; α=1: add 5.64e9 ± 0.87e9, mult 6.10e8 | baseline 63.27 holds (hook, correct L31). Mult α=1 matches. **Add α=1 in current CSVs: 9.6–12.5e9** (mean ≈1.07e10), not 5.64e9: the table is stale | `eval_l31_perplexity.py` → `artifacts/l31_patch/perplexity_sweep_seed*.csv` | number changed (add α=1) |
| 26 | discussion L466–469 (limitations) | PPL 99.8 at α=0.995 (+25%), acc 0.98 | 99.8 is the L31-skip bug. Correct: 80.8 (+28%) at restricted 0.976 / gen 0.84 ("n"); for " n" 95.1 (+50%) at gen 0.983. Mult: 69.4 / 69.6 | `ppl_eval.py` | number changed |
| 27 | discussion L477–480 | rescaling to ‖h‖ is "left to future work" | done: scaled α=0.2 → gen_acc 0.955/0.988, KL 2.05/1.22, PPL 81.3/69.8 (W_CE " n"); closed form has lower KL | `greedy_eval.py`, `ppl_eval.py` | claim withdrawn (now a result) |
| 28 | sec:l31 L378–383; tab:l10_sweep (add) | L10: CE < MSE (0.26 vs 0.305 at α=0.5); table MSE .290/.305/.280/.015, CE .265/.260/.230/.040 | current artifacts: MSE .290/.300/.275/.005, CE **.295/.305/.280/.000**, so CE ≥ MSE. The conclusion "both within baseline noise" stands, but the direction of the difference flips | `l31_patch.py` → `artifacts/l31_patch/comparison_l10_vs_l31_seed42.md` | number changed |
| 29 | tab:l10_sweep (CE mult) | baseline 0.010, then .010/.010/.005/.020 | current: .030/.030/.035/.030/.005. The old column comes from the "+" prompt era (baseline 0.010 = contaminated) | `artifacts/l31_patch_mult/comparison_l10_vs_l31_seed42.md` | number changed |
| 30 | discussion L446–454 | α=1 = logit lens by construction; informative: L31≫L10 and the norm mechanism | holds; add: closed-form equivalence and the Pareto frontier as the main result | — | holds |
| 31 | discussion L424–433 ("Why CE works") | CE through lm_head "forces W to discover exactly those directions" | those directions come out in closed form, without training; on add CE adds nothing to the Pareto frontier (closed form is above), on mult +3–5 points | `closed_form_probe.py`, `pareto_eval.py` | claim reframed |
| 32 | discussion L458–462; app:crossmodel L617–623 | Qwen needs "alternative evaluation"; probe ≥0.999 at α=1 "confirming… regardless of architecture" | probe=1.0 at α=1 for any W (random included); Qwen emits `' '` first in 100% of prompts, so a last-position patch cannot reach the digits; probe at α=0.5: trained 0.947 < random 0.984 | `cross_model_recheck.py` | claim withdrawn |
| 33 | app:seeds L628–639 | all 5 seeds give identical accuracy/PPL; "<0.1% shift" below α=1 | accuracy: holds on eval200, on test ±0.001–0.003. Explanation: the seeds' W are almost orthogonal, but their visible maps agree (CKA 0.98–0.99). "<0.1%" holds only on the {0,.3,.5,.7} grid; at α=0.995 it is +28% | `closed_form_probe.py`, `ppl_eval.py` | holds + clarification |
| 34 | sec:multitask L399–401 | mult seed 42: train loss 0.025, val 100% at 5000 epochs | a training log proves nothing | — | **remove** |
| 35 | app:failure (SVCCA, Clean, Embed, multi-layer, adapter) | archived experiments | not affected by the v4 bugs | `archive/` | *not rechecked* |

## What gets rewritten from scratch and what gets point fixes

**Rewrite from scratch:**
- abstract and intro (2 barriers → closed-form equivalence + norm + scope limited to Phi-2);
- sec:ce "Results" and "Why CE works" (#17, #31);
- tab:controls + nonlinear paragraph → matched-KL (#18–19);
- tab:alpha_sweep + fig:alpha_add/mult/cross_task → gen_acc, dense grid, scaled column (#21);
- limitations (#26–27, #7);
- app:crossmodel (#32);
- the new erratum section (10 items, below).

**Point fixes:**
- #9–11, #15–16 (description of W_CE training);
- #23–24 (norms);
- #25 (add α=1 PPL in tab:seed_ppl);
- #28–29 (tab:l10_sweep from current artifacts);
- #33 (seeds).

**Unchanged:** #3–5, #13, #14, #18, #22, #30, #35.

**Remove:** #20, #34, cos −0.0005 in #17.

## Erratum: 11 items
1. Answer tokens: scored on `"n"` rows, Phi-2 emits `" n"`.
2. Layer 31 skipped in the PPL fine grid (`margin_analysis.py`): 99.8 → 80.8 at α=0.995.
3. `margin_analysis.py` used add weights for mult; W_ce_scaled/PCA controls have no generating script.
4. Norm ratio 0.7% → 0.14% (was divided by ‖h_L10‖).
5. Cross-model probe is trivial (random W matches trained); Qwen emits `' '` first; transfer shown only on Phi-2.
6. "No layer-normalization layers are included" — W_CE is trained through `final_layernorm` (#15–16).
7. tab:l10_sweep stale: mult column from the "+"-prompt era; add CE vs MSE order flips (0.305 vs 0.300); "within noise" conclusion holds (#28–29).
8. tab:seed_ppl: add PPL at α=1 ≈ 1.07e10, not 5.64e9 (#25).
9. Norm "100–200× smaller" → ~700× add / ~950× mult; mult ‖h‖ = 240.1, not 225.8 (#23–24).
10. "LM quality unaffected at α<1" / "no effect at α≤0.7": artifact of norm and the coarse grid (#2, #8).
11. MSE logit lens 0.012 (hardcoded in `figures/generate_paper_figures.py` figure_b) → 0.008 add / 0.018 mult restricted, 0.000 / 0.006 greedy (`mse_vs_ce_check.py`); figure_b replaced by tab:mse_vs_ce.

Decisions (v4 review): title kept; erratum = table + intro paragraph (items 1, 5, 10 change conclusions; closed form is a new result, not an erratum item); figure_b removed.
