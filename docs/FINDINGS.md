# Findings — Grokking Geometry Transfer Experiments

Phase-by-phase narrative and complete list of findings from the research.

---

## v4 corrections (in progress, branch `fix/v4-erratum`)

Numbers below in this file are v3 unless marked. Corrections found so far (scripts in `src/pipeline/`, results in `artifacts/greedy_eval/`):

1. **Answer tokens.** v1–v3 scored argmax over `encode(str(n))` ("n", no space); after the prompt's ` =` Phi-2 puts ~83–85% of its mass on " n" and ~0.1% on "n". Greedy (full-vocab) accuracy of the published W at α=0.995: 0.84 (add) / 0.61 (mult), not 0.98. W retrained on " n" rows: 0.983 / 0.982 (`greedy_eval.py`).
2. **Layer 31 skipped in `margin_analysis.py`.** It used `output_hidden_states[31]` (= output of layer 30). Last-token WikiText PPL baseline is 63.3, not 80.7; at α=0.995 the published W gives 80.8 (+28%), not 99.8 (`ppl_eval.py`). Crossing-α conclusions survive on the true L31 output: 85.6% of flipping examples flip within α∈[0.95,1] (v3: 86%), all stay correct (`crossing_eval.py`). L10-vs-L31 and `cross_model_probe.py` use forward hooks and are unaffected.
3. **`margin_analysis.py` used add weights for mult**, and add-only ("+") activations for its W_self/PCA controls. Its `W_ce_scaled` / `W_ce_pca` weights are produced by no script in git history (results unreproducible).
4. **Norm ratio** ‖W_CE f‖/‖h_L31‖ is 0.14%, not 0.7% (old figure divided by ‖h_L10‖).
5. **Closed form.** W_closed = pinv(U_ans)·W_U^SLM (no training) is on or above the W_CE accuracy-vs-KL frontier on addition and within 3–5 points on multiplication (`closed_form_probe.py`, `pareto_eval.py`). The α S-curve is set by scale alone (LayerNorm scale invariance).
6. **Cross-model probe does not test model-specific processing** (`cross_model_recheck.py`). The probe reads the hidden state right after the last-layer patch, so the target model does no computation on the injected state. With current W_CE (layernorm-inclusive, ‖W f‖≈0.32 vs ‖h‖≈226) the Phi-2 probe at α=0.5 is 0.713 (unpatched 0.709); the published 0.9996 dates from 62f726d, before the layernorm-inclusive retraining, and is not reproducible with current weights. For Qwen2-Math (W_CE trained without layernorm, ‖W f‖≈17 vs ‖h‖≈479) the α=0.5 probe is 0.947 for trained W_CE, but 0.984 for a **random** W of equal norm and 0.983 for W_CE's null-space part alone: the probe measures linear decodability of the injected SLM features, which any injective W of sufficient norm provides. At α=1 every W, random included, gives probe 1.000 (X = W f). Qwen's unpatched next token is ' ' for every prompt, so a last-position, last-layer patch cannot set the answer digits in natural decoding. "W_CE resonance is model-independent" (Finding 15) is not supported.

---

## Phase 1: Foundation — Training Grokked Models

**Files:** `train.py`, `train_small.py`, `model.py`, `configs.py`

- Train Small (128-dim) and Big (512-dim) transformers on (a+b) mod 97
- Small used as steering "source", Big as steering "target"

**Obstacles:**
- Grokking takes 5k–13k epochs; Big trains slower (~20k epochs)
- Weight decay of 1.0 is critical for grokking (L2 regularisation forces circuit formation)

**Results:**
- Both models reach val_acc = 1.0
- Small model checkpoints saved to `artifacts/small/best_model.pth`
- Big model checkpoints saved to `artifacts/big/best_model.pth`

---

## Phase 2: Fourier Structure Verification

**File:** `verify_fourier.py`

**Purpose:** Confirm the small model learns circular Fourier features (as predicted by the Fourier Hypothesis: networks learn in frequency space).

**Results:**
- PCA of activations on diagonal pairs (n, 0) shows clear circular structure
- Probe acc on small model = 1.0000
- Probes saved to `artifacts/probes/`

---

## Phase 3: LLM Probing

**Files:** `experiments/probe_phi2.py`, `experiments/scan_models.py`

**Purpose:** Check whether large pre-trained LLMs encode modular arithmetic in their residual stream.

**Models tested:**
1. **Phi-2** (microsoft/phi-2): probe max acc = 0.4083, best at layer 30
2. **Qwen2-Math-1.5B** (Qwen/Qwen2-Math-1.5B): best probe accuracy among tested
3. **DeepSeek-Math-7B** (deepseek-ai/deepseek-math-7b): tested, results in `artifacts/probe_results/`
4. **Phi-3-mini-4k** (microsoft/Phi-3-mini-4k-instruct): tested

**Key finding:** All LLMs encode some structure (>> random 1/97 ≈ 0.0103) but far weaker than the grokked small model (1.0). Structure concentrates in later layers.

**Obstacles:**
- Network connectivity issues prevented downloading lm_eval benchmarks for degradation testing

---

## Phase 4: Steering with Random Projection

**Files:** `experiments/steering.py`, `experiments/eval_degradation.py`, `experiments/interpret.py`

**Purpose:** Extract a steering vector from the small model (high-confidence minus low-confidence activations) and apply it to Phi-2 via a random orthogonal projection 128→2560.

**Results:**
- Steering delta = +0.005 (negligible, from baseline 0.240 to 0.245)
- No degradation measurement possible (lm_eval unavailable)

**Root cause:** Random orthogonal projection destroys the geometric structure. A 128-dim steering vector embedded into 2560 dim via random rotation loses all directional information relevant to Phi-2's computation.

---

## Phase 5: Learned Projection (Experiment A)

**File:** `experiment_a.py`

**Purpose:** Replace random projection with a *learned* linear map W: 128→2560, trained via MSE to match small model activations → Phi-2 layer 30 activations.

**Results:**
- Cosine similarity (test): **0.3264** (vs 0.85 threshold for "good")
- Projected probe acc: **0.9968** (misleading — W mostly preserves small_acts structure, doesn't converge to target)
- Steering delta: **+0.0000** (no effect)

**Obstacle: Tokenizer mismatch**
- Small model input: raw token IDs [0..96] → learned embedding
- Phi-2 input: BPE-tokenised number strings ("0", "1", ...)
- These create fundamentally different activation geometries that a linear map cannot bridge
- W outputs still "look like" small_acts, not Phi-2_acts (MSE=20.4)

**Key realisation:** Tokenizer gap may be the primary barrier. This motivated the Clean Experiment.

---

## Phase 6: Clean Experiment (Same Tokenizer)

**File:** `clean_test.py`

**Purpose:** Eliminate the tokenizer confound by comparing Small vs Big models that share identical vocabulary (raw token IDs 0–96).

**Setup:**
- Train W: 128→512 to map A[last] activations → B[last] activations
- Same tokenizer, same task, same training regime

**Results:**
| Metric | Value |
|--------|-------|
| Cosine similarity (test) | **0.2966** |
| Projected probe acc | **0.9362** |
| Steering delta | **0.0000** (ceiling effect — B already 1.0) |

**Key findings:**
1. Tokenizer gap was NOT the primary barrier — cos_sim is still ~0.30
2. Models of different scales learn linearly incommensurable activation geometries
3. Linear separability (probe) partially transfers (93%), but directional geometry (cos_sim) does not
4. Ceiling effect: B at 1.0 leaves no room for steering improvement

**Artefacts:** `artifacts/projection/` and `artifacts/steering/`

---

## Phase 7: Line A — Multi-layer Alignment

**File:** `experiments/line_a.py`

**Purpose:** Test whether aligning layers by functional similarity (rather than naive last-layer pairing) improves geometry transfer, and whether steering can be evaluated via noise injection (circumventing the ceiling effect).

**Method:**
1. SVCCA heatmap (PCA-truncated CCA with k=20) over 2×6 layer pairs
2. Noise injection: add Gaussian noise to B's embeddings, test if W(steering_A) recovers accuracy
3. Degradation test: measure accuracy drop when steering is applied to clean inputs

**Results:**

*SVCCA Heatmap:*
```
      B[0]   B[1]   B[2]   B[3]   B[4]   B[5]
A[0]  0.737  0.701  0.646  0.595  0.571  0.180
A[1]  0.464  0.457  0.439  0.382  0.320  0.835
```
- Best pair: **A[1]↔B[5] = 0.835** (last layers — positional alignment)
- A[0]↔B[5] = 0.180 (least aligned — early vs late)
- Conclusion: layers align **by position**, not cross-functionally

*Noise Injection:*
| σ | none | random | learned |
|---|------|--------|---------|
| 0.10 | 0.994 | 0.998 | **1.000** |
| 0.20 | 0.952 | 0.932 | 0.932 |
| 0.50 | 0.090 | 0.086 | 0.082 |

- At σ=0.10, steering shows slight recovery (1.0 vs 0.994), but random vector also helps (0.998)
- At σ≥0.20, no steer outperforms noise

*Degradation:*
- Up to α=5.0, accuracy stays at 1.0
- At α=10, accuracy drops marginally to 0.982 (lossless steering)

**Obstacles:**
1. **CCA overfitting:** Raw CCA on 128/512 dims with 2823 samples gave near-1.0 correlations for all pairs. Fixed with SVCCA(k=20).
2. **Noise calibration:** Original σ ∈ {0.5, 1.0, 2.0} destroyed all signal; calibrated by measuring embedding norms (mean=22.65) and selecting σ ∈ {0.05, 0.10, 0.20, 0.50}.
3. **Seaborn missing:** Used matplotlib for heatmap instead.

**Key finding:** W(steering_A) is well-aligned with B's solution (no degradation) but does not carry *specific algorithmic direction* that is distinguishable from a random vector under noise. This is consistent with cos_sim=0.30: linear separability survives, directional geometry does not.

**Output:** `artifacts/line_a/`

---

## Phase 8: Line B — Proxy Tokenization Deep-dive

**File:** `experiments/line_b.py`

**Purpose:** Detailed analysis of *why* the projected probe reaches 0.93 despite W's low cos_sim. Is the linear separability genuine or artefactual?

**Results:**
| Metric | Value |
|--------|-------|
| Test accuracy | **0.9303** (consistent with clean test 0.936) |
| Per-class mean | 0.9354 ± 0.0808 |
| Per-class min | 0.7143 (class 5) |
| Per-class max | ~1.000 (multiple classes) |
| Random baseline | 0.0103 |

**Confusion Matrix:** Systematic errors are sparse; most classes are cleanly separated. Worst classes (5, 82, 73, 94, 86) show moderate confusion but no clear residue pattern.

**Layer-wise probe comparison produced:**
| Model | Layer | Probe Acc |
|-------|-------|-----------|
| A | 0 | 0.0000 |
| A | 1 | 1.0000 |
| B | 0 | 0.0000 |
| B | 1 | 0.0083 |
| B | 2 | 0.2822 |
| B | 3 | 0.8347 |
| B | 4 | 0.9976 |
| B | 5 | 1.0000 |

**Key finding:** The projected probe (0.93) sits between B[3] (0.83) and B[4] (0.998) — W preserves about as much linear structure as B has at its mid-late layers three-quarters through the network. This is genuine partial geometry transfer: the information exists in some linear subspace, even though the full directional structure is lost.

**Output:** `artifacts/line_b/`

---

## Phase 9: Embed Patch — Direct Input Injection into Phi-2

**File:** `embed_patch.py`

**Purpose:** Eliminate the projection problem entirely. Instead of projecting activations (which failed across all prior experiments), project *embeddings* at the input level — train a linear map from small model token embeddings (R^128) to Phi-2 token embeddings (R^2560), then feed Phi-2 via `inputs_embeds` bypassing BPE tokenization. This tests whether the barrier is technical (projection) or fundamental (representation type).

**Method:**
1. Extract `embed_A` from small model [97×128] and Phi-2 target embeddings [97×2560] (mean over subword BPE tokens for numbers 10–96)
2. Train `W_emb: 128→2560` on 97 points with MSE + orthogonality loss `||W^T W - I||` to force isometry
3. Evaluate Phi-2 accuracy on 200 random pairs under two conditions:
   - **Text baseline:** standard text prompt `"# (a + b) % 97 ="`
   - **Treatment:** `phi2(inputs_embeds=W_emb(embed_A([a,b])))` — no text context
4. Probe on **pre-layer activations** (input to `layers[0]`, before any transformer computation) with logistic regression on 1000 samples

**Results:**

*W_emb training (97 points, 5000 epochs):*
| Metric | Value |
|--------|-------|
| Final MSE | 0.000274 |
| Orthogonality loss | 0.000010 (near-perfect isometry) |
| Cosine similarity | **0.8153** (geometry preserved) |

*Accuracy:*
| Condition | Acc | vs Random |
|-----------|:---:|:---------:|
| Text baseline | **0.2400** | 23× random |
| inputs_embeds | **0.0100** | = random (1/97) |
| Delta | **−0.2300** | significant drop |

*Probe on pre-layer activations:*
| Condition | Probe Acc | Meaning |
|-----------|:---------:|---------|
| Text | 0.0100 | random — no structure in embeddings |
| inputs_embeds | 0.0167 | random — no structure in projected embeddings |

**Key finding:** Despite W_emb being a near-perfect isometry (cos=0.82), Phi-2 produces random outputs when given bare number embeddings with no text context. The modular arithmetic structure in Phi-2 is **not stored in the embedding layer** — it is *computed* through transformer layers from the task-describing text prompt. The probe at 0.01 confirms this: neither native nor projected embeddings contain linear separability.

**Interpretation — the final piece:**
The grokked small model *compiles* the algorithm into its weights (Fourier circles in embedding space, probe=1.0 from layer 1). Phi-2 *simulates* the algorithm via language processing — the probe structure appears only at layer 30 (max=0.41) and only when the text prompt provides task context. These are **fundamentally different mechanisms:**

| | Grokked Model | Phi-2 |
|---|---|---|
| Representation | Compiled (weight-stored) | Simulated (context-computed) |
| Geometry location | Embeddings + all layers | Layer 30 only |
| Transferable? | — | No (needs text prompt) |

Linear transfer between compiled and simulated representations is impossible regardless of projection quality, tokenizer alignment, or layer selection. The hypothesis is conclusively falsified.

**Output:** `artifacts/embed_patch/`

---

## Natural Adapter — Phi-2 Residual Stream from Natural Language

**File:** `experiments/natural_adapter.py`, `experiments/eval_natural_adapter.py`

**Purpose:** Inverse of Embed Patch. Instead of asking "can we inject grokked structure into Phi-2?", ask "does Phi-2's residual stream already contain enough information about (a+b) mod 97 that a linear adapter can read it directly — without the small model?"

**Method:**
1. Generate all P²=9409 pairs, assign each one a random template from 4 diverse natural language prompts (seed=42, uniform)
2. Collect Phi-2 residual stream activations at layers 20, 25, 28, 30 (one pass, multi-hook, attention-masked for variable-length prompts)
3. Train linear adapter (`nn.Linear(2560, 97)` with AdamW + CrossEntropyLoss, 1000 epochs) per layer
4. Compare with `LogisticRegression` baseline (sklearn) and Phi-2 LM head accuracy (0.235)
5. Template generalization test: 500 pairs × 4 templates, train on T0 `"what is (a + b) mod 97?"`, test on T1/T2/T3

**Templates:**
```
T0: "what is ({a} + {b}) mod 97?"
T1: "calculate ({a} + {b}) modulo 97"
T2: "{a} + {b} mod 97 ="
T3: "if I add {a} and {b} and take remainder when divided by 97 what do I get"
```

**Results:**
| Layer | nn.Linear (AdamW) | LogisticRegression |
|-------|-------------------|--------------------|
| 20 | 0.0067 | 0.0028 |
| 25 | 0.0205 | 0.0156 |
| 28 | 0.0400 | 0.0322 |
| 30 | **0.0446** | 0.0322 |

| Condition | Accuracy | Notes |
|-----------|:--------:|-------|
| Random (1/97) | 0.0103 | baseline |
| Phi-2 LM head | **0.235** | text prompt, full 32-layer decode |
| **Best adapter (L30)** | **0.045** | barely above random |

*Template generalization (T0 → cross, LogisticRegression):*
| Train → Test | Best L | Acc |
|--------------|--------|:---:|
| T0 → T0 | 20 | 1.0000 (in-domain — memorised) |
| T0 → T1 | 30 | 0.0200 |
| T0 → T2 | 25 | 0.0140 |
| T0 → T3 | 30 | 0.0240 |
| T1 → T1 | 28 | 0.0467 |
| T2 → T2 | 28 | 0.1200 |
| T3 → T3 | 20 | 0.0400 |

**Key finding:** Adapter accuracy (best=0.045 at L30) is near random (0.010) and far below Phi-2 LM head (0.235). This confirms the Embed Patch conclusion from the opposite direction: Phi-2's arithmetic ability is **computed through the full 32-layer transformer** and decoded by the LM head, not stored linearly in any single layer's residual stream. A linear probe at any late layer cannot extract the answer, even though the LM head can.

Template generalization fails (T0→T1/T2/T3 ≈ 0.02) — the adapter learns surface patterns specific to each template's tokenisation, not the underlying arithmetic. The best in-domain accuracy (T2→T2 = 0.120) comes from the template closest to the original probe prompt `"{a} + {b} mod 97 ="`, confirming prompt format critically affects residual stream structure.

**Comparison with Phase 3 (probe_phi2.py):** The original probe achieved 0.41 on `"# (a + b) % 97 ="` at L30 — much higher than any natural template (0.04–0.12). The `#` prefix and parentheses create a more structured residual representation than diverse natural language. But even 0.41 is far below the grokked model's 1.0.

**Interpretation:**
- LM head was NOT a bottleneck — Phi-2 really does need all 32 layers to compute the answer
- Linear separability in residual stream depends on prompt format consistency
- With diverse natural language, the residual stream does not contain a linearly readable answer
- This is consistent with the "compiled vs simulated" hypothesis: Phi-2 simulates arithmetic via language processing distributed across all layers, not compiled into any single representation

**Output:** `artifacts/natural_adapter/`

---

## Phase 10: CE Projection — Resolving the Transfer Problem

**Files:** `ce_projection.py`, `l31_patch.py`

**Purpose:** The residual patch experiment showed that W trained with MSE achieves probe=1.0 but logit lens=0.005 — the information is in the projected vector but lm_head cannot read it due to misalignment. This phase tests whether training W via **CrossEntropy through frozen lm_head** (instead of MSE on activations) resolves the alignment, and whether patching at the **last layer (L31)** avoids the context/geometry conflict.

### Part A: CE-trained W (ce_projection.py)

**Method:** Train `W_ce: nn.Linear(128, 2560)` via CE through frozen lm_head + final_layernorm on 6586 training pairs, 5000 epochs. Compare with W_MSE trained on the same data to match Phi-2 L10 activations.

**Results:**

| Metric | W_MSE (L10) | W_CE |
|--------|:-----------:|:----:|
| Logit lens | 0.0117 | **1.0000** |
| Probe on W(h) | 1.0000 | 1.0000 |
| Cos sim vs L10 targets | 0.1441 | 0.0000 |

W_CE achieves perfect logit-lens accuracy — **MSE was the sole cause of lm_head misalignment**. However, W_CE finds directions orthogonal to Phi-2's L10 activations (cos_sim=0.0), and patching at L10 degrades text accuracy vs W_MSE (α=0.5: 0.260 vs 0.305). The context/geometry conflict persists at intermediate layers.

### Part B: L31 Patch (l31_patch.py)

**Method:** Patch the same W_CE and W_MSE at Phi-2's **last layer (L31)** — the layer immediately before lm_head, where no further computation can corrupt the injected signal.

**Results:**

| Alpha | W_MSE L10 | W_MSE L31 | W_CE L10 | **W_CE L31 (old)** | **W_CE L31 (current)** |
|-------|:---------:|:---------:|:--------:|:------------------:|:----------------------:|
| 0.3 | 0.290 | 0.235 | 0.295 | **0.490** | **0.250** |
| 0.5 | 0.305 | 0.235 | 0.300 | **0.705** | **0.265** |
| 0.7 | 0.285 | 0.235 | 0.280 | **0.995** | **0.290** |
| 1.0 | 0.015 | 0.010 | 0.040 | **1.000** | **1.000** |

W_CE at L31 achieves **perfect accuracy (1.0) at α=1.0**; at coarse 5-point resolution (α∈{0.0, 0.3, 0.5, 0.7, 1.0}), intermediate α appears flat at baseline. Fine-resolution analysis (73 α points, n=2823) reveals a continuous S-curve: 86% of non-baseline examples flip within Δα ≈ 0.05 (α∈[0.95, 1.0]), with zero non-monotonic transitions. The old no-layernorm W_CE numbers (α=0.7→0.995, etc.) were an artifact of training in the wrong representational space. W_MSE at L31 does nothing (all α = baseline 0.235).

**Key findings:**
1. **CE through lm_head resolves barrier 1:** W_CE logit lens = 1.0, proving MSE was misaligning W from decoding directions
2. **The "discontinuous override" was a coarse-grid artifact — the true transition is a sharp-threshold S-curve.** At 5-point resolution (α∈{0.0, 0.3, 0.5, 0.7, 1.0}), W_CE appears flat at baseline (0.235) through α=0.7, then jumps to 1.0 at α=1.0 — an apparent step. Fine-resolution analysis (73 α points, n=2823, seeds 42–46) reveals the transition is continuous: 0.281@α=0.7, 0.318@α=0.9, 0.496@α=0.98, 0.719@α=0.99, 0.983@α=0.995, 1.0@α=0.999, with 86% of non-baseline examples flipping within Δα ≈ 0.05 and zero non-monotonic transitions. The old no-layernorm numbers (α=0.7→0.995, etc.) reflected W_CE operating in the wrong representational space (see Barrier 1, main paper §4). Under the architecturally correct layernorm-inclusive objective, the mechanism remains the same — norm mismatch from layernorm-inclusive training — but the transition is a steep continuous S-curve, not a discrete cliff.
3. **Neural function call works:** a grokked model's computed state can be injected into an LLM's final residual layer at α=1.0 to directly produce correct output tokens, bypassing all intermediate computation

**Interpretation — the final resolution:**
The series' core question was whether grokked representations are geometrically transferable. The answer is **yes, with the right interface**:
- W must be trained with **CE loss through the target's lm_head**, not MSE on activations
- Injection must happen at the **last layer** where no further computation can interfere
- The mechanism is a **norm-mismatch-induced sharp threshold**: W_CE's output norm is ~0.14% of Phi-2's L31 residual norm (0.32 vs 225.6; the earlier "~0.7%" divided by the L10 norm 48.3), making the injected signal negligible at α<1.0 except within Δα ≈ 0.05 of full replacement, where the continuous S-curve resolves as the injected state begins to dominate

The earlier experiments (clean test, residual patch, nonlinear adapter) all failed because they used MSE training, intermediate-layer injection, or both — each alone was sufficient to block transfer.

**Output:** `artifacts/ce_projection/`, `artifacts/l31_patch/`

---

## Obstacles Summary

| # | Problem | Where | Fix |
|---|---------|-------|-----|
| 1 | `sklearn` not in base Python env | all experiments | Use `.venv/` virtual environment |
| 2 | CCA overfitting on (2823, 128/512) — all pairs ~1.0 | `experiments/line_a.py` | SVCCA with PCA truncation k=20 |
| 3 | Noise σ ∈ {0.5, 1.0, 2.0} annihilates signal | `experiments/line_a.py` | Embedding norm calibration → σ ∈ {0.05, 0.10, 0.20, 0.50} |
| 4 | `seaborn` not installed | `experiments/line_a.py` | Drop-in replacement with `matplotlib` |
| 5 | Baseline B=1.0 — no headroom for steering | `clean_test.py`, `experiments/line_a.py` | Noise injection + degradation as alternative metrics |
| 6 | Network unavailable for lm_eval downloads | `experiments/eval_degradation.py` | Skipped; used local eval instead |
| 7 | model_a not needed for line_a but imported | `experiments/line_a.py` | Removed unused load |
| 8 | `nn.Linear` outputs require grad by default | `experiments/line_b.py` | Added `requires_grad_(False)` after loading `W.pth` |

## Key Findings

1. **Tokenizer mismatch is NOT the primary barrier** — the Clean Experiment (identical tokenizers) still yields cos_sim=0.30
2. **Linear maps between different-dimensional residual streams cannot transfer full geometric structure** — cos_sim plateaus at ~0.30 regardless of conditioning
3. **Linear separability partially transfers** (probe=0.93–0.94) even when cos_sim is low — the algorithmic information lives in a subspace that W preserves, but directional information is lost
4. **Steering only works when cos_sim > ~0.7** — never achieved across model scales
5. **Layers align by position, not cross-functionally** (SVCCA heatmap: A[1]↔B[5], not A[0]↔B[3])
6. **Noise injection is a viable alternative metric** for steering evaluation when baseline is saturated, but the steering effect in this setup is indistinguishable from random
7. **Grokked models compile algorithms; LLMs simulate them via language** — the Embed Patch experiment (cos=0.82, acc=0.01) proves the gap is fundamental: the grokked model's Fourier geometry is weight-stored, while Phi-2's probe structure (~0.41 at layer 30) is computed from text context. These are incommensurable representation types — compiled vs simulated — and no linear method can bridge them.
8. **Phi-2 needs all 32 layers to compute the answer** — the Natural Adapter experiment (best linear readout = 0.045 vs LM head = 0.235) confirms the LM head is not a bottleneck. The answer is computed through the full stack, not linearly separable at any single residual layer. Template format critically determines residual structure (T2→T2 = 0.12 vs T3→T3 = 0.04 vs Phase 3 probe = 0.41 on `"# (a + b) % 97 ="`).
9. **CE through frozen lm_head resolves W→lm_head alignment** — training the projection W via CrossEntropy (instead of MSE) achieves logit lens = 1.0. MSE was the sole cause of lm_head misalignment across all prior experiments.
10. **Neural function call works: inject grokked state at L31 → perfect accuracy at α=1.0.** W_CE trained through the architecturally correct layernorm-inclusive objective achieves logit-lens accuracy = 1.0 and, injected at full strength at L31, perfect task accuracy (1.0) on both operations. The transition from baseline to perfect accuracy is a continuous S-curve compressed into Δα ≈ 0.05 (86% of non-baseline examples flip within α∈[0.95, 1.0]), which the original 5-point grid sampled as an apparent step. The "discontinuous override" of v2.0.0 was a measurement-resolution artifact. The mechanism is a norm mismatch (W_CE output norm ≈ 0.14% of Phi-2's L31 residual norm; earlier "0.7%" used the L10 norm) that shifts the transition to α values near 1.0. Grokked representations are transferable, but the injection-strength response is a sharp threshold, not a blended tradeoff.
11. cos_sim between different-dim residual streams plateaus at ~0.30 regardless of conditioning
12. **L31 injection accuracy — corrected from v2.0.0.** The transition is a continuous S-curve compressed into Δα ≈ 0.05, not a discontinuous cliff. At coarse 5-point resolution (α∈{0.0, 0.3, 0.5, 0.7, 1.0}, n=2823), accuracy appears flat at baseline (0.235 add, 0.030 mult) then jumps to 1.0 at α=1.0. Fine-resolution analysis (73 α points, 5 seeds) resolves the intermediate values: 0.281@α=0.7, 0.318@α=0.9, 0.496@α=0.98, 0.719@α=0.99, 0.983@α=0.995, 1.0@α=0.999. 86% of non-baseline examples flip within α∈[0.95, 1.0]; zero non-monotonic transitions across all examples. The mechanism holds: `final_layernorm`'s scale invariance collapses W_CE's output norm to ~0.14% of Phi-2's L31 residual norm (earlier "~0.7%" used the L10 norm), shifting the S-curve to α values near 1.0.
13. **Perplexity at operating α — corrected from v2.0.0.** The PPL transition is continuous, not a discrete override. Fine-resolution analysis (73 α points, 5 seeds) on WikiText-2: PPL is flat through α=0.95 (~80.7), then rises smoothly — α=0.98→81.1, α=0.99→83.4, α=0.995→99.8, α=1.0→~10¹⁰. The catastrophic collapse at α=1.0 is real, but it is preceded by a continuous 25% degradation (80.7→99.8). The coarse 5-point grid (α∈{0.0, 0.3, 0.5, 0.7, 1.0}) sampled only the flat region and the endpoint, producing the misleading "discrete override" claim. The corrected picture is a continuous but steep rise, not a jump.
14. **Cross-model comparison with Qwen2-Math invalidated by tokenizer mismatch:** Qwen2-Math's BPE splits 87/97 numbers → only 10 unique lm_head outputs. W_CE logit lens capped at 7.3%. The hypothesis "math-pretrained LLMs resonate better" is untestable via lm_head.
15. **Cross-model probe (bypasses tokenizer):** probe on W_CE-injected L_last converges for all models. At α=0.5: Phi-2=0.9996, Qwen2-Math=0.9848 — W_CE dominates and model-specific differences vanish. Math pretraining does not improve W_CE resonance.
16. **Control experiments: all linear controls FAIL** under the layernorm-inclusive CE objective. Addition controls = 0.0000 ± 0.000; multiplication = 0.015–0.019 (near chance given label-0 imbalance). Grokked achieves 1.000 ± 0.000 on both ops.
17. **Multiplication baseline bug (historical):** The OP_SYMBOL prompt-hardcoding bug caused multiplication's L31 α=0.5 accuracy to be measured as 0.370; correcting the prompt raised this to 0.660 under the pre-layernorm-fix W_CE. Now superseded by Finding #12 (layernorm-inclusive: 0.030).
18. **Multiplication label imbalance confound:** For modular multiplication, label 0 appears 193× vs 96× for labels 1–96. Chance baseline rises from 1/97 ≈ 0.0103 to ~0.019. Onehot/random controls achieving ~0.015–0.019 on multiplication is entirely explained by this imbalance — not evidence of arithmetic structure.

19. **Repository restructured for v2.0.0.** v1.0.0's Zenodo archive (DOI `10.5281/zenodo.21100972`) is superseded by v2.0.0 — cleaned history, separated pipeline/archive layout, fixed training bugs, verified grokking.

---

## v3.0.0 Correction (2026-07-15)

Findings #10, #12, and #13 above are corrected from their v2.0.0 versions. The original claims — "discontinuous override," "discrete cliff," "abrupt PPL collapse from baseline to 10⁹" — reflected a coarse-grid measurement artifact. Fine-resolution analysis (73 α points, n=2823, 5 seeds) reveals:

- **Accuracy transition is a steep but continuous S-curve,** compressed into Δα ≈ 0.05 (86% of non-baseline examples flip within α∈[0.95, 1.0]). At coarse 5-point resolution (α∈{0.0, 0.3, 0.5, 0.7, 1.0}), the S-curve samples only the flat region and the endpoint, producing an apparent step.
- **Perplexity transition is continuous,** not a discrete jump. PPL rises from ~80.7 (flat through α=0.95) to 99.8 at α=0.995 before the catastrophic collapse to ~10¹⁰ at α=1.0 — a 25% continuous degradation preceding the final collapse, not a clean override.
- **The mechanism (norm mismatch from layernorm-inclusive training) is unchanged.** The correction is only to the measurement: the transition is steep but continuous, sampled at inadequate resolution in v2.0.0.
- All other findings (1–11, 14–19) are unaffected. See `CHANGELOG.md` for the full version history.

---

## Mid-layer injection (negative result, 2026-12-23)

Finding 21. Question: does injecting before the last layer cost less, and does Phi-2 then *use* the injected answer? Tables are in `artifacts/mid_layer/`; layer L means the output of `model.model.layers[L]`.

**Where the answer appears** (`logit_lens.py`, `logit_lens.csv`, n=256). On plain sums Phi-2 solves itself, the correct answer is the top token on 0.13 / 0.43 / 0.93 of prompts after L25 / L26 / L27.

**Bridge** (`mid_layer_bridge.py`, `bridge_summary.md`, n=192, SE up to ~0.03). h_L + t·M_L·softmax(z_SLM), where M_L holds class means from plain sums and differences Phi-2 answers correctly; no training. Best greedy accuracy at KL ≤ 2:

| Layer | add | mult |
|---|---|---|
| unpatched | 0.240 | 0.057 |
| 20 | 0.245 | 0.062 |
| 23 | 0.533 | 0.492 |
| 25 | 0.964 | 0.964 |
| 27 | 0.990 | 0.987 |
| 29 | 0.981 | 0.993 |
| 31 | 0.971 | 0.991 |
| 31, pinv(lm_head) | 0.955 | 0.984 |

The bridge starts working at about the depth where the answer becomes decodable. There is no clear Pareto gain over L31.

**Injected value is emitted, not used** (`mid_layer_composition.py same`, n=64). With c' injected at the last "=" of `(a + b) % 97 + 1 =`, L25–L29 output c' on 0.69–1.00 of prompts and c'+1 on at most 0.02; unpatched, Phi-2 scores 0.95 on plain `a + b + 1 =`. The class means were collected where the next token is c, so the bridge encodes "next token = c'", not "intermediate value = c'". This test alone therefore does not show that composition is impossible.

**The answer is recomputed from the operands** (`cross`, n=32; `route` and `route_late`, n=24). In few-shot `# a + b = y\n# y =` Phi-2 gives the sum on 0.97–1.00 of prompts without it ever being written in the last block. Replacing its states by its own states from a prompt with another sum:

| Donor states on | L5 | L10 | L15 | L20 |
|---|---|---|---|---|
| all positions between the operands and the final "=" | own sum 1.00 | own sum 1.00 | own sum 1.00 | own sum 1.00 |
| operands (a, +, b) | donor sum 1.00 | donor sum 1.00 | donor sum 1.00 | donor sum 0.17 |

On "=" alone the donor state also has no effect at L23–L29. Swapping only b breaks the answer without producing the donor's sum, so b does not hold a finished sum either.

**By L22 the information has moved to the read-out position itself** (`composition_route_late.csv`). The 0.17 at L20 is not redundancy with the positions in between: swapping those together with the operands barely helps (0.21). The other share is already on the final "=". Fraction of prompts that output the donor's sum:

| Donor states on | L15 | L18 | L20 | L22 | L24 |
|---|---|---|---|---|---|
| operands | 1.00 | 0.83 | 0.17 | 0.00 | 0.00 |
| between | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| operands + between | 1.00 | 0.92 | 0.21 | 0.00 | 0.00 |
| final "=" | 0.00 | 0.00 | 0.00 | 0.79 | 1.00 |
| operands + final "=" | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

At L20 swapping either the operands or the final "=" alone breaks the answer (own sum 0.04 in both cases), so both are needed there. In this format the information goes from the operands directly to the token that emits the answer; no position in between was found where an intermediate result could be written and used. This also fits the bridge results (in a different prompt format): writing to the last "=" starts to work around L23–L25, just after the transfer.

**Related work** (titles and authors checked on arXiv; not yet in `paper/refs.bib`). The routing agrees with a known mechanism rather than being a new one:

- Stolfo, Belinkov, Sachan (2023), "A Mechanistic Interpretation of Arithmetic Reasoning in Language Models using Causal Mediation Analysis", arXiv:2305.15054. Attention carries operand information to the final token, where MLPs produce the result.
- Geva, Bastings, Filippova, Globerson (2023), "Dissecting Recall of Factual Associations in Auto-Regressive Language Models", arXiv:2304.14767. Attributes of a subject are extracted to the last position, typically by attention heads.

We swapped whole residual states and did not separate attention from MLPs, so this is consistent with their account, not a replication of it. What it adds here is a reason why the mid-layer bridge acts only as a next-token override: the position it writes to is the one that emits the answer.

Hand-written weights, for comparison (background for the post, not evidence for the numbers above):

- Mehta et al. (2026), "Interpretable weight-space programming builds transparent transformers and brain encoding models" (iWSP), arXiv:2611.18114. An agent writes a small network's weights from scratch, so it controls both what is written and what reads it. Lookup tables are explicitly allowed.
- iWSP repository, github.com/csinva/weight-space-programming-autoresearch, `experiments/README.md`, line 60, commit `28ce33c`: "These tests ask whether Claude Opus 5.5 can predict what an edit will do from reading a real model's weights. Over 420 edits, the answer is mostly no." Quoted from the author's clone; not re-checked independently here, and the number is not in the paper.
- Kundu (2026), "Same Fix, Different Weights: Replicating Weight-Space Programming with Claude", arXiv:2611.20953. Counterexample to "a pretrained model cannot be edited by hand": weight edits by Claude Opus 5.5 raise Qwen3.5-0.8B on MATH-500 from 6.7% to 51.4–58.1%. All of those edits act at the output, but the original study it replicates removed an internal direction, so this is not a rule.

Interpretation, not a measurement: a hand-written table is only useful mid-network if something downstream already reads its format.

**What does not follow.** These tests do not show that composition requires a written-out intermediate result (chain of thought). Phi-2 answers plain `a + b + 1 =` on 0.95 of prompts with no intermediate sum in the text. They show only that a value injected by this bridge is not used further.

**Limits.** The routing result covers one few-shot format, plain sums, and one model. The `add1` format is weak evidence (0.34 correct unpatched). CE training through layers L..31 and WikiText PPL at mid layers were not done.

**Draft for a possible v4.1 section:**

> A class-mean bridge reaches 0.96–0.99 greedy accuracy (KL ≤ 2) from layer 25, about where the logit lens shows the answer becoming decodable, with no clear Pareto gain over the last layer. The injected state acts only as a next-token override. When the answer is needed at a later position, replacing Phi-2's own states at every position between the operands and the read-out with states from another prompt does not change the output (layers 5–24), whereas replacing the operand states at layers 5–15 moves it to the donor's sum on all prompts: the model recomputes the answer from the operand tokens. Between layers 18 and 22 this information moves directly to the read-out token, and replacing the operand and read-out states together yields the donor's sum on all prompts at every layer from 15 to 24. In the format tested, we find no intermediate-result position to write into.
