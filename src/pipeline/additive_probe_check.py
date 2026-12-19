"""Why linear controls score probe = 0.000 (below chance 1/97) on addition.

tab:controls (random_baseline.py) reports probe/logit-lens 0.000 for one-hot and
random-net controls on add, 0.015-0.025 on mult. This is not a pipeline bug:

* For (a+b) mod P, (a, c) determines b. So for a held-out pair the true label c
  never co-occurs with a, nor with b, in the probe's training pairs.
* A classifier whose class scores are additive, s_c = u_c[a] + v_c[b] (any linear
  map of one-hot(a) ++ one-hot(b)), learns to push c down for operands it never
  saw with c: the true class ranks below the seen ones, so accuracy = 0 exactly.
* For mult, (a, c) determines b only if a != 0. Label 0 co-occurs with a=0 / b=0,
  so accuracy = the fraction of such pairs (= majority-class rate).
* The untrained SmallTransformer features are ~99.8% additive (R^2 from
  one-hot(a) ++ one-hot(b)), so the random-net control behaves the same way.
* Contrast: grokked activations are only ~65% additive and linearly encode
  [cos, sin](2πk(a+b)/P) for their key frequencies (R² ~0.94 vs ~0.001 for random
  net / 0 for one-hot): they carry the interaction term that additive maps lack.

Uses the same split and probe as random_baseline.py (probe = utils.train_probe
on the 2823 test pairs). Output: artifacts/closed_form/additive_probe_check.md
Usage: python src/pipeline/additive_probe_check.py
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from utils import P, train_probe  # noqa: E402

OUT = "artifacts/closed_form/additive_probe_check.md"


def main():
    rng = np.random.RandomState(42)          # identical to random_baseline.get_split
    idx = np.arange(P * P)
    rng.shuffle(idx)
    test = idx[int(len(idx) * 0.7):]
    a, b = test // P, test % P
    X = np.concatenate([np.eye(P)[a], np.eye(P)[b]], 1).astype(np.float32)
    tr, te = train_test_split(np.arange(len(test)), test_size=0.3, random_state=42)

    lines = ["# Linear-control probe = 0: co-occurrence check (test pairs, utils.train_probe)", "",
             "| op | probe one-hot | probe one-hot·W_rand(194→2560) | test labels co-occurring with an operand in probe-train | majority-class rate |",
             "|---|---|---|---|---|"]
    for op in ("add", "mult"):
        y = (a + b) % P if op == "add" else (a * b) % P
        acc, _, _ = train_probe(X, y)
        W = np.random.RandomState(0).randn(2 * P, 2560).astype(np.float32)
        acc_w, _, _ = train_probe(X @ W, y)
        seen = {(a[i], y[i]) for i in tr} | {(P + b[i], y[i]) for i in tr}
        co = np.mean([((a[i], y[i]) in seen) or ((P + b[i], y[i]) in seen) for i in te])
        maj = np.bincount(y[te]).max() / len(te)
        lines.append(f"| {op} | {acc:.4f} | {acc_w:.4f} | {co:.4f} | {maj:.4f} |")
        print(lines[-1])

    import greedy_eval  # random_net_features = random_baseline.cache_random_activations
    lines += ["", "| random net seed | probe (add) | R² of features from one-hot(a)++one-hot(b) |", "|---|---|---|"]
    y = (a + b) % P
    for r in range(5):
        F = greedy_eval.random_net_features(r)[test]
        acc, _, _ = train_probe(F, y)
        r2 = LinearRegression().fit(X, F).score(X, F)
        lines.append(f"| {r} | {acc:.4f} | {r2:.4f} |")
        print(lines[-1])

    # Contrast: grokked features are not additive and linearly encode cos/sin(w(a+b)),
    # i.e. the interaction term cos(wa)cos(wb) - sin(wa)sin(wb) that additive maps lack.
    pa, pb = np.arange(P * P) // P, np.arange(P * P) % P
    Xall = np.concatenate([np.eye(P)[pa], np.eye(P)[pb]], 1)
    Rnd = greedy_eval.random_net_features(0)
    lines += ["", "| features (all P² pairs, add) | R² from one-hot(a)++one-hot(b) | best-5 k: mean R² of [cos,sin](2πk(a+b)/P) from features (linear) |",
              "|---|---|---|"]
    for name, F in (("grokked (small_model_activations.npy)", np.load("artifacts/small_model_activations.npy")),
                    ("random net r0", Rnd), ("one-hot(a)++one-hot(b)", Xall)):
        r2_add = LinearRegression().fit(Xall, F).score(Xall, F)
        r2k = []
        for k in range(1, P // 2 + 1):
            t = 2 * np.pi * k * ((pa + pb) % P) / P
            T = np.stack([np.cos(t), np.sin(t)], 1)
            r2k.append(LinearRegression().fit(F, T).score(F, T))
        top = np.sort(r2k)[-5:]
        lines.append(f"| {name} | {r2_add:.4f} | {top.mean():.4f} (k={', '.join(str(int(i) + 1) for i in np.argsort(r2k)[-5:][::-1])}) |")
        print(lines[-1])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
