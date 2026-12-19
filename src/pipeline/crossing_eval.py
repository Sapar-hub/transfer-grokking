"""Per-example crossing-α and per-class analysis, corrected, on the residual cache.

Replaces the crossing-α part of margin_analysis.py, which
  (1) took output_hidden_states[31] = output of layer 30 (layer 31 skipped),
  (2) always loaded add weights (ce_projection/seeds/, no _mult suffix),
  (3) scored argmax over "n" tokens without lm_head bias.

Here h is the true L31 output (cache_residuals.py), the bias is included, and
each W is scored under two metrics:
  restricted_n  argmax over the 97 "n" tokens (v1-v3 metric)
  greedy        full-vocab argmax is the answer as "n" or " n"  (seed 42 only;
                full-vocab scoring is ~70x more expensive)
crossing α  = first grid α at which the example is correct (as in v3)
stable      = example is correct at every grid α ≥ its crossing α
              (checks the v3 claim "every example that flips remains correct")

Usage: python src/pipeline/crossing_eval.py [add|mult]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
OUT_DIR = f"{A}/greedy_eval"
SEEDS = [42, 43, 44, 45, 46]
GRID = sorted(set(np.round(np.linspace(0, 0.8, 33), 6)) | set(np.round(np.linspace(0.8, 1.0, 41), 6)))  # as v3
CHUNK = 512


def get_split():
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def main():
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32)
    ln = phi2.model.final_layernorm
    Wfull, bfull = phi2.lm_head.weight.detach().clone(), phi2.lm_head.bias.detach().clone()
    del phi2
    ids_n = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    ids_sp = torch.tensor([tok.encode(" " + str(n))[0] for n in range(P)])

    _, test_idx = get_split()
    test_idx = torch.from_numpy(test_idx)
    y = torch.from_numpy(np.load(f"{A}/mod_arithmetic_labels{SUFFIX}.npy")).long()[test_idx]
    H = torch.from_numpy(np.load(f"{A}/residual_cache/phi2_L31_last{SUFFIX}.npy"))[test_idx]
    F = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).float()[test_idx]

    Ws = {}
    for s in SEEDS:
        Ws[(s, "n")] = torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed{s}.pth", weights_only=True)["weight"]
        Ws[(s, "sp")] = torch.load(f"{OUT_DIR}/weights_sp{SUFFIX}/W_ce_seed{s}.pt", weights_only=True)["weight"]

    def correct_matrix(patch, metric):
        """bool [len(GRID), N]: correct at each α."""
        out = torch.zeros(len(GRID), len(H), dtype=torch.bool)
        rows = Wfull if metric == "greedy" else Wfull[ids_n]
        bias = bfull if metric == "greedy" else bfull[ids_n]
        for i, a in enumerate(GRID):
            for s in range(0, len(H), CHUNK):
                sl = slice(s, s + CHUNK)
                h = (1 - a) * H[sl] + a * patch[sl]
                pred = (ln(h) @ rows.T + bias).argmax(1)
                if metric == "greedy":
                    out[i, sl] = (pred == ids_n[y[sl]]) | (pred == ids_sp[y[sl]])
                else:
                    out[i, sl] = pred == y[sl]
        return out

    def stats(C):
        C = C.numpy()
        any_c = C.any(0)
        first = np.where(any_c, C.argmax(0), -1)
        g = np.array(GRID)
        cross = np.where(any_c, g[np.maximum(first, 0)], np.nan)
        stable = np.array([C[f:, j].all() if f >= 0 else False for j, f in enumerate(first)])
        flipped = any_c & (first > 0)          # not correct at α=0, correct somewhere
        v = cross[~np.isnan(cross)]
        yy = y.numpy()
        pc_std = [np.nanstd(cross[yy == c]) for c in range(P) if (~np.isnan(cross[yy == c])).sum() > 1]
        return {
            "baseline_correct": float(C[0].mean()),
            "unreachable": float(np.isnan(cross).mean()),
            "mean": float(v.mean()), "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "flipped_stable": float(stable[flipped].mean()) if flipped.any() else float("nan"),
            "flip_in_095_1": float(((cross[flipped] >= 0.95) & (cross[flipped] <= 1.0)).mean()),
            "within_class_sd_median": float(np.median(pc_std)),
            "final_acc": float(C[-1].mean()),
        }, cross

    rows, crossings = [], {}
    for (s, rws), W in Ws.items():
        patch = F @ W.T
        for metric in (["restricted_n", "greedy"] if s == 42 else ["restricted_n"]):
            st, cross = stats(correct_matrix(patch, metric))
            crossings[(s, rws, metric)] = cross
            rows.append((s, rws, metric, st))
            print(f"seed {s} [{rws}] {metric:12s} " + " ".join(f"{k}={v:.4f}" for k, v in st.items()), flush=True)

    keys = list(rows[0][3].keys())
    with open(f"{OUT_DIR}/crossing{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "rows", "metric", *keys])
        for s, rws, m, st in rows:
            w.writerow([s, rws, m, *[f"{st[k]:.4f}" for k in keys]])
    np.savez(f"{OUT_DIR}/crossing_per_example{SUFFIX}.npz",
             test_idx=test_idx.numpy(), y=y.numpy(),
             **{f"s{s}_{r}_{m}": c for (s, r, m), c in crossings.items()})

    def agg(rws, metric, k):
        v = np.array([st[k] for s, r, m, st in rows if r == rws and m == metric])
        return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f}±{v.std():.3f}"
    L = [f"# Crossing-α, corrected (true L31 output, lm_head bias, op={OP}, test n={len(H)})\n",
         "Grid as v3 (74 α values, step 0.005 above 0.8). restricted_n = 5 seeds; greedy = seed 42.\n",
         "| W rows | metric | baseline correct | unreachable | mean α× | median | P5 | P95 | flipped & stays correct | flips in α∈[0.95,1] | within-class SD (median) | acc α=1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rws in ("n", "sp"):
        for metric in ("restricted_n", "greedy"):
            L.append(f"| {'\"n\" (v1–v3)' if rws == 'n' else '\" n\"'} | {metric} | " +
                     " | ".join(agg(rws, metric, k) for k in ["baseline_correct", "unreachable", "mean", "median",
                                                              "p5", "p95", "flipped_stable", "flip_in_095_1",
                                                              "within_class_sd_median", "final_acc"]) + " |")
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/crossing_summary{SUFFIX}.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
