"""Accuracy-vs-KL Pareto curves for L31 injection, on the residual cache.

final_layernorm is scale-invariant (up to eps), so (1-α)·h + α·k·W·f gives the
same output as h + t·W·f with t = α·k/(1-α). Each W therefore traces a single
curve, parametrised by the injection ratio r = t·mean||W f|| / mean||h31||;
its norm and α are not separate parameters. This script sweeps r densely
(plus r=∞, i.e. α=1) and asks whether trained W_CE lies above the closed-form
curve (CE adds something) or on it (CE only moves the operating point).

Weights: W_CE / one-hot MLP from greedy_eval.py (weights_{sp,n}{_mult}/),
closed form rebuilt here.  Metric: greedy accuracy (full-vocab argmax is the
answer as "n" or " n"), KL(p_orig || p_patched) over the full vocabulary.

Usage: python src/pipeline/pareto_eval.py [add|mult]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
OUT_DIR = f"{A}/greedy_eval"
RATIOS = list(np.logspace(-2, 1, 31)) + [float("inf")]
KL_LEVELS = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
CHUNK = 256


def get_split():
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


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
    F_slm = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).float()[test_idx]
    a = torch.arange(P).repeat_interleave(P)[test_idx]; b = torch.arange(P).repeat(P)[test_idx]
    F_oh = torch.cat([Fn.one_hot(a, P), Fn.one_hot(b, P)], 1).float()
    slm = torch.load(f"{A}/small{SUFFIX}/best_model.pth", map_location="cpu", weights_only=True)
    WU, gs = slm["unembed.weight"].double(), slm["ln_final.weight"].double()
    h_norm = H.norm(dim=1).mean().item()

    patches = {}
    for rows, ids in [("sp", ids_sp), ("n", ids_n)]:
        wdir = f"{OUT_DIR}/weights_{rows}{SUFFIX}"
        for s in (42, 43):
            if rows == "n":
                sd = torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed{s}.pth", weights_only=True)
            else:
                sd = torch.load(f"{wdir}/W_ce_seed{s}.pt", weights_only=True)
            patches[f"W_CE s{s} [{rows}]"] = F_slm @ sd["weight"].T
        Aphi = Wfull[ids].double() * ln.weight.double() @ centering(2560).double()
        Wc = (torch.linalg.pinv(Aphi) @ (WU * gs) @ centering(128).double()).float()
        patches[f"closed [{rows}]"] = F_slm @ Wc.T
        mlp = nn.Sequential(nn.Linear(194, 128), nn.ReLU(), nn.Linear(128, 2560, bias=False))
        mlp.load_state_dict(torch.load(f"{wdir}/onehot_mlp.pt", weights_only=True))
        patches[f"one-hot MLP [{rows}]"] = mlp(F_oh)

    def logp(h):
        return torch.log_softmax(ln(h) @ Wfull.T + bfull, dim=-1)
    lp0 = torch.cat([logp(H[s:s + CHUNK]) for s in range(0, len(H), CHUNK)])
    tn, ts = ids_n[y], ids_sp[y]

    def score(Pt, r):
        g = kl = 0.0
        t = r * h_norm / Pt.norm(dim=1).mean().item()
        for s in range(0, len(H), CHUNK):
            sl = slice(s, s + CHUNK)
            h = Pt[sl] if np.isinf(r) else H[sl] + t * Pt[sl]
            lp = logp(h)
            top = lp.argmax(1)
            g += ((top == tn[sl]) | (top == ts[sl])).sum().item()
            l0 = lp0[sl].double(); kl += (l0.exp() * (l0 - lp.double())).sum().item()
        return g / len(H), kl / len(H)

    curves = {}
    for name, Pt in patches.items():
        curves[name] = [(r, *score(Pt, r)) for r in RATIOS]
        print(f"{name:22s} done", flush=True)

    with open(f"{OUT_DIR}/pareto{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "ratio", "gen_acc", "KL"])
        for name, c in curves.items():
            for r, g, k in c:
                w.writerow([name, r, f"{g:.4f}", f"{k:.4f}"])

    def acc_at_kl(c, level):
        """Best accuracy achievable with KL <= level (upper envelope, linear interp)."""
        pts = sorted((k, g) for _, g, k in c)
        best = 0.0
        for (k0, g0), (k1, g1) in zip(pts, pts[1:]):
            if k0 <= level:
                best = max(best, g0)
                if k1 > level and k1 > k0:
                    best = max(best, g0 + (g1 - g0) * (level - k0) / (k1 - k0))
        if pts[-1][0] <= level:
            best = max(best, pts[-1][1])
        return best

    base = curves[next(iter(curves))][0]
    L = [f"# Accuracy-vs-KL Pareto (op={OP}, test n={len(H)}, greedy metric)\n",
         f"Unpatched greedy acc ≈ {score(patches[next(iter(patches))], 0.0)[0]:.3f}. "
         "Entry = best greedy accuracy reachable with KL ≤ level (any injection strength). "
         "Last column: accuracy at α=1 (full replacement).\n",
         "| W | " + " | ".join(f"KL≤{l:g}" for l in KL_LEVELS) + " | α=1 (KL) |",
         "|---|" + "---|" * (len(KL_LEVELS) + 1)]
    for name, c in curves.items():
        L.append(f"| {name} | " + " | ".join(f"{acc_at_kl(c, l):.3f}" for l in KL_LEVELS)
                 + f" | {c[-1][1]:.3f} ({c[-1][2]:.1f}) |")
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/pareto_summary{SUFFIX}.md", "w") as fh:
        fh.write(text)
    print(text)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for rows, axi in [("sp", ax[0]), ("n", ax[1])]:
        for name, c in curves.items():
            if not name.endswith(f"[{rows}]"):
                continue
            ks = [k for _, _, k in c[:-1]]; gs_ = [g for _, g, _ in c[:-1]]
            axi.plot(ks, gs_, marker=".", label=name.replace(f" [{rows}]", ""))
        axi.set_xscale("log"); axi.set_xlabel("KL(p_orig ‖ p_patched), nats"); axi.set_ylabel("greedy accuracy")
        axi.set_title(f'{OP}: W trained on {"\" n\"" if rows == "sp" else "\"n\""} rows'); axi.legend(); axi.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/pareto{SUFFIX}.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
