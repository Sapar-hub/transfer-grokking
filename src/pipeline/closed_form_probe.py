"""Closed-form control for W_CE: is the trained projection just
"SLM unembed -> inverse Phi-2 unembed"?

No training. Builds W_closed (2560x128) algebraically and compares it with the
trained W_CE seeds on the L31 patch, using the residual cache from
cache_residuals.py (L31 = last layer, so patch -> final_layernorm -> lm_head is
pure algebra):

    logits = U · LN((1-α)·h31 + α·W·f) + b      U = lm_head rows of answers 0..96

Variants (all applied to f = SLM block-1 resid_post, the same input W_CE sees):
  pinv      W = pinv(U) · W_U_slm                        (naive formula)
  transpose W = U^T · W_U_slm
  ln_aware  W = pinv(U·diag(γ_phi)·C) · W_U_slm·diag(γ_slm)·C
            (C = mean-centering; folds both LayerNorms' linear parts)
Each closed-form W is rescaled by one scalar so that mean ||W f|| equals that of
W_CE (otherwise α means different things for different W).

Also decomposes W_CE into the part visible to the head at α=1
(row space of U·diag(γ)·C) and the invisible remainder (null space), and
evaluates each part alone.

Usage: python src/pipeline/closed_form_probe.py [add|mult]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import numpy as np
import torch

from utils import P

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
SEEDS = [42, 43, 44, 45, 46]
ALPHAS = [0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]

A = "artifacts"
CACHE = f"{A}/residual_cache"
OUT_DIR = f"{A}/closed_form"


def get_split():   # identical to ce_projection.py / l31_patch.py
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_grad_enabled(False)

    head = torch.load(f"{CACHE}/phi2_head.pt", weights_only=True)
    U, ub = head["lm_head_w"].double(), head["lm_head_b"].double()
    g, beta, eps = head["ln_w"].double(), head["ln_b"].double(), head["ln_eps"]
    H = torch.from_numpy(np.load(f"{CACHE}/phi2_L31_last{SUFFIX}.npy")).double()
    F = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).double()
    y = torch.from_numpy(np.load(f"{A}/mod_arithmetic_labels{SUFFIX}.npy")).long()

    slm = torch.load(f"{A}/small{SUFFIX}/best_model.pth", map_location="cpu", weights_only=True)
    WU = slm["unembed.weight"].double()            # 97 x 128
    gs, bs = slm["ln_final.weight"].double(), slm["ln_final.bias"].double()

    _, test_idx = get_split()
    eval200 = np.random.RandomState(42).choice(test_idx, size=200, replace=False)
    test_idx = torch.from_numpy(test_idx)
    eval200 = torch.from_numpy(eval200)

    def acc(W, alpha, idx):
        h = H[idx]
        if alpha > 0:
            h = (1 - alpha) * h + alpha * (F[idx] @ W.T)
        logits = layernorm(h, g, beta, eps) @ U.T + ub
        return (logits.argmax(1) == y[idx]).double().mean().item()

    # sanity: SLM itself
    slm_acc = ((layernorm(F, gs, bs, 1e-5) @ WU.T).argmax(1) == y).double().mean().item()
    slm_lin_acc = ((F @ centering(128).double() @ (WU * gs).T).argmax(1) == y).double().mean().item()
    print(f"SLM own accuracy: {slm_acc:.4f}   linear part only (no σ, no β): {slm_lin_acc:.4f}")

    # --- trained W_CE ---
    W_ce = {s: torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed{s}.pth",
                          weights_only=True)["weight"].double() for s in SEEDS}
    ce_norm = np.mean([(F[test_idx] @ W.T).norm(dim=1).mean().item() for W in W_ce.values()])
    h31_norm = H[test_idx].norm(dim=1).mean().item()

    # --- closed forms ---
    C128, C2560 = centering(128).double(), centering(2560).double()
    Aphi = U * g @ C2560                              # 97 x 2560: what the head sees, linearly
    raw = {
        "closed_pinv": torch.linalg.pinv(U) @ WU,
        "closed_transpose": U.T @ WU,
        "closed_ln_aware": torch.linalg.pinv(Aphi) @ (WU * gs) @ C128,
    }

    def rescale(W):
        return W * (ce_norm / (F[test_idx] @ W.T).norm(dim=1).mean().item())
    closed = {k: rescale(W) for k, W in raw.items()}

    # --- decomposition of W_CE into head-visible / head-invisible parts ---
    Q, _ = torch.linalg.qr(Aphi.T)                    # 2560 x 97 basis of row space
    Prow = Q @ Q.T
    decomp_rows, parts = [], {}
    for s, W in W_ce.items():
        Wr = Prow @ W
        frac = (Wr.norm() ** 2 / W.norm() ** 2).item()
        decomp_rows.append((s, frac))
        if s == 42:
            parts["W_ce42_visible_part"] = Wr
            parts["W_ce42_invisible_part"] = W - Wr

    # --- α sweep ---
    variants = {f"W_ce_seed{s}": W for s, W in W_ce.items()}
    variants.update(closed)
    variants.update(parts)
    variants["closed_ln_aware_x_h31norm"] = raw["closed_ln_aware"] * (
        h31_norm / (F[test_idx] @ raw["closed_ln_aware"].T).norm(dim=1).mean().item())
    variants["W_ce_seed42_x_h31norm"] = W_ce[42] * (h31_norm / ce_norm)

    sweep = {}
    for name, W in variants.items():
        sweep[name] = {"test": [acc(W, a, test_idx) for a in ALPHAS],
                       "eval200": [acc(W, a, eval200) for a in ALPHAS]}
        print(f"{name:28s} " + " ".join(f"{v:.3f}" for v in sweep[name]["test"]))

    with open(f"{OUT_DIR}/alpha_sweep{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "subset", *ALPHAS])
        for name, r in sweep.items():
            for sub in ("test", "eval200"):
                w.writerow([name, sub, *[f"{v:.4f}" for v in r[sub]]])

    # --- similarity ---
    def cos(a, b):
        return (a.flatten() @ b.flatten() / (a.norm() * b.norm())).item()

    def cka(X, Y):   # linear CKA across samples
        X = X - X.mean(0); Y = Y - Y.mean(0)
        return ((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()

    def subspace(a, b):   # mean cos^2 of principal angles between column spaces
        qa, _ = torch.linalg.qr(a); qb, _ = torch.linalg.qr(b)
        return (torch.linalg.svdvals(qa.T @ qb) ** 2).mean().item()

    Ft = F[test_idx]
    def logit_map(W):   # head-visible linear logits (97-dim) per sample
        return Ft @ (Aphi @ W).T

    sim_rows = []
    refs = {"W_ce_seed43": W_ce[43], **closed}
    for s in SEEDS:
        for rname, R in refs.items():
            if rname == f"W_ce_seed{s}":
                continue
            sim_rows.append((f"W_ce_seed{s}", rname, cos(W_ce[s], R), cos(Aphi @ W_ce[s], Aphi @ R),
                             cka(logit_map(W_ce[s]), logit_map(R)), cka(Ft @ W_ce[s].T, Ft @ R.T),
                             subspace(W_ce[s], R)))
    with open(f"{OUT_DIR}/similarity{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W_a", "W_b", "cos_W", "cos_visible_map", "cka_logits", "cka_2560", "subspace_cos2"])
        for r in sim_rows:
            w.writerow([r[0], r[1], *[f"{v:.4f}" for v in r[2:]]])

    # --- summary ---
    L = [f"# Closed-form control for W_CE (op={OP})\n",
         f"SLM own accuracy {slm_acc:.4f}; SLM linear part only {slm_lin_acc:.4f}.  ",
         f"mean ||W_CE f|| = {ce_norm:.1f}, mean ||h31|| = {h31_norm:.1f}. "
         f"Closed-form W rescaled to ||W_CE f|| unless noted.\n",
         "## Accuracy vs α (test set, n=2823)\n",
         "| W | " + " | ".join(f"{a:g}" for a in ALPHAS) + " |",
         "|---|" + "---|" * len(ALPHAS)]
    for name, r in sweep.items():
        L.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in r["test"]) + " |")
    L += ["\n## W_CE energy in head-visible subspace (row space of U·diag(γ)·C, 97 of 2560 dims)\n",
          "| seed | visible fraction of ||W||² |", "|---|---|"]
    L += [f"| {s} | {f:.4f} |" for s, f in decomp_rows]
    L += ["\n## Similarity (seed 42 rows; all seeds in similarity CSV)\n",
          "| W_a | W_b | cos(W) | cos(visible map) | CKA logits | CKA 2560 | subspace cos² |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | " + " | ".join(f"{v:.3f}" for v in r[2:]) + " |"
          for r in sim_rows if r[0] == "W_ce_seed42"]
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/summary{SUFFIX}.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
