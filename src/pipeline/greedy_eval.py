"""Core L31 results re-scored with the greedy (full-vocabulary) metric.

v1-v3 scored argmax over the 97 tokens tokenizer.encode(str(n)) ("n", no
space). The prompt ends with " =", and Phi-2 puts ~83-85% of its mass on
" n" and ~0.1% on "n", so that metric measures tokens the model never emits.

This script, entirely on the residual cache (cache_residuals.py):
  * trains every projection with the original recipe (CE through frozen
    final_layernorm + answer rows of lm_head, no bias) against either the
    "n" rows (v1-v3) or the " n" rows (TOKENS=sp);
  * builds the closed-form map W_closed = pinv(U_ans·diag(γ)·C)·W_U_slm·diag(γ_s)·C;
  * scores every variant over an α grid at its trained norm ("raw") and
    rescaled to mean ||h31|| ("scaled").

Variants:
  W_CE seeds 42-46     grokked SLM features f (128) -> 2560, 5000 epochs
  closed               closed form, no training
  onehot_linear        one-hot(a,b) 194 -> 128 -> 2560, 2000 epochs (Part A)
  onehot_mlp           194 -> 128 -> ReLU -> 2560, 2000 epochs (Part C)
  random_net r0-r4     untrained SmallTransformer(seed r) features -> 2560 (Part B)

Metrics (test split, n=2823):
  gen_acc   full-vocab argmax is the correct answer, as "n" or " n" (PRIMARY)
  acc_sp    argmax over the 97 " n" tokens
  acc_n     argmax over the 97 "n" tokens (v1-v3 metric)
  KL        KL(p_orig || p_patched) over the full vocabulary

Usage: python src/pipeline/greedy_eval.py [add|mult] [n|sp]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P
from model import SmallTransformer

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
TOKENS = sys.argv[2] if len(sys.argv) > 2 else "sp"
assert TOKENS in ("n", "sp")
SUFFIX = "" if OP == "add" else "_mult"
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
CACHE = f"{A}/residual_cache"
OUT_DIR = f"{A}/greedy_eval"
W_DIR = f"{OUT_DIR}/weights_{TOKENS}{SUFFIX}"
SEEDS = [42, 43, 44, 45, 46]
RAND_SEEDS = [0, 1, 2, 3, 4]
ALPHAS_RAW = [0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0]
ALPHAS_SCALED = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
CHUNK = 256


def get_split():   # identical to ce_projection.py / l31_patch.py
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


def random_net_features(seed):   # identical to random_baseline.cache_random_activations
    torch.manual_seed(seed)
    m = SmallTransformer().eval()
    a = torch.arange(P).repeat_interleave(P)
    b = torch.arange(P).repeat(P)
    x = torch.stack([a, b], dim=1)
    with torch.no_grad():
        _, acts = m(x, return_activations=True)
    return acts["blocks.1.hook_resid_post"][:, 1, :].float()


def train_ce(name, make, X, y_tr, U, ln, epochs, seed):
    """Original recipe: full batch, AdamW(lr=1e-3, wd=1e-2), CE(LN(net(X)) @ U^T)."""
    path = f"{W_DIR}/{name}.pt"
    torch.manual_seed(seed)
    net = make()
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, weights_only=True))
        return net.eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    t0 = time.time()
    with torch.enable_grad():
        for ep in range(1, epochs + 1):
            loss = Fn.cross_entropy(ln(net(X)) @ U.T, y_tr)
            opt.zero_grad(); loss.backward(); opt.step()
    print(f"  trained {name}: loss={loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save(net.state_dict(), path)
    return net.eval().requires_grad_(False)


def main():
    os.makedirs(W_DIR, exist_ok=True)
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32)
    ln = phi2.model.final_layernorm.requires_grad_(False)
    Wfull = phi2.lm_head.weight.detach().clone()
    bfull = phi2.lm_head.bias.detach().clone()
    del phi2

    ids_n = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    sp = [tok.encode(" " + str(n)) for n in range(P)]
    assert all(len(t) == 1 for t in sp)
    ids_sp = torch.tensor([t[0] for t in sp])
    ids_ans = ids_sp if TOKENS == "sp" else ids_n
    U = Wfull[ids_ans]

    train_idx, test_idx = map(torch.from_numpy, get_split())
    y = torch.from_numpy(np.load(f"{A}/mod_arithmetic_labels{SUFFIX}.npy")).long()
    Hte = torch.from_numpy(np.load(f"{CACHE}/phi2_L31_last{SUFFIX}.npy"))[test_idx]
    yte = y[test_idx]
    F_slm = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).float()
    a = torch.arange(P).repeat_interleave(P); b = torch.arange(P).repeat(P)
    F_oh = torch.cat([Fn.one_hot(a, P), Fn.one_hot(b, P)], 1).float()
    h_norm = Hte.norm(dim=1).mean().item()

    # --- build variants: name -> (callable features->2560, input features) ---
    variants = {}
    lin = lambda d: (lambda: nn.Linear(d, 2560, bias=False))
    for s in SEEDS:
        if TOKENS == "n":   # v1-v3 weights, as published
            W = nn.Linear(128, 2560, bias=False)
            W.load_state_dict(torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed{s}.pth", weights_only=True))
            W.requires_grad_(False)
        else:
            W = train_ce(f"W_ce_seed{s}", lin(128), F_slm[train_idx], y[train_idx], U, ln, 5000, s)
        variants[f"W_ce_seed{s}"] = (W, F_slm)

    slm = torch.load(f"{A}/small{SUFFIX}/best_model.pth", map_location="cpu", weights_only=True)
    WU, gs = slm["unembed.weight"].double(), slm["ln_final.weight"].double()
    Aphi = U.double() * ln.weight.double() @ centering(2560).double()
    Wc = (torch.linalg.pinv(Aphi) @ (WU * gs) @ centering(128).double()).float()
    Wc = Wc * (0.3 / (F_slm[test_idx] @ Wc.T).norm(dim=1).mean().item())   # W_CE-like norm
    variants["closed"] = (lambda x, Wc=Wc: x @ Wc.T, F_slm)

    variants["onehot_linear"] = (train_ce(
        "onehot_linear", lambda: nn.Sequential(nn.Linear(194, 128, bias=False), nn.Linear(128, 2560, bias=False)),
        F_oh[train_idx], y[train_idx], U, ln, 2000, 42), F_oh)
    variants["onehot_mlp"] = (train_ce(
        "onehot_mlp", lambda: nn.Sequential(nn.Linear(194, 128), nn.ReLU(), nn.Linear(128, 2560, bias=False)),
        F_oh[train_idx], y[train_idx], U, ln, 2000, 42), F_oh)
    for r in RAND_SEEDS:
        Fr = random_net_features(r)
        variants[f"random_net_r{r}"] = (train_ce(
            f"random_net_r{r}", lin(128), Fr[train_idx], y[train_idx], U, ln, 2000, r), Fr)

    # --- scoring ---
    def logp(h):
        return torch.log_softmax(ln(h) @ Wfull.T + bfull, dim=-1)
    lp0 = torch.cat([logp(Hte[s:s + CHUNK]) for s in range(0, len(Hte), CHUNK)])
    tgt_n, tgt_sp = ids_n[yte], ids_sp[yte]

    def score(patch, alpha):
        g = an = asp = kl = 0.0
        for s in range(0, len(Hte), CHUNK):
            sl = slice(s, s + CHUNK)
            lp = logp((1 - alpha) * Hte[sl] + alpha * patch[sl]) if alpha > 0 else lp0[sl]
            top = lp.argmax(1)
            g += ((top == tgt_n[sl]) | (top == tgt_sp[sl])).sum().item()
            an += (lp[:, ids_n].argmax(1) == yte[sl]).sum().item()
            asp += (lp[:, ids_sp].argmax(1) == yte[sl]).sum().item()
            l0 = lp0[sl].double(); kl += (l0.exp() * (l0 - lp.double())).sum().item()
        n = len(Hte)
        return g / n, asp / n, an / n, kl / n

    rows = []
    for name, (fn, X) in variants.items():
        patch = fn(X[test_idx]).float()
        pn = patch.norm(dim=1).mean().item()
        for regime, alphas, k in [("raw", ALPHAS_RAW, 1.0), ("scaled", ALPHAS_SCALED, h_norm / pn)]:
            for al in alphas:
                m = score(patch * k, al)
                rows.append((name, regime, al, pn, *m))
        r = [x for x in rows if x[0] == name]
        pick = lambda reg, al: next(x for x in r if x[1] == reg and x[2] == al)
        print(f"{name:16s} ||patch||={pn:7.3f}  raw α=.995 gen={pick('raw', .995)[4]:.3f} "
              f"α=1 gen={pick('raw', 1.0)[4]:.3f} | scaled α=.3 gen={pick('scaled', .3)[4]:.3f} "
              f"KL={pick('scaled', .3)[7]:.2f}", flush=True)

    tag = f"{TOKENS}{SUFFIX}"
    with open(f"{OUT_DIR}/greedy_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "regime", "alpha", "patch_norm", "gen_acc", "acc_sp", "acc_n", "KL"])
        for x in rows:
            w.writerow([x[0], x[1], x[2], f"{x[3]:.4f}", *[f"{v:.4f}" for v in x[4:]]])

    # summary: gen_acc tables (raw and scaled), mean±sd over W_CE seeds and random nets
    def agg(prefix, reg, al, col):
        v = np.array([x[col] for x in rows if x[0].startswith(prefix) and x[1] == reg and x[2] == al])
        return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f}±{v.std():.3f}"
    groups = [("W_CE (5 seeds)", "W_ce_seed"), ("closed form", "closed"), ("one-hot linear", "onehot_linear"),
              ("one-hot MLP", "onehot_mlp"), ("random net (5)", "random_net")]
    rows_name = '" n"' if TOKENS == "sp" else '"n"'
    L = [f"# Greedy-metric re-evaluation (op={OP}, W trained on {rows_name} rows, test n={len(Hte)})\n",
         f"Unpatched: gen_acc={score(Hte, 0)[0]:.3f}, acc_sp={score(Hte, 0)[1]:.3f}, acc_n={score(Hte, 0)[2]:.3f}. "
         f"mean ||h31||={h_norm:.1f}.\n"]
    for reg, alphas in [("raw", ALPHAS_RAW), ("scaled", ALPHAS_SCALED)]:
        for col, cname in [(4, "gen_acc (primary)"), (5, "acc_sp"), (6, "acc_n (v1–v3 metric)"), (7, "KL")]:
            L += [f"\n## {cname}, {reg} norm\n", "| W | " + " | ".join(f"{x:g}" for x in alphas) + " |",
                  "|---|" + "---|" * len(alphas)]
            L += [f"| {g} | " + " | ".join(agg(p, reg, al, col) for al in alphas) + " |" for g, p in groups]
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/summary_{tag}.md", "w") as fh:
        fh.write(text)
    print(f"-> {OUT_DIR}/summary_{tag}.md")


if __name__ == "__main__":
    main()
