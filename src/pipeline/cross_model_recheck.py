"""Re-check of the cross-model probe claim ("W_CE resonance is model-independent").

cross_model_probe.py read the hidden state right after the last-layer patch,
so the probe sees X = (1-α)·h_last + α·W·f with no further model computation.
Whether the probe recovers the answer therefore depends on how W's directions
sit relative to the variance of h_last (StandardScaler), not on the model
"processing" the injected state. This script separates the candidates:

  trained        W_CE as used in v1-v3 (Phi-2: ce_projection/W_ce.pth;
                 Qwen: cross_model/W_ce_qwen2_math_1.5b.pth)
  trained_vis    its projection on the row space of U·diag(γ) (answer rows of
                 the model's own lm_head, as seen after the final norm)
  trained_null   the remainder
  closed         pinv(U·diag(γ)·C)·W_U_slm·diag(γ_s)·C   (no training)
  random         Gaussian W
  random_vis     Gaussian W projected on the same row space
All W are rescaled to the trained W's mean ||W f||, so α means the same thing.

Metrics on X (test split of the probe's own 70/30 split, as in v1-v3):
  probe        StandardScaler + LogisticRegression (identical to v1-v3)
  first_tok    greedy: argmax over the FULL vocab of lm_head(norm(X)) equals
               the first token of the answer (" n" for Phi-2; for Qwen, whose
               tokenizer splits numbers into digits, the first digit token --
               a last-layer patch can only ever set the first generated token)
Plus the unpatched models' top-1 token types, to check prompt mode.

Uses cached clean activations from cross_model_probe.py (addition, "+" prompts).
Usage: python src/pipeline/cross_model_recheck.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
from collections import Counter
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P

A = "artifacts"
OUT_DIR = f"{A}/cross_model"
ALPHAS = [0.0, 0.1, 0.5, 1.0]
MODELS = [
    ("Phi-2", "microsoft/phi-2", "810d367871c1d460086d9f82db8696f2e0a0fcd0",
     f"{OUT_DIR}/microsoft_phi_2_L31_acts.npy", f"{A}/ce_projection/W_ce.pth", " "),
    ("Qwen2-Math-1.5B", "Qwen/Qwen2-Math-1.5B", None,
     f"{OUT_DIR}/qwen_qwen2_math_1.5b_L27_acts.npy", f"{OUT_DIR}/W_ce_qwen2_math_1.5b.pth", ""),
]


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


def probe(X, y):   # identical to cross_model_probe.train_probe
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    s = StandardScaler().fit(Xtr)
    p = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0, random_state=42)
    p.fit(s.transform(Xtr), ytr)
    return p.score(s.transform(Xte), yte)


def main():
    torch.set_grad_enabled(False)
    F = torch.from_numpy(np.load(f"{A}/small_model_activations.npy")).float()
    y = np.load(f"{A}/mod_arithmetic_labels.npy")
    slm = torch.load(f"{A}/small/best_model.pth", map_location="cpu", weights_only=True)
    WU, gs = slm["unembed.weight"].double(), slm["ln_final.weight"].double()
    _, te_idx = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42)

    rows, notes = [], []
    for name, hf, rev, act_path, w_path, prefix in MODELS:
        kw = {"revision": rev} if rev else {}
        tok = AutoTokenizer.from_pretrained(hf, **kw)
        m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, **kw).eval()
        norm = m.model.final_layernorm if hasattr(m.model, "final_layernorm") else m.model.norm
        Wfull = m.lm_head.weight.detach().clone()
        bfull = m.lm_head.bias.detach().clone() if m.lm_head.bias is not None else torch.zeros(Wfull.shape[0])
        del m
        H = torch.from_numpy(np.load(act_path)).float()
        d = H.shape[1]

        toks = [tok.encode(prefix + str(n), add_special_tokens=False) for n in range(P)]
        first = torch.tensor([t[0] for t in toks])
        n_multi = sum(len(t) > 1 for t in toks)
        U = torch.stack([Wfull[t].mean(0) for t in toks])        # mean-pool, as cross_model_probe.py
        g = norm.weight.detach().double()
        Aphi = U.double() * g @ centering(d).double()
        Q, _ = torch.linalg.qr(Aphi.T)
        Prow = Q @ Q.T

        Wt = torch.load(w_path, weights_only=True)["weight"].double()
        gen = torch.Generator().manual_seed(0)
        Wr = torch.randn(d, 128, generator=gen, dtype=torch.float64)
        Ws = {
            "trained": Wt, "trained_vis": Prow @ Wt, "trained_null": Wt - Prow @ Wt,
            "closed": torch.linalg.pinv(Aphi) @ (WU * gs) @ centering(128).double(),
            "random": Wr, "random_vis": Prow @ Wr,
        }
        ref = (F.double() @ Wt.T).norm(dim=1).mean().item()
        Ws = {k: (W * (ref / (F.double() @ W.T).norm(dim=1).mean().item())).float() for k, W in Ws.items()}

        def first_tok_acc(X):
            Xt = X[te_idx]
            pred = torch.cat([(norm(Xt[s:s + 512]) @ Wfull.T + bfull).argmax(1) for s in range(0, len(Xt), 512)])
            return (pred == first[y[te_idx]]).float().mean().item(), pred

        acc0, pred0 = first_tok_acc(H)
        top = Counter(tok.decode([int(t)]) for t in pred0.tolist()).most_common(6)
        notes.append(f"**{name}** (last layer, d={d}): {n_multi}/97 answers multi-token with prefix '{prefix}'; "
                     f"rank of answer rows {torch.linalg.matrix_rank(Aphi).item()}; "
                     f"||h||={H.norm(dim=1).mean():.1f}, ||W_CE f||={ref:.3f}. "
                     f"Unpatched top-1 tokens: {', '.join(f'{t!r}×{c}' for t, c in top)}; "
                     f"first-token acc {acc0:.3f}.")
        print(notes[-1], flush=True)

        for wname, W in Ws.items():
            patch = F @ W.T
            for a in ALPHAS:
                if a == 0 and wname != "trained":
                    continue
                X = H if a == 0 else (1 - a) * H + a * patch
                pr = probe(X.numpy(), y)
                ft, _ = first_tok_acc(X)
                rows.append((name, wname if a else "(unpatched)", a, pr, ft))
                print(f"  {name:16s} {wname:13s} α={a:<4g} probe={pr:.4f} first_tok={ft:.4f}", flush=True)

    with open(f"{OUT_DIR}/recheck.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "W", "alpha", "probe", "first_tok"])
        for r in rows:
            w.writerow([*r[:3], f"{r[3]:.4f}", f"{r[4]:.4f}"])
    L = ["# Cross-model probe re-check (addition, \"+\" prompts, last layer, probe test n=2823)\n",
         *[f"- {n}" for n in notes], "",
         "All W rescaled to the trained W_CE's mean ||W f||. probe = v1–v3 probe (StandardScaler + "
         "LogisticRegression on X). first_tok = full-vocab greedy first token is the answer's first token.\n",
         "| model | W | α | probe | first_tok |", "|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]:g} | {r[3]:.3f} | {r[4]:.3f} |" for r in rows]
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/recheck_summary.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
