"""MSE- vs CE-trained bridge at full replacement (v4 source for the MSE/CE comparison).

Replaces the v1-v3 figure_b, whose numbers were hardcoded in
figures/generate_paper_figures.py. For each seed's W_MSE and W_CE
(artifacts/ce_projection/seeds{_mult}/, as published) and the v4 W_CE trained on
" n" rows (greedy_eval.py sp), on the 2823 held-out pairs:
  probe       utils.train_probe on W f (v1-v3 probe)
  restricted  argmax over the 97 "n" rows of lm_head(LN(W f)) (v1-v3 logit lens)
  greedy      full-vocab argmax of lm_head(LN(W f)) (+bias) is "n" or " n"  (= α=1)
Output: artifacts/closed_form/mse_vs_ce{_mult}.md
Usage:  python src/pipeline/mse_vs_ce_check.py [add|mult]
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from utils import P, train_probe  # noqa: E402

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
SEEDS = range(42, 47)


def get_split():   # identical to ce_projection.py / greedy_eval.py
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def main():
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32)
    ln, head = phi2.model.final_layernorm, phi2.lm_head
    ids_n = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    ids_sp = torch.tensor([tok.encode(" " + str(n))[0] for n in range(P)])

    _, test = get_split()
    y = torch.from_numpy(np.load(f"{A}/mod_arithmetic_labels{SUFFIX}.npy")).long()[test]
    F = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).float()[test]

    def load(path):
        W = nn.Linear(128, 2560, bias=False)
        W.load_state_dict(torch.load(path, weights_only=True))
        return W.requires_grad_(False)

    def metrics(W):
        X = W(F)
        logits = head(ln(X))
        restricted = (logits[:, ids_n].argmax(1) == y).float().mean().item()
        top = logits.argmax(1)
        greedy = ((top == ids_n[y]) | (top == ids_sp[y])).float().mean().item()
        probe = train_probe(X.numpy(), y.numpy())[0]
        return probe, restricted, greedy

    rows = {}
    for name, pat in (("W_MSE (v1–v3)", f"{A}/ce_projection/seeds{SUFFIX}/W_mse_seed{{s}}.pth"),
                      ("W_CE, \"n\" rows (v1–v3)", f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed{{s}}.pth"),
                      ("W_CE, \" n\" rows (v4)", f"{A}/greedy_eval/weights_sp{SUFFIX}/W_ce_seed{{s}}.pt")):
        rows[name] = np.array([metrics(load(pat.format(s=s))) for s in SEEDS])
        print(name, rows[name].mean(0).round(4), flush=True)

    L = [f"# MSE vs CE bridge at full replacement (op={OP}, test n={len(y)}, 5 seeds)", "",
         "| W | probe on W f | restricted (\"n\" rows) | greedy (α=1) |", "|---|---|---|---|"]
    for name, v in rows.items():
        m, s = v.mean(0), v.std(0)
        L.append(f"| {name} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(m, s)) + " |")
    with open(f"{A}/closed_form/mse_vs_ce{SUFFIX}.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
