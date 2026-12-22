"""At which Phi-2 layer does the answer become decodable? (mid-layer bridge, step 1)

Logit lens lm_head(final_layernorm(h_L)) on the last position, h_L = OUTPUT of
model.model.layers[L] (forward hook, as in l31_patch.py -- not output_hidden_states[L]).

Prompt sets (N random prompts each; add/mult from the repo-wide 30% test split):
  plain       "# a + b =", a+b < 97: a task Phi-2 can do itself
  add, mult   "# (a op b) % 97 ="
Metrics:
  acc     full-vocab argmax is the correct answer (" n" or "n")
  agree   full-vocab argmax equals Phi-2's own final argmax
  num     full-vocab argmax is any of the 97 answer tokens
  rank    median rank of the correct " n" among the 97 " n" tokens (chance 48)
"known" rows: only prompts whose final greedy output is correct.

Usage: python src/pipeline/logit_lens.py [N=256]      (~2 min on 6 CPU cores)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
OUT_DIR = "artifacts/mid_layer"
SETS = ["plain", "add", "mult"]
BATCH = 64


def sample(name):
    """-> (prompts, labels)"""
    rng = np.random.RandomState(42)
    idx = np.arange(P * P); rng.shuffle(idx)
    idx = idx[int(len(idx) * .7):]              # same test split as ce_projection.py
    a, b = np.divmod(idx, P)
    if name == "plain":
        a, b = a[a + b < P][:N], b[a + b < P][:N]
        return [f"# {i} + {j} =" for i, j in zip(a, b)], a + b
    a, b = a[:N], b[:N]
    sym = {"add": "+", "mult": "*"}[name]
    return [f"# ({i} {sym} {j}) % 97 =" for i, j in zip(a, b)], (a + b if name == "add" else a * b) % P


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    tok.pad_token = tok.eos_token
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32).eval()
    layers, ln, head = phi2.model.layers, phi2.model.final_layernorm, phi2.lm_head
    ids_n = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    ids_sp = torch.tensor([tok.encode(" " + str(n))[0] for n in range(P)])
    is_num = torch.zeros(head.weight.shape[0], dtype=torch.bool)
    is_num[ids_n] = True; is_num[ids_sp] = True

    grabbed = {}
    def mk(i):
        def hook(m, inp, out):
            grabbed[i] = (out[0] if isinstance(out, tuple) else out)[:, -1, :].clone()
        return hook
    for i, l in enumerate(layers):
        l.register_forward_hook(mk(i))

    rows, t0 = [], time.time()
    for name in SETS:
        prompts, y = sample(name)
        y = torch.from_numpy(y).long()
        top, sp = [], []        # per batch: (32, B), (32, B, 97)
        for s in range(0, len(prompts), BATCH):
            enc = tok(prompts[s:s + BATCH], padding=True, return_tensors="pt")
            assert bool(enc.attention_mask.all()), "prompts must have equal length"
            out = phi2(**enc, use_cache=False, logits_to_keep=1).logits[:, -1]
            lo = [head(ln(grabbed[i])) for i in range(len(layers))]
            assert (lo[-1] - out).abs().max() < 1e-2, "lens at L31 must equal the model"
            top.append(torch.stack([l.argmax(1) for l in lo])); sp.append(torch.stack([l[:, ids_sp] for l in lo]))
        top, sp = torch.cat(top, 1), torch.cat(sp, 1)
        final = top[-1]
        right = (top == ids_sp[y]) | (top == ids_n[y])
        known = right[-1]
        rank = (sp > sp.gather(2, y[None, :, None].expand(len(layers), -1, 1))).sum(2).float()
        print(f"\n== {name}: n={len(y)}, Phi-2 greedy acc={known.float().mean():.3f} ({time.time() - t0:.0f}s)")
        for L in range(len(layers)):
            for subset, m in [("all", torch.ones_like(known)), ("known", known)]:
                if m.any():
                    rows.append((name, L, subset, int(m.sum()), right[L][m].float().mean().item(),
                                 (top[L] == final)[m].float().mean().item(),
                                 is_num[top[L]][m].float().mean().item(), rank[L][m].median().item()))
            if L >= 12:
                print(f"  L{L:2d} " + " | ".join(f"{r[2]}: acc={r[4]:.3f} agree={r[5]:.3f} num={r[6]:.2f} rank={r[7]:.0f}"
                                                 for r in rows if r[0] == name and r[1] == L), flush=True)

    with open(f"{OUT_DIR}/logit_lens.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "layer", "subset", "n", "acc", "agree_final", "is_number", "median_rank"])
        w.writerows(rows)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for x, name in zip(ax, SETS):
        for subset, k, lab in [("known", 4, "correct | Phi-2 correct"), ("all", 5, "agrees with final token"), ("all", 6, "is a number token")]:
            r = [q for q in rows if q[0] == name and q[2] == subset]
            x.plot([q[1] for q in r], [q[k] for q in r], marker=".", label=lab)
        x.set_title(name); x.set_xlabel("layer (output)"); x.grid(alpha=.3)
    ax[0].set_ylabel("fraction"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/logit_lens.png", dpi=130)


if __name__ == "__main__":
    main()
