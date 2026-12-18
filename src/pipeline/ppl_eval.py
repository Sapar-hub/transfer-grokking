"""Last-token WikiText-2 perplexity under L31 injection, on a residual cache.

Same protocol as margin_analysis.py (300 validation sequences, max 64 tokens,
predict the last token, inject W·h_A with h_A drawn from the grokked
activation pool by RandomState(42)), with two corrections:

  * the residual is the OUTPUT of layers[31] (forward hook). margin_analysis.py
    used output_hidden_states[31], which is the output of layer 30 (index 0 is
    the embeddings), so it scored a Phi-2 with layer 31 skipped;
  * the lm_head bias is included.

The old protocol is reproduced as row "legacy (hs[31], no bias)" so the v3
numbers can be matched.

Usage: python src/pipeline/ppl_eval.py [add|mult]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from utils import P

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
CACHE = f"{A}/residual_cache"
OUT_DIR = f"{A}/greedy_eval"
ALPHAS = [0.0, 0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
ALPHAS_SCALED = [0.05, 0.1, 0.2, 0.3]


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


def main():
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32).eval()
    ln = phi2.model.final_layernorm
    Wfull, bfull = phi2.lm_head.weight.detach(), phi2.lm_head.bias.detach()

    path = f"{CACHE}/wikitext_L31_last.pt"   # op-independent
    if os.path.exists(path):
        c = torch.load(path, weights_only=True)
    else:
        wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        seqs = []
        for it in wiki:
            if len(seqs) >= 300:
                break
            t = it["text"].strip()
            if not t:
                continue
            ids = tok.encode(t, truncation=True, max_length=64)
            if len(ids) >= 3:
                seqs.append(ids)
        cap = {}
        hk = phi2.model.layers[31].register_forward_hook(
            lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].clone()))
        h31, h30, tg, ref = [], [], [], []
        for ids in seqs:
            o = phi2(torch.tensor([ids[:-1]]), output_hidden_states=True)
            h31.append(cap["h"]); h30.append(o.hidden_states[31][0, -1].clone()); tg.append(ids[-1])
            ref.append(Fn.cross_entropy(o.logits[0, -1:], torch.tensor([ids[-1]])).item())
        hk.remove()
        c = {"h31": torch.stack(h31), "h30": torch.stack(h30), "targets": torch.tensor(tg),
             "model_ppl": float(np.exp(np.mean(ref)))}
        torch.save(c, path)
    H, H30, T = c["h31"], c["h30"], c["targets"]
    del phi2

    pool = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy")).float()
    rng = np.random.RandomState(42)
    fidx = torch.from_numpy(np.concatenate(
        [rng.randint(0, len(pool), size=min(32, len(H) - s)) for s in range(0, len(H), 32)]))
    Fb = pool[fidx]   # same draws as margin_analysis (batch_size 32, rng re-seeded per α)

    ids_n = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    ids_sp = torch.tensor([tok.encode(" " + str(n))[0] for n in range(P)])
    slm = torch.load(f"{A}/small{SUFFIX}/best_model.pth", map_location="cpu", weights_only=True)
    WU, gs = slm["unembed.weight"].double(), slm["ln_final.weight"].double()

    def closed(ids):
        Aphi = Wfull[ids].double() * ln.weight.double() @ centering(2560).double()
        W = (torch.linalg.pinv(Aphi) @ (WU * gs) @ centering(128).double()).float()
        return W * (0.3 / (pool @ W.T).norm(dim=1).mean().item())

    Ws = {
        'W_CE s42 ["n", v1–v3]': torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed42.pth", weights_only=True)["weight"],
        'W_CE s42 [" n"]': torch.load(f"{OUT_DIR}/weights_sp{SUFFIX}/W_ce_seed42.pt", weights_only=True)["weight"],
        'closed [" n"]': closed(ids_sp),
    }
    h_norm = H.norm(dim=1).mean().item()

    def ppl(Hb, patch, alpha, bias=True):
        h = Hb if alpha == 0 else (1 - alpha) * Hb + alpha * patch
        logits = ln(h) @ Wfull.T + (bfull if bias else 0)
        return float(np.exp(Fn.cross_entropy(logits, T).item()))

    rows = []
    legacy = Ws['W_CE s42 ["n", v1–v3]']
    for a in ALPHAS:
        rows.append(("legacy (hs[31], no bias)", 'W_CE s42 ["n", v1–v3]', "raw", a, ppl(H30, Fb @ legacy.T, a, bias=False)))
    for name, W in Ws.items():
        patch = Fb @ W.T
        for a in ALPHAS:
            rows.append(("corrected (L31 out, bias)", name, "raw", a, ppl(H, patch, a)))
        k = h_norm / patch.norm(dim=1).mean().item()
        for a in ALPHAS_SCALED:
            rows.append(("corrected (L31 out, bias)", name, "scaled", a, ppl(H, patch * k, a)))

    with open(f"{OUT_DIR}/ppl{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protocol", "W", "regime", "alpha", "ppl"])
        for r in rows:
            w.writerow([*r[:4], f"{r[4]:.2f}"])

    L = [f"# Last-token WikiText-2 PPL under L31 injection (op={OP}, n={len(H)})\n",
         f"Unpatched Phi-2 (model logits): {c['model_ppl']:.1f}. "
         f"Legacy protocol scores output of layer 30, not 31.\n"]
    for regime, alphas in [("raw", ALPHAS), ("scaled", ALPHAS_SCALED)]:
        L += [f"\n## {regime} norm\n", "| protocol | W | " + " | ".join(f"{a:g}" for a in alphas) + " |",
              "|---|---|" + "---|" * len(alphas)]
        keys = dict.fromkeys((r[0], r[1]) for r in rows if r[2] == regime)
        for p, wname in keys:
            vals = {r[3]: r[4] for r in rows if r[0] == p and r[1] == wname and r[2] == regime}
            L.append(f"| {p} | {wname} | " + " | ".join(f"{vals[a]:.1f}" for a in alphas) + " |")
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/ppl_summary{SUFFIX}.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
