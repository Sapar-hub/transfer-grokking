"""Closed-form class-mean bridge at mid layers: accuracy vs KL per layer (steps 2-3).

Bridge (no training):  h_L' = h_L + t * M_L * softmax(z_SLM)   at the last position,
M_L = [mu_c - mean(mu)], mu_c = mean h_L over prompts "# a + b =" / "# a - b =" with answer
c that Phi-2 itself answers correctly (disjoint from the evaluated "% 97" prompts).
h_L = OUTPUT of model.model.layers[L]. At L31 the pinv(lm_head) closed form of
pareto_eval.py is scored on the same prompts as the reference.

The patch touches only the last position, so K/V of earlier positions are unchanged:
the prefix runs once and each condition pushes ONE token through layers L+1..31.

Metrics: greedy accuracy (full-vocab argmax is " n" or "n"), KL(p_orig || p_patched).
Usage: python src/pipeline/mid_layer_bridge.py [N=192]     (~3 min)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from utils import P

REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"
A = "artifacts"
OUT_DIR = f"{A}/mid_layer"
LAYERS = [20, 23, 25, 27, 29, 31]
RATIOS = [0.1, 0.18, 0.3, 0.45, 0.6, 0.8, 1.1, 1.6, 3.0]   # t*||d|| / ||h_L||
KL_LEVELS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
PER_CLASS = 8
BATCH = 64


def eval_sample(op, n):
    """First n pairs of the repo-wide test split -> (prompts, labels, index a*P+b)"""
    rng = np.random.RandomState(42)
    idx = np.arange(P * P); rng.shuffle(idx)
    idx = idx[int(len(idx) * .7):][:n]
    a, b = np.divmod(idx, P)
    sym = {"add": "+", "mult": "*"}[op]
    return [f"# ({i} {sym} {j}) % 97 =" for i, j in zip(a, b)], (a + b if op == "add" else a * b) % P, idx


class Phi2:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
        self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32).eval()
        self.m.requires_grad_(False)
        self.layers = self.m.model.layers
        self.ids_n = torch.tensor([self.tok.encode(str(n))[0] for n in range(P)])
        self.ids_sp = torch.tensor([self.tok.encode(" " + str(n))[0] for n in range(P)])

    def run(self, prompts, want):
        """Full pass -> ({L: last-position h_L}, logits, K/V of the prefix, prefix length)"""
        got, hs = {}, []
        for L in want:
            hs.append(self.layers[L].register_forward_hook(
                lambda m, i, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[:, -1].clone())))
        enc = self.tok(prompts, padding=True, return_tensors="pt")
        assert bool(enc.attention_mask.all()), "prompts must have equal length"
        cache = DynamicCache()
        lo = self.m(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        for h in hs:
            h.remove()
        kv = [(l.keys[:, :, :-1], l.values[:, :, :-1]) for l in cache.layers]
        return got, lo, kv, enc.input_ids.shape[1] - 1

    def tail(self, h, L, kv, pos):
        """Last-position state h after layer L -> final logits"""
        x = h[:, None]
        pid = torch.full((len(h), 1), pos)
        pe = self.m.model.rotary_emb(x, pid)
        cache = DynamicCache()
        for i in range(32):          # layers <= L are never read; they only keep the indices aligned
            cache.update(*kv[i], i)
        for i in range(L + 1, 32):
            o = self.layers[i](x, attention_mask=None, position_ids=pid, past_key_values=cache,
                               use_cache=True, position_embeddings=pe)
            x = o[0] if isinstance(o, tuple) else o
        return self.m.lm_head(self.m.model.final_layernorm(x[:, 0]))


def class_means(phi):
    path = f"{OUT_DIR}/class_means.pt"
    if os.path.exists(path):
        c = torch.load(path, weights_only=True)
        if c["layers"] == LAYERS and c["per_class"] == PER_CLASS:
            return c["mu"]
    rng, prompts, y = np.random.RandomState(0), [], []
    for c in range(P):
        add = [f"# {i} + {c - i} =" for i in range(c + 1)]
        sub = [f"# {c + j} - {j} =" for j in range(P - c)]
        rng.shuffle(add); rng.shuffle(sub)
        k = PER_CLASS // 2
        pick = add[:k] + sub[:k]
        pick += (add[k:] + sub[k:])[:PER_CLASS - len(pick)]
        prompts += pick; y += [c] * len(pick)
    y = torch.tensor(y)
    H, ok, t0 = {L: [] for L in LAYERS}, [], time.time()
    for s in range(0, len(prompts), BATCH):
        got, lo, _, _ = phi.run(prompts[s:s + BATCH], LAYERS)
        yy = y[s:s + BATCH]; top = lo.argmax(1)
        ok.append((top == phi.ids_sp[yy]) | (top == phi.ids_n[yy]))
        for L in LAYERS:
            H[L].append(got[L])
    ok = torch.cat(ok)
    cnt = torch.bincount(y[ok], minlength=P)
    print(f"class means: {len(y)} prompts, Phi-2 correct on {ok.float().mean():.3f}; per class min {cnt.min()} ({time.time() - t0:.0f}s)", flush=True)
    assert cnt.min() > 0
    mu = {L: torch.zeros(P, 2560).index_add_(0, y[ok], torch.cat(H[L])[ok]) / cnt[:, None] for L in LAYERS}
    torch.save({"layers": LAYERS, "per_class": PER_CLASS, "mu": mu}, path)
    return mu


def slm_logits(op, idx):
    sfx = "" if op == "add" else "_mult"
    sd = torch.load(f"{A}/small{sfx}/best_model.pth", map_location="cpu", weights_only=True)
    f = torch.from_numpy(np.load(f"{A}/small_model_activations{sfx}.npy")).float()[idx]
    f = torch.nn.functional.layer_norm(f, (128,), sd["ln_final.weight"], sd["ln_final.bias"])
    z = f @ sd["unembed.weight"].T
    return f, (z + sd["unembed.bias"] if "unembed.bias" in sd else z), sd


def pinv_patch(phi, op, idx):
    """W_closed of pareto_eval.py on ' n' rows"""
    sfx = "" if op == "add" else "_mult"
    _, _, sd = slm_logits(op, idx)
    C = lambda d: (torch.eye(d) - 1.0 / d).double()
    Aphi = phi.m.lm_head.weight[phi.ids_sp].double() * phi.m.model.final_layernorm.weight.double() @ C(2560)
    W = torch.linalg.pinv(Aphi) @ (sd["unembed.weight"].double() * sd["ln_final.weight"].double()) @ C(128)
    F = torch.from_numpy(np.load(f"{A}/small_model_activations{sfx}.npy")).float()[idx]
    return F @ W.float().T


def acc_at_kl(pts, level):
    """Best accuracy with KL <= level (linear interpolation along the curve), as in pareto_eval.py"""
    pts, best = sorted(pts), 0.0
    for (k0, g0), (k1, g1) in zip(pts, pts[1:]):
        if k0 <= level:
            best = max(best, g0)
            if k1 > level:
                best = max(best, g0 + (g1 - g0) * (level - k0) / (k1 - k0))
    return max(best, pts[-1][1]) if pts[-1][0] <= level else best


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 192
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_grad_enabled(False)
    phi = Phi2()
    mu = class_means(phi)
    M = {L: mu[L] - mu[L].mean(0) for L in LAYERS}
    rows, text = [], []
    for op in ["add", "mult"]:
        t0 = time.time()
        prompts, y, idx = eval_sample(op, n)
        y = torch.from_numpy(y).long()
        _, z, _ = slm_logits(op, idx)
        p = z.softmax(1)
        slm_acc = (z.argmax(1) == y).float().mean().item()
        D = {("class-mean", L): p @ M[L] for L in LAYERS}
        D[("pinv", 31)] = pinv_patch(phi, op, idx)
        dn = {k: v.norm(dim=1).mean().item() for k, v in D.items()}
        res, hn, base = {}, {L: [] for L in LAYERS}, 0
        for s in range(0, n, BATCH):
            sl = slice(s, s + BATCH); yy = y[sl]
            got, lo, kv, pos = phi.run(prompts[sl], LAYERS)
            lp0 = lo.log_softmax(1).double()
            good = lambda q: ((q.argmax(1) == phi.ids_sp[yy]) | (q.argmax(1) == phi.ids_n[yy])).sum().item()
            base += good(lo)
            if s == 0:   # the cached tail must reproduce the full forward pass
                err = (phi.tail(got[LAYERS[0]], LAYERS[0], kv, pos) - lo).abs().max().item()
                assert err < 1e-2, f"tail mismatch {err}"
            for (kind, L), d in D.items():
                hm = got[L].norm(dim=1).mean().item(); hn[L].append(hm)
                conds = [(r, r * hm / dn[(kind, L)]) for r in RATIOS]
                if kind == "class-mean":
                    conds.append(("t=1", 1.0))
                for tag, t in conds:
                    lp = phi.tail(got[L] + t * d[sl], L, kv, pos).log_softmax(1).double()
                    acc = res.setdefault((kind, L, tag), [0, 0.0])
                    acc[0] += good(lp); acc[1] += (lp0.exp() * (lp0 - lp)).sum().item()
        base /= n
        text += [f"\n## {op} (n={n}, unpatched greedy {base:.3f}, SLM acc {slm_acc:.3f}, tail check err {err:.1e})\n",
                 "Best greedy accuracy with KL <= level; natural = class-mean shift at t=1.\n",
                 "| bridge | L | natural ratio | natural acc (KL) | " + " | ".join(f"KL≤{k:g}" for k in KL_LEVELS) + " | max acc (KL) |",
                 "|" + "---|" * (len(KL_LEVELS) + 5)]
        for (kind, L) in D:
            c = {tag: (a / n, k / n) for (kk, LL, tag), (a, k) in res.items() if (kk, LL) == (kind, L)}
            rows += [(op, kind, L, tag, f"{a:.4f}", f"{k:.4f}") for tag, (a, k) in c.items()]
            pts = [(0.0, base)] + [(k, a) for a, k in c.values()]
            top = max(c.values(), key=lambda q: (q[0], -q[1]))
            nat = f"{dn[(kind, L)] / np.mean(hn[L]):.2f} | {c['t=1'][0]:.3f} ({c['t=1'][1]:.2f})" if "t=1" in c else "– | –"
            text.append(f"| {kind} | {L} | {nat} | " + " | ".join(f"{acc_at_kl(pts, l):.3f}" for l in KL_LEVELS)
                        + f" | {top[0]:.3f} ({top[1]:.1f}) |")
        print("\n".join(text[-(len(D) + 4):]), f"\n({time.time() - t0:.0f}s)", flush=True)
    with open(f"{OUT_DIR}/bridge.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["op", "bridge", "layer", "ratio", "gen_acc", "KL"]); w.writerows(rows)
    with open(f"{OUT_DIR}/bridge_summary.md", "w") as fh:
        fh.write("# Mid-layer closed-form bridge\n" + "\n".join(text) + "\n")


if __name__ == "__main__":
    main()
