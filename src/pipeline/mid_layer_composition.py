"""Does Phi-2 USE an answer injected at a mid layer, or only emit it? (step 4)

Injects the class-mean bridge of mid_layer_bridge.py for a value c' unrelated to the
prompt's own answer, so the output can be checked for tracking the injected value.
Composition -> c'+1; logit fusion -> c'; c'-1 controls for numeric neighbourhood.

  same    "# (a + b) % 97 + 1 =": patch and read-out on the last "=".
  cross   few-shot prompts whose last block never writes the answer; patch on the block's
          first "=", read-out on the later one:
            copy   "# a + b = y\\n# y ="      add1   "a + b = ? Add 1 ="
          "donor" control: replace the state on "=" by Phi-2's OWN state from a prompt with
          another sum. If that does not move the output either, later tokens do not read the
          answer from "=" at that layer, whatever the bridge.
          (Zero-shot "# a + b = y\\n# y + 1 =" is unusable: Phi-2 scores 0.000 unpatched.)

  route   where does the later "=" of the copy format get the answer from? Donor states are put
          on each position of the last block "a + b = y\\n# y =" in turn, on the operands
          (a + b) jointly, and on everything between them and the final "=" jointly.
  route_late  same at L15-L24 for groups: operands, between, both together, the final "="
          alone, and operands + final "=" (tests redundancy vs. the read-out having already read).

Usage: python src/pipeline/mid_layer_composition.py same|cross|route|route_late [N]   (~1 min each)
Needs artifacts/mid_layer/class_means.pt from mid_layer_bridge.py.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import csv
import numpy as np
import torch
from transformers import DynamicCache

from utils import P
from mid_layer_bridge import Phi2, class_means, OUT_DIR

LAYERS = [20, 23, 25, 27, 29]
TS = [1.0, 2.0]                 # x natural class-mean shift
SAME = "# {e} + 1 ="
CROSS = {   # name: (few-shot prefix, text after the expression)
    "copy": ("# 3 + 4 = y\n# y = 7\n# 20 + 15 = y\n# y = 35\n# 11 + 31 = y\n# y = 42\n# ", " = y\n# y ="),
    "add1": ("3 + 4 = ? Add 1 = 8\n20 + 15 = ? Add 1 = 36\n11 + 31 = ? Add 1 = 43\n", " = ? Add 1 ="),
}
DONOR_LAYERS = [10, 15, 20, 23, 25, 27, 29]
ROUTE_LAYERS = [5, 10, 15, 20]
LATE_LAYERS = [15, 18, 20, 22, 24]


def capture(phi, prompts, patch_pos_from_end, layers=LAYERS, on_eq=True):
    """-> ({L: h_L at positions patch..end}, final logits, prefix K/V, patch position)"""
    got, hs = {}, []
    k = patch_pos_from_end
    for L in layers:
        hs.append(phi.layers[L].register_forward_hook(
            lambda m, i, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[:, -k:].clone())))
    enc = phi.tok(prompts, padding=True, return_tensors="pt")
    assert bool(enc.attention_mask.all()), "prompts must have equal length"
    cache = DynamicCache()
    lo = phi.m(**enc, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    for h in hs:
        h.remove()
    pos = enc.input_ids.shape[1] - k
    assert not on_eq or (enc.input_ids[:, pos] == phi.tok.encode(" =")[0]).all(), "patch must sit on ' ='"
    return got, lo, [(l.keys[:, :, :pos], l.values[:, :, :pos]) for l in cache.layers], pos


def tail(phi, x, L, kv, pos):
    """States x (B, S, d) after layer L at positions pos.. -> final logits at the last position"""
    S = x.shape[1]
    pid = torch.arange(pos, pos + S)[None].expand(len(x), -1)
    pe = phi.m.model.rotary_emb(x, pid)
    mask = torch.ones(S, pos + S, dtype=torch.bool).tril(pos)[None, None]
    cache = DynamicCache()
    for i in range(32):
        cache.update(*kv[i], i)
    for i in range(L + 1, 32):
        o = phi.layers[i](x, attention_mask=mask, position_ids=pid, past_key_values=cache,
                          use_cache=True, position_embeddings=pe)
        x = o[0] if isinstance(o, tuple) else o
    return phi.m.lm_head(phi.m.model.final_layernorm(x[:, -1]))


def hit(phi, lo, c):
    """fraction of prompts whose greedy output is the number c (as " n" or "n")"""
    ok = (c >= 0) & (c < P); c = c.clamp(0, P - 1); t = lo.argmax(1)
    return (((t == phi.ids_sp[c]) | (t == phi.ids_n[c])) & ok).float().mean().item()


def pairs():
    """(a, b) of the repo-wide test split, in order"""
    idx = np.arange(P * P); np.random.RandomState(42).shuffle(idx)
    return np.divmod(idx[int(len(idx) * .7):], P)


def effect(phi, lo0, lo, c):
    """[out=c, out=c+1, out=c-1, dlogp c, dlogp c+1, dlogp c-1, KL]"""
    lp0, lp = lo0.log_softmax(1), lo.log_softmax(1)
    d = lambda q: (lp - lp0).gather(1, phi.ids_sp[q][:, None]).mean().item()
    return [hit(phi, lo, c), hit(phi, lo, c + 1), hit(phi, lo, c - 1), d(c), d(c + 1), d(c - 1),
            (lp0.exp() * (lp0 - lp)).sum(1).mean().item()]


def show(tag, r):
    print(f"   {tag:16s} out: c' {r[0]:.3f}  c'+1 {r[1]:.3f}  c'-1 {r[2]:.3f} | "
          f"dlogp: c' {r[3]:+.2f}  c'+1 {r[4]:+.2f}  c'-1 {r[5]:+.2f} | KL {r[6]:.2f}", flush=True)


def run_same(phi, mu, n):
    a, b = pairs(); keep = a + b < P - 1
    s = torch.from_numpy((a + b)[keep][:n])
    enc = phi.tok([SAME.format(e=f"{i} + {j}") for i, j in zip(a[keep][:n], b[keep][:n])], padding=True, return_tensors="pt")
    assert bool(enc.attention_mask.all())
    lo = phi.m(**enc, use_cache=False, logits_to_keep=1).logits[:, -1]
    print(f"same: ceiling on plain sums, unpatched: s+1 {hit(phi, lo, s + 1):.3f}, s {hit(phi, lo, s):.3f}")
    inj = torch.from_numpy(np.random.RandomState(0).randint(1, P - 1, n))
    got, lo0, kv, pos = capture(phi, [SAME.format(e=f"({i} + {j}) % 97") for i, j in zip(a[:n], b[:n])], 1)
    assert (tail(phi, got[20], 20, kv, pos) - lo0).abs().max() < 1e-2, "tail mismatch"
    rows = []
    for L in LAYERS:
        for t in TS:
            r = effect(phi, lo0, tail(phi, got[L] + t * (mu[L] - mu[L].mean(0))[inj][:, None], L, kv, pos), inj)
            rows.append(["same", "bridge", L, t, *r]); show(f"L{L} t={t:g}", r)
    return rows


def run_cross(phi, mu, n):
    a, b = pairs(); keep = (a + b < P - 1) & (a + b > 0)
    a, b = a[keep][:n], b[keep][:n]
    s = torch.from_numpy(a + b); donor = torch.arange(n).roll(1)
    m = s[donor] != s                      # c' = the donor prompt's sum, for bridge and donor alike
    rows = []
    for name, (pre, suf) in CROSS.items():
        got, lo0, kv, pos = capture(phi, [f"{pre}{i} + {j}{suf}" for i, j in zip(a, b)], len(phi.tok.encode(suf)), DONOR_LAYERS)
        assert (tail(phi, got[10], 10, kv, pos) - lo0).abs().max() < 1e-2, "tail mismatch"
        print(f"cross/{name}: unpatched: s {hit(phi, lo0, s):.3f}, s+1 {hit(phi, lo0, s + 1):.3f}; n={int(m.sum())}")
        for L in DONOR_LAYERS:
            for kind in ["donor"] + (["bridge"] if L in mu else []):
                x = got[L].clone()
                x[:, 0] = got[L][donor, 0] if kind == "donor" else x[:, 0] + (mu[L] - mu[L].mean(0))[s[donor]]
                r = effect(phi, lo0[m], tail(phi, x, L, kv, pos)[m], s[donor][m])
                rows.append([f"cross/{name}", kind, L, 1.0, *r]); show(f"L{L} {kind}", r)
    return rows


def run_route(phi, mu, n, late=False):
    layers = LATE_LAYERS if late else ROUTE_LAYERS
    a, b = pairs(); keep = (a + b < P - 1) & (a + b > 0)
    a, b = a[keep][:n], b[keep][:n]
    s = torch.from_numpy(a + b); donor = torch.arange(n).roll(1); m = s[donor] != s
    pre, suf = CROSS["copy"]
    names = ["a", "+", "b"] + [phi.tok.decode([t]).strip(" ").replace("\n", "\\n") for t in phi.tok.encode(suf)]
    k = len(names)
    got, lo0, kv, pos = capture(phi, [f"{pre}{i} + {j}{suf}" for i, j in zip(a, b)], k, layers, on_eq=False)
    assert (tail(phi, got[layers[0]], layers[0], kv, pos) - lo0).abs().max() < 1e-2, "tail mismatch"
    print(f"route: unpatched out=s {hit(phi, lo0[m], s[m]):.3f}; n={int(m.sum())}; positions {names}")
    sets = {f"{i}:{names[i]}": [i] for i in range(k - 1) if i != 1}
    sets.update({"operands": [0, 1, 2], "between": list(range(3, k - 1))})
    if late:
        ops, mid, last = [0, 1, 2], list(range(3, k - 1)), [k - 1]
        sets = {"operands": ops, "between": mid, "operands+between": ops + mid, "final=": last, "operands+final=": ops + last}
    rows = []
    for L in layers:
        for name, ps in sets.items():
            x = got[L].clone(); x[:, ps] = got[L][donor][:, ps]
            lo = tail(phi, x, L, kv, pos)[m]
            e = effect(phi, lo0[m], lo, s[donor][m]); own = hit(phi, lo, s[m])
            rows.append([L, name, own, e[0], e[6]])
            print(f"   L{L:2d} {name:16s} out: own s {own:.3f}  donor c' {e[0]:.3f} | KL {e[6]:.3f}", flush=True)
    return rows


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "same"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else {"same": 64, "cross": 32, "route": 24, "route_late": 24}[mode]
    torch.set_grad_enabled(False)
    phi = Phi2()
    rows = {"same": run_same, "cross": run_cross, "route": run_route,
            "route_late": lambda *x: run_route(*x, late=True)}[mode](phi, class_means(phi), n)
    with open(f"{OUT_DIR}/composition_{mode}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "position", "out_own", "out_donor", "KL"] if mode.startswith("route") else ["format", "patch", "layer", "t", "out_c", "out_c+1", "out_c-1", "dlogp_c", "dlogp_c+1", "dlogp_c-1", "KL"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
