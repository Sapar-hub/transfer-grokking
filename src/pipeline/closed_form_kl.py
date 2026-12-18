"""Cost of the L31 injection over the FULL vocabulary (not just the 97 answers).

closed_form_probe.py splits W_CE into a part visible to the 97 answer rows of
lm_head and an "invisible" remainder (~84% of ||W||^2). The remainder does not
move answer logits, but it can move the other ~51k token logits. Here we
measure, at the last position, on the residual cache:

  acc        argmax over the 97 answer tokens (pipeline convention, "n" no space)
  KL_full    KL(p_orig || p_patched) over the full vocabulary
  KL_rest    same, restricted and renormalised to tokens that are neither
             "n" nor " n" (collateral change outside both answer sets)
  p_ans      probability mass on the 97 "n" tokens after patching
  p_ans_sp   probability mass on the 97 " n" tokens after patching
  gen_acc    full-vocabulary argmax is the correct answer ("n" or " n"):
             what greedy decoding would actually emit

Also reports the α=0 baseline under both answer-token conventions
("n" vs " n"), since the prompt ends with " =".

Needs: cache_residuals.py, cache_activations.py, ce_projection.py (seed 42).
Usage: python src/pipeline/closed_form_kl.py [add|mult]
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
CACHE = f"{A}/residual_cache"
OUT_DIR = f"{A}/closed_form"
CHUNK = 256
ALPHAS_RAW = [0.5, 0.98, 0.99, 0.995, 0.999, 1.0]     # W at its trained norm (~0.3)
ALPHAS_SCALED = [0.05, 0.1, 0.2, 0.3, 0.5]             # W rescaled to ||h31||


def get_split():   # identical to ce_projection.py / l31_patch.py
    rng = np.random.RandomState(42)
    idx = np.arange(P * P)
    rng.shuffle(idx)
    split = int(len(idx) * 0.7)
    return idx[:split], idx[split:]


def centering(d):
    return torch.eye(d) - torch.full((d, d), 1.0 / d)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32)
    ln = phi2.model.final_layernorm
    Wfull, bfull = phi2.lm_head.weight.detach().clone(), phi2.lm_head.bias.detach().clone()
    del phi2

    ids = torch.tensor([tok.encode(str(n))[0] for n in range(P)])
    sp = [tok.encode(" " + str(n)) for n in range(P)]
    assert all(len(t) == 1 for t in sp), "' n' answers must be single tokens"
    ids_sp = torch.tensor([t[0] for t in sp])
    rest = torch.ones(Wfull.shape[0], dtype=torch.bool)
    rest[ids] = False
    rest[ids_sp] = False

    _, test_idx = get_split()
    test_idx = torch.from_numpy(test_idx)
    H = torch.from_numpy(np.load(f"{CACHE}/phi2_L31_last{SUFFIX}.npy"))[test_idx]
    F = torch.from_numpy(np.load(f"{A}/small_model_activations{SUFFIX}.npy"))[test_idx].float()
    y = torch.from_numpy(np.load(f"{A}/mod_arithmetic_labels{SUFFIX}.npy")).long()[test_idx]

    # --- W variants (same construction as closed_form_probe.py) ---
    slm = torch.load(f"{A}/small{SUFFIX}/best_model.pth", map_location="cpu", weights_only=True)
    WU, gs = slm["unembed.weight"].double(), slm["ln_final.weight"].double()
    U, g = Wfull[ids].double(), ln.weight.detach().double()
    Aphi = U * g @ centering(2560).double()
    W_ce = torch.load(f"{A}/ce_projection/seeds{SUFFIX}/W_ce_seed42.pth", weights_only=True)["weight"].double()
    Q, _ = torch.linalg.qr(Aphi.T)
    W_vis = Q @ (Q.T @ W_ce)
    W_cl = torch.linalg.pinv(Aphi) @ (WU * gs) @ centering(128).double()

    def fnorm(W):
        return (F.double() @ W.T).norm(dim=1).mean().item()
    ce_n, h_n = fnorm(W_ce), H.norm(dim=1).mean().item()
    k = h_n / ce_n
    raw = {"W_ce42": W_ce, "W_ce42_visible": W_vis, "closed_ln_aware": W_cl * (ce_n / fnorm(W_cl))}
    scaled = {"W_ce42_x_h31": W_ce * k, "W_ce42_visible_x_h31(same k)": W_vis * k,
              "closed_ln_aware_x_h31": W_cl * (h_n / fnorm(W_cl))}

    def logp(h):
        return torch.log_softmax((ln(h) @ Wfull.T + bfull).double(), dim=-1)

    lp0 = torch.cat([logp(H[s:s + CHUNK]) for s in range(0, len(H), CHUNK)])

    def metrics(W, alpha):
        Wf = W.float()
        acc = kl = klr = pans = pans_sp = gen = 0.0
        for s in range(0, len(H), CHUNK):
            sl = slice(s, s + CHUNK)
            lp = logp((1 - alpha) * H[sl] + alpha * (F[sl] @ Wf.T))
            l0 = lp0[sl]
            acc += (lp[:, ids].argmax(1) == y[sl]).sum().item()
            kl += (l0.exp() * (l0 - lp)).sum(1).sum().item()
            r0 = torch.log_softmax(l0[:, rest], 1); r = torch.log_softmax(lp[:, rest], 1)
            klr += (r0.exp() * (r0 - r)).sum(1).sum().item()
            pans += lp[:, ids].exp().sum(1).sum().item()
            pans_sp += lp[:, ids_sp].exp().sum(1).sum().item()
            top = lp.argmax(1)
            gen += ((top == ids[y[sl]]) | (top == ids_sp[y[sl]])).sum().item()
        n = len(H)
        return acc / n, kl / n, klr / n, pans / n, pans_sp / n, gen / n

    # α=0 baseline, both conventions
    p0 = lp0.exp()
    base = {
        "acc_nospace": (lp0[:, ids].argmax(1) == y).double().mean().item(),
        "acc_space": (lp0[:, ids_sp].argmax(1) == y).double().mean().item(),
        "mass_nospace": p0[:, ids].sum(1).mean().item(),
        "mass_space": p0[:, ids_sp].sum(1).mean().item(),
        "top1_in_space": torch.isin(lp0.argmax(1), ids_sp).double().mean().item(),
        "top1_in_nospace": torch.isin(lp0.argmax(1), ids).double().mean().item(),
        "gen_acc": ((lp0.argmax(1) == ids[y]) | (lp0.argmax(1) == ids_sp[y])).double().mean().item(),
    }
    print("baseline α=0:", {kk: round(v, 4) for kk, v in base.items()})

    rows = []
    for regime, Ws, alphas in [("raw", raw, ALPHAS_RAW), ("scaled", scaled, ALPHAS_SCALED)]:
        for name, W in Ws.items():
            for a in alphas:
                m = metrics(W, a)
                rows.append((regime, name, a, *m))
                print(f"{regime:6s} {name:30s} α={a:<6g} acc={m[0]:.3f} KL={m[1]:.3f} "
                      f"KL_rest={m[2]:.3f} p_ans={m[3]:.3f} p_ans_sp={m[4]:.3f} gen_acc={m[5]:.3f}", flush=True)

    with open(f"{OUT_DIR}/kl{SUFFIX}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["regime", "W", "alpha", "acc", "KL_full", "KL_rest", "p_ans", "p_ans_sp", "gen_acc"])
        for r in rows:
            w.writerow([*r[:3], *[f"{v:.4f}" for v in r[3:]]])

    L = [f"# Full-vocabulary cost of L31 injection (op={OP}, test n={len(H)})\n",
         f"Baseline α=0: acc('n')={base['acc_nospace']:.3f}, acc(' n')={base['acc_space']:.3f}; "
         f"mass on 'n'={base['mass_nospace']:.3f}, on ' n'={base['mass_space']:.3f}; "
         f"top-1 token is ' n' in {base['top1_in_space']:.3f}, 'n' in {base['top1_in_nospace']:.3f} of prompts; "
         f"greedy output correct in {base['gen_acc']:.3f}.\n",
         f"||W_CE f||={ce_n:.3f}, ||h31||={h_n:.1f}, k={k:.0f}. "
         "`visible_x_h31(same k)` uses W_CE's factor, so its answer-visible component equals W_CE's.\n",
         "| regime | W | α | acc ('n') | KL_full | KL_rest | p('n') | p(' n') | gen_acc |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]:g} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.3f} | {r[8]:.3f} |" for r in rows]
    text = "\n".join(L) + "\n"
    with open(f"{OUT_DIR}/kl_summary{SUFFIX}.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
