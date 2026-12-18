"""Cache Phi-2's L31 residual (last position) for every (a, b) prompt.

L31 is Phi-2's last decoder layer: after it come only final_layernorm and
lm_head. Any L31 patch of the form h' = (1-α)·h + α·W·f therefore reduces to

    logits = lm_head(final_layernorm(h'))

so one forward pass per prompt is enough for every W and every α.
Downstream experiments (closed_form_probe.py, ...) only need this cache plus
lm_head / final_layernorm weights, which are saved alongside.

Usage: python src/pipeline/cache_residuals.py [add|mult]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import P

OP = sys.argv[1] if len(sys.argv) > 1 else "add"
SUFFIX = "" if OP == "add" else "_mult"
OP_SYMBOL = {"add": "+", "mult": "*"}
PATCH_LAYER = 31
BATCH_SIZE = 64
REV = "810d367871c1d460086d9f82db8696f2e0a0fcd0"

OUT_DIR = "artifacts/residual_cache"
ACT_PATH = f"{OUT_DIR}/phi2_L{PATCH_LAYER}_last{SUFFIX}.npy"
HEAD_PATH = f"{OUT_DIR}/phi2_head.pt"   # op-independent


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(ACT_PATH) and os.path.exists(HEAD_PATH):
        print(f"[cache] {ACT_PATH} exists, skipping.")
        return

    tok = AutoTokenizer.from_pretrained("microsoft/phi-2", revision=REV)
    tok.pad_token = tok.eos_token
    phi2 = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", revision=REV, dtype=torch.float32)
    phi2.eval()

    number_ids = [tok.encode(str(n))[0] for n in range(P)]
    assert all(len(tok.encode(str(n))) == 1 for n in range(P)), "answer tokens must be single tokens"
    ln = phi2.model.final_layernorm
    torch.save({
        "number_ids": number_ids,
        "lm_head_w": phi2.lm_head.weight[number_ids].detach().clone(),
        "lm_head_b": phi2.lm_head.bias[number_ids].detach().clone(),
        "ln_w": ln.weight.detach().clone(), "ln_b": ln.bias.detach().clone(), "ln_eps": ln.eps,
    }, HEAD_PATH)

    captured = []
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[:, -1, :].detach().clone())
    handle = phi2.model.layers[PATCH_LAYER].register_forward_hook(hook)

    pairs = [(i // P, i % P) for i in range(P * P)]   # index = a*P + b, same as labels
    acts, max_err = [], 0.0
    for s in range(0, len(pairs), BATCH_SIZE):
        prompts = [f"# ({a} {OP_SYMBOL[OP]} {b}) % 97 =" for a, b in pairs[s:s + BATCH_SIZE]]
        enc = tok(prompts, padding=True, return_tensors="pt")
        assert bool(enc.attention_mask.all()), "prompts must have equal length (no padding)"
        captured.clear()
        with torch.no_grad():
            out = phi2(**enc)
        h = captured[0]
        # sanity: algebraic head == model's own logits
        recon = ln(h) @ phi2.lm_head.weight[number_ids].T + phi2.lm_head.bias[number_ids]
        max_err = max(max_err, (recon - out.logits[:, -1, number_ids]).abs().max().item())
        acts.append(h.numpy())
        if (s // BATCH_SIZE) % 20 == 0:
            print(f"  {s}/{len(pairs)}  (max recon err so far {max_err:.2e})", flush=True)
    handle.remove()

    acts = np.concatenate(acts).astype(np.float32)
    np.save(ACT_PATH, acts)
    print(f"[cache] saved {acts.shape} -> {ACT_PATH}; max |recon - logits| = {max_err:.2e}")


if __name__ == "__main__":
    main()
