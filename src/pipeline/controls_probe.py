"""Probe column of tab:controls (v4), from the greedy_eval.py sp weights.

v3 tab:controls probe values came from random_baseline.py, whose outputs are not
kept. This recomputes the probe (utils.train_probe = v1-v3 probe, on the 2823 test
pairs) on the 2560-d output of each control trained by greedy_eval.py on " n" rows.
Output: artifacts/greedy_eval/controls_probe.md
Usage:  python src/pipeline/controls_probe.py   (needs greedy_eval.py add sp / mult sp)
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from utils import P, train_probe  # noqa: E402
from greedy_eval import get_split, random_net_features  # noqa: E402

A = "artifacts"
OUT = f"{A}/greedy_eval/controls_probe.md"


def load(path, net):
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval().requires_grad_(False)


def main():
    torch.set_grad_enabled(False)
    _, test = get_split()
    a = torch.arange(P).repeat_interleave(P); b = torch.arange(P).repeat(P)
    F_oh = torch.cat([Fn.one_hot(a, P), Fn.one_hot(b, P)], 1).float()
    lines = ["# Probe on control outputs (greedy_eval.py sp weights, test n=2823)", "",
             "| condition | add | mult |", "|---|---|---|"]
    res = {}
    for op in ("add", "mult"):
        sfx = "" if op == "add" else "_mult"
        wd = f"{A}/greedy_eval/weights_sp{sfx}"
        y = np.load(f"{A}/mod_arithmetic_labels{sfx}.npy")[test]
        F_slm = torch.from_numpy(np.load(f"{A}/small_model_activations{sfx}.npy")).float()
        def pr(net, F):
            return train_probe(net(F[test]).numpy(), y)[0]
        res[("one-hot linear", op)] = [pr(load(f"{wd}/onehot_linear.pt", nn.Sequential(
            nn.Linear(194, 128, bias=False), nn.Linear(128, 2560, bias=False))), F_oh)]
        res[("one-hot MLP", op)] = [pr(load(f"{wd}/onehot_mlp.pt", nn.Sequential(
            nn.Linear(194, 128), nn.ReLU(), nn.Linear(128, 2560, bias=False))), F_oh)]
        res[("random net (5)", op)] = [pr(load(f"{wd}/random_net_r{r}.pt", nn.Linear(128, 2560, bias=False)),
                                          random_net_features(r)) for r in range(5)]
        res[("grokked W_CE (5)", op)] = [pr(load(f"{wd}/W_ce_seed{s}.pt", nn.Linear(128, 2560, bias=False)),
                                            F_slm) for s in range(42, 47)]
        print(op, {k[0]: np.round(v, 4) for k, v in res.items() if k[1] == op}, flush=True)
    for name in ("random net (5)", "one-hot linear", "one-hot MLP", "grokked W_CE (5)"):
        cells = []
        for op in ("add", "mult"):
            v = np.array(res[(name, op)])
            cells.append(f"{v.mean():.3f}" + (f" ± {v.std():.3f}" if len(v) > 1 else ""))
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
