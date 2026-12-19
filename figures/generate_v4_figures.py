"""v4 paper figures from cached v4 artifacts (no model runs).

fig_injection{,_mult}: greedy accuracy and full-vocab KL vs injection ratio
    r = ||t·W f|| / ||h31|| (LN scale invariance makes raw α and rescaling one curve);
    raw-α working points of the norm-collapsed W_CE marked on the axis.
fig_pareto: greedy accuracy vs KL(p_orig || p_patched), add and mult.
Source: artifacts/greedy_eval/pareto{,_mult}.csv (pareto_eval.py),
        artifacts/closed_form/kl{,_mult}.csv norms (closed_form_kl.py summary lines).
Output: artifacts/final/paper_figures/v4_*.png
Usage:  python figures/generate_v4_figures.py
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "artifacts/final/paper_figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [  # validated default slots 1-3 + neutral for the v3 reference
    ("W_CE s42 [sp]", "trained $W_{\\mathrm{CE}}$", "#257de0", "-"),
    ("closed [sp]", "closed form (no training)", "#f47230", "-"),
    ("one-hot MLP [sp]", "one-hot MLP control", "#00b894", "-"),
    ("W_CE s42 [n]", "$W_{\\mathrm{CE}}$, v3 rows \"n\"", "#9c9c9c", "--"),
]
# mean ||W_CE f|| / mean ||h31|| (closed_form_kl.py, kl_summary{_mult}.md)
NORM_RATIO = {"add": 0.319 / 225.8, "mult": 0.254 / 240.1}


def load(op):
    d = defaultdict(list)
    with open(f"artifacts/greedy_eval/pareto{'' if op == 'add' else '_mult'}.csv") as f:
        for row in csv.DictReader(f):
            r = float(row["ratio"])
            if r != float("inf"):
                d[row["W"]].append((r, float(row["gen_acc"]), float(row["KL"])))
    return {k: sorted(v) for k, v in d.items()}


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)


def fig_injection():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
    for row, op in enumerate(("add", "mult")):
        data = load(op)
        for col, (idx, ylab) in enumerate(((1, "greedy accuracy"), (2, "KL(orig ‖ patched), nats"))):
            ax = axes[row, col]
            style(ax)
            for key, label, color, ls in SERIES:
                pts = data[key]
                ax.plot([p[0] for p in pts], [p[idx] for p in pts], ls, color=color, lw=2,
                        label=label)
            ax.set_xscale("log")
            if idx == 2:
                ax.set_yscale("log")
                ax.set_ylim(1e-3, 30)
            else:
                ax.set_ylim(0, 1.03)
            for a in (0.99, 0.995, 0.999):
                r = a / (1 - a) * NORM_RATIO[op]
                ax.axvline(r, color=TEXT2, lw=0.8, ls=":")
                if row == 0 and col == 0:
                    ax.text(r, 0.04, f"raw α={a}", rotation=90, fontsize=7, color=TEXT2,
                            ha="right", va="bottom")
            ax.set_ylabel(ylab, color=TEXT, fontsize=9)
            ax.set_title(f"{'Addition' if op == 'add' else 'Multiplication'} mod 97 — {ylab.split(',')[0]}",
                         fontsize=9, color=TEXT, loc="left")
            if row == 1:
                ax.set_xlabel("injection ratio  r = ‖t·W f‖ / ‖h$_{31}$‖", color=TEXT, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/v4_injection.png", dpi=200)
    plt.close(fig)


def fig_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, op in zip(axes, ("add", "mult")):
        style(ax)
        data = load(op)
        for key, label, color, ls in SERIES:
            pts = [p for p in data[key] if p[2] > 1e-3]
            ax.plot([p[2] for p in pts], [p[1] for p in pts], ls, color=color, lw=2, label=label)
        ax.set_xscale("log")
        ax.set_xlim(1e-2, 20)
        ax.set_ylim(0, 1.03)
        ax.axvline(1.0, color=TEXT2, lw=0.8, ls=":")
        ax.set_xlabel("KL(orig ‖ patched), nats", color=TEXT, fontsize=9)
        ax.set_title(f"{'Addition' if op == 'add' else 'Multiplication'} mod 97", fontsize=9,
                     color=TEXT, loc="left")
    axes[0].set_ylabel("greedy accuracy", color=TEXT, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/v4_pareto.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_injection()
    fig_pareto()
    print(f"saved {OUT}/v4_injection.png, {OUT}/v4_pareto.png")
