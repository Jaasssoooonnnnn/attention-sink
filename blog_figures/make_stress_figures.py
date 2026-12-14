"""Figures of the stress grid and the code-path control. Reads results/ only.

python blog_figures/make_stress_figures.py      # writes blog_figures/*.png
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import arm_of, load_rows, load_curve, step_series, soft_diverged  # noqa: E402

OUT = HERE
os.makedirs(OUT, exist_ok=True)

# colour + marker shape per mechanism (shape is the second encoding; palette checked with the validator)
C = {"softmax": "#2a78d6", "vscale": "#1baf7a", "gated": "#e34948", "softpick": "#eda100"}
MK = {"softmax": "o", "vscale": "s", "gated": "^", "softpick": "D"}
NAME = {"softmax": "Softmax", "vscale": "V-scale", "gated": "Gated", "softpick": "Softpick"}
ARMS = ["softmax", "vscale", "gated", "softpick"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "legend.frameon": False,
})


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, REPO))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


ROWS = load_rows("stability")


def fig_design():
    """85M models after 1B tokens (LR 1e-3, 200-step warmup): where each mechanism lands."""
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    pts = defaultdict(list)
    for r in ROWS:
        c = r["config"]
        if c["train"]["lr"] == 1e-3 and c["train"]["warmup"] == 200:
            d = r["final_diag"]
            pts[arm_of(c)].append((d["sink_rate_0.3"], d["ma_absmax_max"]))
    off = {"softmax": (-12, 0, "right"), "vscale": (-12, 0, "right"), "gated": (16, -2, "left"), "softpick": (-6, 24, "left")}
    for a in ARMS:
        x, y = np.array(pts[a]).T
        ax.scatter(x, y, s=70, color=C[a], marker=MK[a], edgecolor=SURF, linewidth=1.5, zorder=3)
        dx, dy, ha = off[a]
        ax.annotate(NAME[a], (x.mean(), np.exp(np.log(y).mean())), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=10, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(20, 600)
    ax.set_yticks([30, 100, 300], ["30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlim(-0.06, 0.72)
    ax.set_xlabel("share of heads with a first-token sink")
    ax.set_ylabel("largest mid-layer activation")
    ax.text(0.70, 520, "sink + large activations", ha="right", va="top", fontsize=8.5, color=INK2)
    ax.text(0.70, 28, "sink only", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.text(-0.04, 28, "neither", ha="left", va="bottom", fontsize=8.5, color=INK2)
    grid(ax, "both")
    ax.set_title("Each mechanism lands in its own corner")
    save(fig, "design_check.png")


def cell_stats():
    cells = defaultdict(list)
    for r in ROWS:
        c = r["config"]
        _, loss, _, _ = step_series(load_curve("stability", r["name"]))
        div = bool(r["diverged"]) or soft_diverged(loss, start=max(c["train"]["warmup"], 1))
        cells[(arm_of(c), c["train"]["warmup"], c["train"]["lr"])].append((r["final_val_loss"], div))
    return cells


def fig_stress():
    """Final validation loss after 1B tokens on the stress grid, mean of three seeds."""
    cells = cell_stats()
    lrs = [1e-3, 2e-3, 4e-3, 8e-3]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
    for ax, wu, title in zip(axes, (200, 0), ("With a 200-step warmup", "With no warmup")):
        for a in ARMS:
            y = [np.mean([v for v, _ in cells[(a, wu, lr)]]) for lr in lrs]
            ax.plot(range(4), y, color=C[a], marker=MK[a], markersize=7, linewidth=2, markeredgecolor=SURF,
                    markeredgewidth=1.2, label=NAME[a], zorder=3)
            nd = sum(d for _, d in cells[(a, wu, 8e-3)])
            if nd:
                ax.annotate(f"{nd} of 3 seeds diverged", (3, y[3]), xytext=(-8, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8.5, color=INK2)
        ax.set_xticks(range(4), ["1e-3", "2e-3", "4e-3", "8e-3"])
        ax.set_xlim(-0.25, 3.25)
        ax.set_xlabel("peak learning rate")
        ax.set_title(title)
        grid(ax)
    axes[0].set_ylabel("validation loss after 1B tokens")
    axes[0].legend(loc="upper left", fontsize=9, handlelength=1.6, borderaxespad=0.2)
    save(fig, "stress_grid.png")


def smooth(x, w=25):
    k = np.ones(w) / w
    xp = np.concatenate([np.full(w - 1, x[0]), x])
    return np.convolve(xp, k, mode="valid")


def fig_control():
    """Training loss in the one cell where softpick diverges (LR 8e-3, 200-step warmup)."""
    groups = [("softmax", "stability", "softmax", "-", "Softmax, fused kernel"),
              ("softmax-expl", "stability_explicit", "softmax", (0, (4, 2)), "Softmax, explicit code path"),
              ("softpick", "stability", "softpick", "-", "Softpick (explicit code path)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ends = {}
    for arm, grp, col, ls, lab in groups:
        first = True
        for r in sorted(load_rows(grp), key=lambda r: r["config"]["seed"]):
            c = r["config"]
            if arm_of(c) != arm or c["train"]["lr"] != 8e-3 or c["train"]["warmup"] != 200:
                continue
            st, loss, _, _ = step_series(load_curve(grp, r["name"]))
            ok = np.isfinite(loss)
            y = smooth(loss[ok])
            ax.plot(st[ok], y, color=C[col], linestyle=ls, linewidth=1.6, alpha=0.9, label=lab if first else None)
            ends.setdefault(lab, []).append(y[-1])
            first = False
    ax.set_xlabel("training step (0.52M tokens each)")
    ax.set_ylabel("training loss (smoothed)")
    ax.set_ylim(4.5, 11.2)
    ax.set_xlim(0, 2000)
    grid(ax)
    ax.legend(loc="upper right", fontsize=9, handlelength=2.6, borderaxespad=0.2)
    ax.set_title("Training loss at learning rate 8e-3 with a 200-step warmup")
    save(fig, "code_path_control.png")


if __name__ == "__main__":
    fig_design()
    fig_stress()
    fig_control()
