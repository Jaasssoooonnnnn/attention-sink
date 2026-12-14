"""Figure for the v1.9 supplementary experiments. Reads results/function/_supplementary.json.

  python analysis/supplementary_fig.py     # writes figures/supplementary.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, COLORS, LABELS  # noqa: E402

o = json.load(open(os.path.join(REPO, "results", "function", "_supplementary.json")))
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

# (a) cost of averaging out per-query abstention, per seed
ax = axes[0]
per = o["C2"]["H3_per_seed"]
groups = [("softmax", "c_softmax_bos", "softmax\n(BOS mass)"), ("gated-head", "c_head_gate", "gated, scalar gate\n(gate)"),
          ("gated", "c_gated_gate", "gated, 64-dim gate\n(gate)")]
for i, (a, k, lab) in enumerate(groups):
    v = [per[s][k] for s in sorted(per)]
    ax.bar(i, np.mean(v), 0.6, color=COLORS[a], alpha=0.85)
    ax.scatter([i] * len(v), v, color="k", s=14, zorder=3)
    ax.text(i, max(v) + 0.07, f"{np.mean(v):.2f}", ha="center", fontsize=9)
ax.set_xticks(range(3), [g[2] for g in groups], fontsize=8.5)
ax.set_ylabel("loss increase (nats)")
ax.set_title("(a) Averaging out per-query abstention", fontsize=10, loc="left")

# (b) no-warmup cells
ax = axes[1]
cells = o["appendix_B"]["cells"]
lrs = ["0.001", "0.002", "0.004", "0.008"]
arms = [("softmax", "-", "o"), ("vscale", "-", "s"), ("gated", "-", "^"), ("softpick", ":", "D"), ("softpick-f32", "-", "D")]
for a, ls, mk in arms:
    y = [cells[f"lr{lr}_wu0"]["mean"][a] for lr in lrs]
    ax.plot(range(4), y, ls=ls, marker=mk, color=COLORS["softpick" if a.startswith("softpick") else a], lw=1.8, ms=6,
            label={"softpick": "softpick, bf16 logits", "softpick-f32": "softpick, fp32 logits"}.get(a) or LABELS[a].split(" (")[0])
ax.set_xticks(range(4), ["1e-3", "2e-3", "4e-3", "8e-3"])
ax.set_xlabel("peak learning rate, no warmup")
ax.set_ylabel("validation loss after 1B tokens")
ax.legend(fontsize=8, frameon=False)
ax.set_title("(b) No warmup: softpick with fp32 logits", fontsize=10, loc="left")

# (c) effective rank per layer (seed 0)
ax = axes[2]
A = o["appendix_C"]["arms"]
for a in ("softmax", "vscale", "gated", "softpick"):
    ax.plot(range(1, 13), A[a]["erank"], color=COLORS[a], lw=1.8, marker="o", ms=4, label=LABELS[a].split(" (")[0])
    ax.plot(range(1, 13), A[a]["erank_rest"], color=COLORS[a], lw=1.2, ls="--")
ax.set_yscale("log")
ax.set_xlabel("layer")
ax.set_ylabel("effective rank of the residual stream")
ax.legend(fontsize=8, frameon=False, title="solid: all tokens; dashed: without BOS", title_fontsize=7.5)
ax.set_title("(c) Effective rank per layer (seed 0)", fontsize=10, loc="left")

for ax in axes:
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
p = os.path.join(REPO, "figures", "supplementary.png")
fig.savefig(p, dpi=180)
print("wrote", os.path.relpath(p, REPO))
