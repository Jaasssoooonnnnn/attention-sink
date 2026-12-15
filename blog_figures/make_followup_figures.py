"""Figures 3 and 4 of the blog post, drawn from results/ (same data as analysis/followup_fig.py).

  python blog_figures/make_followup_figures.py     # writes blog_figures/lr_extended.png, long_nowarmup.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import COLORS, LABELS, arm_of, load_rows, load_curve  # noqa: E402

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
o = json.load(open(os.path.join(REPO, "results", "_followup_verdicts.json")))
ARMS = [("softmax", "o"), ("vscale", "s"), ("gated", "^"), ("softpick-f32", "D")]
col = lambda a: COLORS["softpick" if a.startswith("softpick") else a]
lab = lambda a: "softpick" if a.startswith("softpick") else LABELS[a].split(" (")[0]
OUT = os.path.dirname(os.path.abspath(__file__))

# 1) final loss against peak LR, 1e-3 .. 32e-3
S = o["H1_F2"]["lr_sensitivity"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
for ax, wu, title in ((axes[0], 200, "with warmup"), (axes[1], 0, "no warmup")):
    for a, mk in ARMS:
        ax.plot(range(6), S[f"{a}_wu{wu}"]["final_by_lr"], marker=mk, color=col(a), lw=2.2, ms=7, label=lab(a))
    ax.axvspan(3.5, 5.5, color="0.93", zorder=0)
    ax.text(4.5, 4.05, "softmax stops\nlearning", ha="center", va="center", fontsize=11, color="0.3")
    ax.set_xticks(range(6), ["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("peak learning rate (×1e-3)")
    ax.set_title(title, fontsize=13)
axes[0].set_ylabel("validation loss after 1B tokens")
axes[0].legend(frameon=False, loc="upper left", fontsize=11.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lr_extended.png"), dpi=200)

# 2) 5B tokens without warmup
G = "stability_long"
by = {}
for r in load_rows(G):
    cur = load_curve(G, r["name"])
    by.setdefault(arm_of(r["config"]), []).append({e["step"]: e["val_loss"] for e in cur["eval"]})
tok = 512 * 1024 / 1e9
fig, ax = plt.subplots(figsize=(6.6, 4.3))
for a, mk in ARMS:
    steps = [s for s in sorted(set.intersection(*[set(d) for d in by[a]])) if s > 0]
    x = np.array(steps) * tok
    for d in by[a]:
        ax.plot(x, [d[s] for s in steps], color=col(a), lw=0.9, alpha=0.4)
    ax.plot(x, np.mean([[d[s] for s in steps] for d in by[a]], axis=0), color=col(a), lw=2.6, label=lab(a))
ax.axhline(2.97, color="0.4", lw=1.0, ls=":")
ax.text(5.03, 3.03, "softmax with warmup", ha="right", fontsize=10.5, color="0.35")
ax.set_xlabel("training tokens (billions)")
ax.set_ylabel("validation loss")
ax.set_ylim(2.8, 6.1)
ax.legend(frameon=False, fontsize=11.5, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "long_nowarmup.png"), dpi=200)
print("wrote blog_figures/lr_extended.png, blog_figures/long_nowarmup.png")
