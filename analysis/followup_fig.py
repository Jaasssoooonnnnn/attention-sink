"""Figure for the follow-up experiments after the midterm feedback (HYPOTHESES v1.15 / v1.16).
Reads results/_followup_verdicts.json and the stability_long curves.

  python analysis/followup_fig.py     # writes figures/followup.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, COLORS, LABELS, arm_of, load_rows, load_curve, savefig  # noqa: E402

o = json.load(open(os.path.join(REPO, "results", "_followup_verdicts.json")))
ARMS = [("softmax", "o"), ("vscale", "s"), ("gated", "^"), ("softpick-f32", "D")]
col = lambda a: COLORS["softpick" if a.startswith("softpick") else a]
lab = lambda a: "softpick (fp32 scores)" if a.startswith("softpick") else LABELS[a].split(" (")[0]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

# (a), (b) final loss against peak LR, main grid extended to 32e-3
S = o["H1_F2"]["lr_sensitivity"]
ticks = ["1e-3", "2e-3", "4e-3", "8e-3", "16e-3", "32e-3"]
for ax, wu, title in ((axes[0], 200, "(a) Warmup 200 steps"), (axes[1], 0, "(b) No warmup")):
    for a, mk in ARMS:
        ax.plot(range(6), S[f"{a}_wu{wu}"]["final_by_lr"], marker=mk, color=col(a), lw=1.8, ms=6, label=lab(a))
    ax.axvspan(3.5, 5.5, color="0.92", zorder=0)
    ax.text(0.79, 0.04, "new runs", ha="center", fontsize=8, color="0.35", transform=ax.transAxes)
    ax.set_xticks(range(6), ticks)
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("validation loss after 1B tokens")
    ax.set_title(title, fontsize=10, loc="left")
axes[0].legend(fontsize=8, frameon=False, loc="upper left")

# (c) 5B tokens without warmup: val loss along training, 3 seeds
ax = axes[2]
G = "stability_long"
by = {}
for r in load_rows(G):
    cur = load_curve(G, r["name"])
    by.setdefault(arm_of(r["config"]), []).append({e["step"]: e["val_loss"] for e in cur["eval"]})
tok = 512 * 1024 / 1e9
for a, mk in ARMS:
    steps = sorted(set.intersection(*[set(d) for d in by[a]]))
    steps = [s for s in steps if s > 0]
    x = np.array(steps) * tok
    for d in by[a]:
        ax.plot(x, [d[s] for s in steps], color=col(a), lw=0.8, alpha=0.45)
    ax.plot(x, np.mean([[d[s] for s in steps] for d in by[a]], axis=0), color=col(a), lw=2.0, label=lab(a))
ax.axhline(2.97, color="0.4", lw=0.8, ls=":")
ax.text(5.0, 3.02, "softmax with warmup, 5B", ha="right", fontsize=7.5, color="0.35")
ax.set_xlabel("training tokens (billions)")
ax.set_ylabel("validation loss")
ax.set_ylim(2.8, 6.6)
ax.set_title("(c) No warmup, LR 4e-3, 5B tokens", fontsize=10, loc="left")

fig.tight_layout()
savefig(fig, "followup.png")
