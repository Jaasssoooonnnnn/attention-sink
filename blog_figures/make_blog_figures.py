"""Figures 1, 2, 5, 6, 7, 8 and the interactive figure of the blog post, drawn from results/.

  python blog_figures/make_blog_figures.py
    -> blog_figures/heads.png            figure 1: per-head attention to the first token, one seed per model
       blog_figures/design_map.png       figure 2: sink rate against the largest activation
       blog_figures/code_path.png        figure 5: training loss in the cell where softpick diverged
       blog_figures/bf16.png             figure 6: diverged runs, and gradient error against score size
       blog_figures/abstention_cost.png  figure 7: loss paid when per-query abstention is averaged out
       blog_figures/practical.png        figure 8: cache eviction and length extrapolation
       blog_figures/stress_explorer.html  interactive figure: every stress cell, filled into
                                                          stress_explorer.template.html (next to this script)

Runs are selected exactly as in the post's tables: tuned learning rate for the 5B models (results/stability/_lr_choice.json),
and for the stress grid softpick with fp32 scores wherever those runs exist, otherwise the original softpick runs.
"""
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import arm_of, load_rows  # noqa: E402

SLUG = "2026-12-15-ql2698-attention-sink"
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = HERE
HTML = HERE
os.makedirs(IMG, exist_ok=True)
os.makedirs(HTML, exist_ok=True)
COL = {"softmax": "#1F4E79", "vscale": "#7FA7D1", "gated": "#C0504D", "softpick": "#E3A33B",
       "gated-head": "#DE9A97", "gated-const": "#9A9A9A"}
NAME = {"softmax": "Softmax", "vscale": "V-scale", "gated": "Gated", "softpick": "Softpick"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})

# ---- tuned 5B models -------------------------------------------------------------------------------
choice = json.load(open(os.path.join(REPO, "results", "stability", "_lr_choice.json")))
tuned = collections.defaultdict(list)
for r in load_rows("function"):
    c, a = r["config"], arm_of(r["config"])
    ref = choice.get("gated" if a.startswith("gated") else a)
    if ref is None or c["inject"]["enabled"] or c.get("init_from") or abs(c["train"]["lr"] - ref["lr"]) > 1e-12:
        continue
    tuned[a].append(r)
for a in COL:
    tuned[a].sort(key=lambda r: r["config"]["seed"])
    assert len(tuned[a]) == 3, (a, len(tuned[a]))

# 1) per-head attention to the first token ------------------------------------------------------------
cmap = LinearSegmentedColormap.from_list("sink", ["#F4F6F9", "#9DB7D5", "#1F4E79", "#0B2545"])
fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.05), sharey=True)
for ax, a in zip(axes, ("softmax", "vscale", "gated", "softpick")):
    r = tuned[a][0]
    al = np.array(r["evals"]["migration"]["diag_per_head"]["alpha1"])
    im = ax.imshow(-np.sort(-al, axis=1), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(-0.5, 12), minor=True)
    ax.set_yticks(np.arange(-0.5, 12), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    ax.set_xticks([])
    ax.set_yticks([0, 3, 7, 11], ["1", "4", "8", "12"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(NAME[a], fontsize=13, fontweight="bold", color=COL[a] if a != "softpick" else "#B77B12", pad=6)
    ax.set_xlabel("12 heads, sorted", fontsize=10.5, color="0.3")
    print(f"heads  {a:9s} seed {r['config']['seed']}  cells above 0.3: {(al > 0.3).sum()} of {al.size}")
axes[0].set_ylabel("layer")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, ticks=[0, 0.3, 1])
cb.ax.set_yticklabels(["0", "0.3", "1"])
cb.set_label("attention on the first token", fontsize=10.5)
cb.outline.set_visible(False)
fig.savefig(os.path.join(IMG, "heads.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# 2) cost of averaging out per-query abstention -------------------------------------------------------
BARS = [("softmax", "meanize_bos", "softmax", "sink"), ("vscale", "meanize_bos", "V-scale", "sink"),
        ("gated-head", "meanize_gate", "scalar gate", "gate"), ("gated", "meanize_gate", "gated", "gate"),
        ("softpick", "meanize_rowmass", "softpick", "row mass"), ("gated-const", "meanize_gate", "constant gate", "gate")]
fig, ax = plt.subplots(figsize=(7.6, 3.9))
for i, (a, key, lab, what) in enumerate(BARS):
    v = [r["evals"]["abstain"][key] for r in tuned[a]]
    m = float(np.mean(v))
    prov = a == "softpick"
    ax.bar(i, m, 0.62, color=COL[a], alpha=0.5 if prov else 1.0, hatch="///" if prov else None,
           edgecolor="white" if prov else None, linewidth=0)
    ax.scatter([i - 0.14, i, i + 0.14], v, s=16, color="0.15", zorder=3)
    ax.text(i, max(v) + 0.08, f"{abs(m):.2f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
    print(f"abstain  {lab:14s} {key:16s} mean {m:.3f}  seeds {[round(x, 3) for x in v]}")
ax.set_xticks(range(len(BARS)), [f"{lab}\n({what})" for _, _, lab, what in BARS], fontsize=10.5)
ax.set_ylabel("loss increase (nats)")
ax.set_ylim(0, 3.25)
ax.tick_params(axis="x", length=0)
ax.text(4, 1.42, "provisional", ha="center", fontsize=9.5, color="0.35", style="italic")
fig.tight_layout()
fig.savefig(os.path.join(IMG, "abstention_cost.png"), dpi=200)
plt.close(fig)

# 2b) the cell where softpick diverged: training curves, and what repairs them -------------------------
from common import load_curve, step_series, soft_diverged  # noqa: E402


def smooth(x, w=25):
    return np.convolve(np.concatenate([np.full(w - 1, x[0]), x]), np.ones(w) / w, mode="valid")


def cell_runs(arm, grp):
    rs = [r for r in load_rows(grp) if arm_of(r["config"]) == arm and r["config"]["train"]["lr"] == 8e-3
          and r["config"]["train"]["warmup"] == 200]
    assert len(rs) == 3, (arm, grp, len(rs))
    return sorted(rs, key=lambda r: r["config"]["seed"])


fig, ax = plt.subplots(figsize=(7.6, 3.9))
for arm, grp, col, ls, lab in (("softmax", "stability", COL["softmax"], "-", "softmax, fused kernel"),
                               ("softmax-expl", "stability_explicit", COL["softmax"], (0, (4, 2)), "softmax, explicit code"),
                               ("softpick", "stability", COL["softpick"], "-", "softpick (explicit code)")):
    for i, r in enumerate(cell_runs(arm, grp)):
        st, loss, _, _ = step_series(load_curve(grp, r["name"]))
        st, loss = np.array(st), np.array(loss)
        ok = np.isfinite(loss)
        ax.plot(st[ok], smooth(loss[ok]), color=col, linestyle=ls, lw=1.7, alpha=0.95, label=lab if i == 0 else None)
ax.set_xlabel("training step")
ax.set_ylabel("training loss (smoothed)")
ax.set_ylim(4.5, 11.2)
ax.set_xlim(0, 2000)
ax.legend(frameon=False, fontsize=11, handlelength=2.6, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(IMG, "code_path.png"), dpi=200)
plt.close(fig)

BARS2 = [("softmax", "stability", "softmax\nfused", COL["softmax"]), ("softmax-expl", "stability_explicit", "softmax\nexplicit", COL["softmax"]),
         ("softmax-expl-f32", "explicit_fix", "softmax\nexplicit, fp32", COL["softmax"]),
         ("softpick", "stability", "softpick", COL["softpick"]), ("softpick-f32", "explicit_fix", "softpick\nfp32", COL["softpick"])]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
counts = []
for i, (arm, grp, lab, col) in enumerate(BARS2):
    n = 0
    for r in cell_runs(arm, grp):
        _, loss, _, _ = step_series(load_curve(grp, r["name"]))
        n += bool(r["diverged"]) or bool(soft_diverged(loss, start=200))
    counts.append(n)
    ax[0].bar(i, n, 0.6, color=col)
    ax[0].text(i, n + 0.08, f"{n} of 3", ha="center", va="bottom", fontsize=11, fontweight="bold" if n else "normal")
print("diverged runs of 3 at 8e-3 with warmup:", dict(zip([b[0] for b in BARS2], counts)))
ax[0].set_xticks(range(5), [b[2] for b in BARS2], fontsize=10.5)
ax[0].set_yticks([0, 1, 2, 3])
ax[0].set_ylim(0, 3.6)
ax[0].set_ylabel("diverged runs")
ax[0].tick_params(axis="x", length=0)
num = json.load(open(os.path.join(REPO, "results", "explicit_numerics", "numerics.json")))["agg"]
num = sorted([r for r in num if r["offset"] == 0.0], key=lambda r: r["abs_logit_max"])
x = [r["abs_logit_max"] for r in num]
for key, lab, ls, col in (("explicit", "explicit, bf16 scores", "-", COL["softmax"]), ("E1_fp32S", "explicit, fp32 scores", (0, (4, 2)), COL["softmax"]),
                          ("sdpa_cpu", "fused kernel", "-", "0.55")):
    y = [100 * r[key]["dQ"] for r in num]
    ax[1].plot(x, y, color=col, linestyle=ls, lw=2.2, marker="o", ms=5, label=lab)
    print(f"gradient error {lab:22s}", [round(v, 2) for v in y])
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xticks([10, 100], ["10", "100"])
ax[1].set_yticks([0.1, 1, 10], ["0.1%", "1%", "10%"])
ax[1].minorticks_off()
ax[1].set_xlabel("largest attention score")
ax[1].set_ylabel("error of the query gradient")
ax[1].legend(frameon=False, fontsize=10.5, loc="upper left")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(IMG, "bf16.png"), dpi=200)
plt.close(fig)

# 2c) where the four models sit: sink rate against the largest activation -------------------------------
P = {a: np.mean([(r["evals"]["migration"]["diag"]["ma_absmax_max"], r["evals"]["migration"]["diag"]["sink_rate_0.3"])
                 for r in tuned[a]], axis=0) for a in NAME}
fig, ax = plt.subplots(figsize=(8.2, 3.6))
arrow = dict(arrowstyle="-|>", color="0.25", lw=1.7, shrinkA=12, shrinkB=12, mutation_scale=15)
ax.annotate("", xy=P["vscale"], xytext=P["softmax"], arrowprops=arrow, zorder=2)
ax.text(np.sqrt(P["softmax"][0] * P["vscale"][0]), 0.80, "massive activations removed", ha="center", va="bottom", fontsize=11)
for a in ("gated", "softpick"):
    ax.annotate("", xy=P[a], xytext=P["vscale"], arrowprops=arrow, zorder=2)
ax.text(150, 0.45, "sink removed", ha="right", va="center", fontsize=11)
off = {"softmax": (13, 0), "vscale": (-13, 0), "gated": (-13, 0), "softpick": (13, 0)}
for a in NAME:
    ax.scatter(*P[a], s=260, color=COL[a], edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(NAME[a].lower() if a != "vscale" else "V-scale", P[a], xytext=off[a], textcoords="offset points",
                fontsize=13, fontweight="bold", color=COL[a] if a not in ("vscale", "softpick") else "0.15",
                ha="left" if off[a][0] > 0 else "right", va="center")
    print(f"design {a:9s} largest activation {P[a][0]:6.0f}  sink rate {P[a][1]:.2f}")
ax.set_xscale("log")
ax.set_xlim(40, 4200)
ax.set_ylim(-0.06, 0.98)
ax.set_xticks([100, 200, 500, 1000, 2000], ["100", "200", "500", "1000", "2000"])
ax.minorticks_off()
ax.set_yticks([0, 0.25, 0.5, 0.75], ["0%", "25%", "50%", "75%"])
ax.set_xlabel("largest mid-layer activation")
ax.set_ylabel("heads with a sink")
fig.tight_layout()
fig.savefig(os.path.join(IMG, "design_map.png"), dpi=200)
plt.close(fig)

# 3) cache eviction at a 64-token window and length extrapolation at 2k, as bars -----------------------
from matplotlib.patches import Patch  # noqa: E402

order = ["softmax", "gated", "softpick", "vscale"]
LB = {"softmax": "softmax", "gated": "gated", "softpick": "softpick", "vscale": "V-scale", "gated-const": "constant gate"}
M = {a: {"k1": float(np.mean([r["evals"]["kv"]["grid"]["k1_w64"]["delta"] for r in tuned[a]])),
         "k0": float(np.mean([r["evals"]["kv"]["grid"]["k0_w64"]["delta"] for r in tuned[a]])),
         "len": float(np.mean([r["evals"]["length"]["2048"]["rel_degradation"] for r in tuned[a]]))}
     for a in order + ["gated-const"]}
for a, d in M.items():
    print(f"practical {a:12s} keep {d['k1']:.2f}  drop {d['k0']:.2f}  extrap@2k {d['len']:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
w = 0.4
for i, a in enumerate(order):
    ax[0].bar(i - w / 2, M[a]["k1"], w - 0.07, color=COL[a])
    ax[0].bar(i + w / 2, M[a]["k0"], w - 0.07, color=COL[a], alpha=0.45, hatch="///", edgecolor="white", linewidth=0)
    ax[0].text(i - w / 2, M[a]["k1"] + 0.04, f"{M[a]['k1']:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax[0].text(i + w / 2, M[a]["k0"] + 0.04, f"{M[a]['k0']:.2f}", ha="center", va="bottom", fontsize=10, color="0.35")
ax[0].set_xticks(range(4), [LB[a] for a in order])
ax[0].set_ylabel("loss increase vs. full cache")
ax[0].set_title("Cache: only the last 64 tokens", fontsize=12)
ax[0].legend(handles=[Patch(color="0.35", label="first token kept"),
                      Patch(facecolor="0.7", hatch="///", edgecolor="white", label="first token dropped")],
             frameon=False, fontsize=10.5, loc="upper left")
ax[0].set_ylim(0, max(M[a]["k0"] for a in order) * 1.22)
order_b = order + ["gated-const"]
for i, a in enumerate(order_b):
    ax[1].bar(i, M[a]["len"], 0.62, color=COL[a])
    ax[1].text(i, M[a]["len"] + 0.015, f"{M[a]['len']:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax[1].set_xticks(range(5), [LB[a] for a in order_b], fontsize=11, rotation=30, ha="right", rotation_mode="anchor")
ax[1].set_ylabel("relative loss increase beyond 1k")
ax[1].set_title("Trained on 1k, tested on 2k", fontsize=12)
ax[1].set_ylim(0, 1.15)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(IMG, "practical.png"), dpi=200)
plt.close(fig)

# 4) stress grid: every cell, every seed ---------------------------------------------------------------
cell = collections.defaultdict(list)
for g in ("stability", "stability_fail", "explicit_fix", "explicit_fix_wu0"):
    for r in load_rows(g):
        c = r["config"]
        cell[(arm_of(c), c["train"]["lr"], c["train"]["warmup"])].append(r)
LRS = [0.001, 0.002, 0.004, 0.008, 0.016, 0.032]
data = {"lrs": [1, 2, 4, 8, 16, 32], "models": [], "softpick_bf16": []}
for a, lab in (("softmax", "softmax"), ("vscale", "V-scale"), ("gated", "gated"), ("softpick", "softpick")):
    m = {"key": a, "label": lab, "color": COL[a], "wu200": [], "wu0": []}
    for wu in (200, 0):
        for lr in LRS:
            rs = cell.get((a + "-f32", lr, wu)) if a == "softpick" else cell.get((a, lr, wu))
            if not rs:
                rs = cell[(a, lr, wu)]
                data["softpick_bf16"].append([wu, round(lr * 1000)])
            rs = sorted(rs, key=lambda r: r["config"]["seed"])
            assert len(rs) == 3, (a, lr, wu, len(rs))
            m[f"wu{wu}"].append({"loss": [round(r["final_val_loss"], 3) for r in rs],
                                 "sink": [round(100 * r["final_diag"]["sink_rate_0.3"], 1) for r in rs],
                                 "act": [round(r["final_diag"]["ma_absmax_max"]) for r in rs]})
    data["models"].append(m)
for wu in (200, 0):
    for k in ("loss", "sink", "act"):
        print(f"stress wu{wu:<3d} {k:4s} " + " | ".join(
            "/".join(f"{np.mean(m[f'wu{wu}'][i][k]):.3g}" for m in data["models"]) for i in range(6)))
print("softpick cells from the original (bf16-path) runs:", data["softpick_bf16"])
tpl = open(os.path.join(HERE, "stress_explorer.template.html")).read()
assert tpl.count("__DATA__") == 1
open(os.path.join(HTML, "stress_explorer.html"), "w").write(tpl.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
print("wrote heads.png, design_map.png, code_path.png, bf16.png, abstention_cost.png, practical.png, stress_explorer.html")
