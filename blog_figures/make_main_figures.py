"""Main figures (vector PDF, one style). python blog_figures/make_main_figures.py [name ...]

Reads results/ (tuned-LR runs only, as in analysis/function.py). Each function docstring states the
one claim its figure supports.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import arm_of, load_rows, load_curve, step_series, soft_diverged, ma_layers  # noqa: E402
import function as F  # noqa: E402

# ---- style -------------------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL, COL2 = 3.25, 6.75
C = {"softmax": "#1f4e79", "vscale": "#6fa0d0", "gated": "#c0392b", "softpick": "#e69f00",
     "gated-const": "#8c8c8c"}
NAME = {"softmax": "Softmax", "vscale": "V-scale", "gated": "Gated", "softpick": "Softpick",
        "gated-const": "Gated, const. gate"}
ORDER = ["softmax", "vscale", "gated", "softpick", "gated-const"]


def save(fig, name):
    p = os.path.join(HERE, name + ".pdf")
    fig.savefig(p)
    plt.close(fig)
    print("wrote", os.path.relpath(p, REPO))


def tuned(rows):
    choice = json.load(open(os.path.join(REPO, "results", "stability", "_lr_choice.json")))
    out = []
    for r in rows:
        a = arm_of(r["config"])
        c = choice["gated" if a.startswith("gated") else a]
        if a in C and abs(r["config"]["train"]["lr"] - c["lr"]) < 1e-12:
            out.append(r)
    return out


def mains(group="function"):
    rows = load_rows(group)
    if group == "function":
        rows = tuned(rows)
    return [r for r in rows if not r["config"]["inject"]["enabled"]]


# ---- figures -----------------------------------------------------------------------------------
def _dissociation(ax, legend=True):
    for group, marker in (("function", "o"), ("scale_L", "^")):
        for r in mains(group):
            a = arm_of(r["config"])
            d = r["evals"]["migration"]["diag"]
            ax.scatter(d["ma_absmax_max"], d["sink_rate_0.3"], s=20 if marker == "o" else 24, marker=marker,
                       edgecolor="white" if marker == "o" else C[a], facecolor=C[a] if marker == "o" else "none",
                       linewidth=0.7, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"massive activation: max$_{\ell<L}\,|h^\ell|$")
    ax.set_ylabel("sink rate (fraction of heads)")
    ax.set_ylim(-0.03, 0.85)
    ax.text(0.98, 0.97, "sink + MA", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="0.35")
    ax.text(0.02, 0.97, "sink, no MA", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="0.35")
    ax.text(0.02, 0.30, "neither", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="0.35")
    if legend:
        for a in ORDER:
            ax.scatter([], [], color=C[a], s=16, label=NAME[a])
        ax.scatter([], [], marker="o", color="k", s=12, label="85M, 3 seeds")
        ax.scatter([], [], marker="^", facecolor="none", edgecolor="k", s=14, label="300M, 3 seeds")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3, borderaxespad=0.2)


ABL = {"softmax": "meanize_bos", "vscale": "meanize_bos", "gated": "meanize_gate",
       "softpick": "meanize_rowmass", "gated-const": "meanize_gate"}
CHAN = {"softmax": "BOS", "vscale": "BOS", "gated": "gate", "softpick": "zero rows", "gated-const": "gate"}
SHORT = {"softmax": "Softmax", "vscale": "V-scale", "gated": "Gated", "softpick": "Softpick",
         "gated-const": "Gated\n(const.)"}


def _abstention_bars(ax):
    vals = defaultdict(list)
    for r in mains("function"):
        a = arm_of(r["config"])
        vals[a].append(r["evals"]["abstain"][ABL[a]])
    for i, a in enumerate(ORDER):
        v = vals[a]
        ax.bar(i, np.mean(v), color=C[a], width=0.68)
        ax.scatter([i] * len(v), v, color="k", s=4, zorder=3)
        ax.text(i, max(v) + 0.07, CHAN[a], ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(ORDER)), [SHORT[a] for a in ORDER], fontsize=6.8)
    ax.set_ylabel(r"$\Delta$loss (nats)")
    ax.set_ylim(0, 3.2)


def fig_teaser():
    """Claim: the 2x2 is realized, and removing the sink moves abstention instead of deleting it."""
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.0), gridspec_kw={"width_ratios": [1.0, 0.9]})
    _dissociation(ax[0])
    ax[0].set_title("(a) separating the sink from massive activations")
    _abstention_bars(ax[1])
    ax[1].set_title("(b) averaging out per-query abstention")
    fig.subplots_adjust(wspace=0.95)
    save(fig, "fig_teaser")


def fig_dissociation():
    """Claim: V-scale keeps the sink and removes massive activations; gated and softpick remove both."""
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    _dissociation(ax)
    save(fig, "fig_dissociation")


def fig_stability():
    """Claim: across the LR/warmup grid and in the plasticity probe, the four mechanisms behave alike."""
    rows = load_rows("stability")
    cells = defaultdict(list)
    for r in rows:
        c = r["config"]
        _, loss, _, _ = step_series(load_curve("stability", r["name"]))
        div = bool(r["diverged"]) or soft_diverged(loss, start=max(c["train"]["warmup"], 1))
        cells[(arm_of(c), c["train"]["warmup"], c["train"]["lr"])].append((r["final_val_loss"], div))
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.85), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    lrs = [1e-3, 2e-3, 4e-3, 8e-3]
    for j, wu in enumerate((200, 0)):
        for a in ["softmax", "vscale", "gated", "softpick"]:
            ys = [np.mean([v for v, _ in cells[(a, wu, lr)]]) for lr in lrs]
            ax[j].plot(lrs, ys, color=C[a], marker="o", label=NAME[a])
            for lr in lrs:
                nd = sum(d for _, d in cells[(a, wu, lr)])
                if nd:
                    y = np.mean([v for v, _ in cells[(a, wu, lr)]])
                    ax[j].annotate(f"{nd}/3 diverged", (lr, y), xytext=(-6, -2), textcoords="offset points",
                                   color=C[a], fontsize=6.5, ha="right", va="center")
        ax[j].set_xscale("log", base=2)
        ax[j].set_xticks(lrs, ["1e-3", "2e-3", "4e-3", "8e-3"])
        ax[j].minorticks_off()
        ax[j].set_xlabel("peak learning rate")
        ax[j].set_title(f"warmup {wu} steps" if wu else "no warmup")
    ax[0].set_ylabel("final validation loss")
    ax[0].legend(loc="upper left")
    # plasticity probe
    for r in tuned(load_rows("function")):
        if not F.is_probe(r["config"]):
            continue
        a = arm_of(r["config"])
        if a == "gated-const":
            continue
        ps = F.probe_stats(load_curve("function", r["name"]))
        x = np.array(ps["steps"]) * 512 * 1024 / 1e9
        ax[2].plot(x, ps["code"], color=C[a], lw=0.9, alpha=0.85)
    ax[2].set_ylim(0.85, 1.6)
    ax[2].set_xlabel("tokens of new-domain training (B)")
    ax[2].set_ylabel("new-domain (code) loss")
    ax[2].set_title("plasticity probe")
    fig.subplots_adjust(wspace=0.38)
    save(fig, "fig_stability")


def fig_abstention():
    """Claim: abstention lives in BOS attention, in the gate, and in all-zero rows; the gate closes
    further for queries that would otherwise sink."""
    rows = mains("function")
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 1.9), gridspec_kw={"width_ratios": [1.25, 1]})
    per = defaultdict(list)
    hi, lo = [], []
    for r in rows:
        a = arm_of(r["config"])
        ph = r["evals"]["migration"]["diag_per_head"]
        pl = r["evals"]["migration"]["diag"]["per_layer"]
        if a in ("softmax", "vscale"):
            per[a].append(np.array(ph["fattn"]).mean(1))
        elif a == "gated":
            per[a].append(np.array(pl["gate_frac_lt_0.1"]))
            hi.append(pl["gate_when_bos_hi"]); lo.append(pl["gate_when_bos_lo"])
        elif a == "softpick":
            per[a].append(np.array(ph["zero_row_frac"]).mean(1))
    lab = {"softmax": "Softmax: attention mass on BOS", "vscale": "V-scale: attention mass on BOS",
           "gated": "Gated: fraction of gate entries < 0.1", "softpick": "Softpick: fraction of all-zero rows"}
    for a in ("softmax", "vscale", "gated", "softpick"):
        m = np.mean(per[a], 0)
        ax[0].plot(range(1, len(m) + 1), m, color=C[a], marker="o", label=lab[a])
    ax[0].set_xlabel("layer")
    ax[0].set_xticks(range(1, 13, 2))
    ax[0].set_ylabel("fraction")
    ax[0].set_title("(a) the abstention channel of each mechanism, per layer")
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(loc="upper right", fontsize=7, handlelength=1.4)
    L = len(hi[0])
    x = np.arange(1, L + 1)
    ax[1].plot(x, np.nanmean(lo, 0), color=C["gated"], marker="o", ls="--", label="queries with BOS mass < 0.1")
    ax[1].plot(x, np.nanmean(hi, 0), color=C["gated"], marker="o", label="queries with BOS mass > 0.5")
    ax[1].set_xlabel("layer")
    ax[1].set_xticks(range(1, 13, 2))
    ax[1].set_ylabel("mean gate value")
    ax[1].set_title("(b) gated attention: gate value by the query's BOS mass")
    ax[1].legend(loc="upper left", fontsize=7, handlelength=1.8)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig_abstention")


def fig_kv_length():
    """Claim: removing the sink does not reduce KV-eviction cost; only the gate improves extrapolation."""
    rows = mains("function")
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.75))
    ws = [32, 64, 128, 256]
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        a = arm_of(r["config"])
        g = r["evals"]["kv"]["grid"]
        for w in ws:
            acc[a][("k1", w)].append(g[f"k1_w{w}"]["delta"])
            acc[a][("k0", w)].append(g[f"k0_w{w}"]["delta"])
        for L in ("1024", "2048", "4096", "8192"):
            acc[a][("len", int(L))].append(r["evals"]["length"][L]["rel_degradation"])
    for a in ["softmax", "vscale", "gated", "softpick"]:
        ax[0].plot(ws, [np.mean(acc[a][("k1", w)]) for w in ws], color=C[a], marker="o", label=NAME[a])
        ax[0].plot(ws, [np.mean(acc[a][("k0", w)]) for w in ws], color=C[a], ls="--", lw=0.8)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(ws, [str(w) for w in ws])
    ax[0].minorticks_off()
    ax[0].set_yscale("log")
    ax[0].set_ylim(0.03, 4.0)
    ax[0].set_xlabel("recent-token window")
    ax[0].set_ylabel(r"$\Delta$loss vs. full cache")
    ax[0].set_title("(a) KV eviction")
    ax[0].legend(loc="upper center", bbox_to_anchor=(1.2, -0.32), ncol=4, columnspacing=0.7, handlelength=1.0,
                 handletextpad=0.3, fontsize=6.3)
    Ls = [2048, 4096, 8192]
    for a in ["softmax", "vscale", "gated", "softpick", "gated-const"]:
        ax[1].plot(Ls, [np.mean(acc[a][("len", L)]) for L in Ls], color=C[a], marker="o",
                   ls=":" if a == "gated-const" else "-", label=NAME[a] if a == "gated-const" else None)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(Ls, ["2k", "4k", "8k"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("test length")
    ax[1].set_ylabel("rel. loss increase beyond 1k")
    ax[1].set_title("(b) length extrapolation")
    ax[1].legend(loc="upper left", fontsize=6.3, handlelength=1.6)
    fig.subplots_adjust(wspace=0.5)
    save(fig, "fig_kv_length")


def fig_bf16():
    """Claim: rounding attention logits to bf16 before the softmax causes the explicit-path divergence."""
    num = json.load(open(os.path.join(REPO, "results", "explicit_numerics", "numerics.json")))["agg"]
    num = [r for r in num if not r.get("offset")]
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.85))
    # (a) divergence counts at LR 8e-3, warmup 200
    groups = [("fused", "stability", lambda c: c["model"]["attn"] == "softmax", C["softmax"]),
              ("explicit", "explicit_fix", lambda c: c["model"]["attn"] == "softmax" and not c["model"].get("explicit_fp32_scores"), C["softmax"]),
              ("explicit+fp32", "explicit_fix", lambda c: c["model"]["attn"] == "softmax" and c["model"].get("explicit_fp32_scores"), C["softmax"]),
              ("softpick", "explicit_fix", lambda c: c["model"]["attn"] == "softpick" and not c["model"].get("explicit_fp32_scores"), C["softpick"]),
              ("softpick+fp32", "explicit_fix", lambda c: c["model"]["attn"] == "softpick" and c["model"].get("explicit_fp32_scores"), C["softpick"])]
    bars = []
    for lab, g, sel, col in groups:
        n = d = 0
        for r in load_rows(g):
            c = r["config"]
            if c["train"]["lr"] != 8e-3 or c["train"]["warmup"] != 200 or not sel(c):
                continue
            _, loss, _, _ = step_series(load_curve(g, r["name"]))
            n += 1
            d += int(bool(r["diverged"]) or soft_diverged(loss, start=200))
        bars.append((lab, d, n, col))
    for i, (lab, d, n, col) in enumerate(bars):
        ax[0].bar(i, d, color=col, width=0.65, hatch="//" if "fp32" in lab else None, edgecolor="white")
        ax[0].text(i, d + 0.08, f"{d}/{n}" if n else "n/a", ha="center", fontsize=6.5)
    ax[0].set_xticks(range(len(bars)), ["fused", "expl.", "expl.\n+fp32", "soft-\npick", "soft-\npick\n+fp32"],
                     fontsize=6.0)
    ax[0].set_ylim(0, 3.6)
    ax[0].set_ylabel("diverged runs")
    ax[0].set_title("(a) LR 8e-3, warmup 200")
    # (b) gradient error vs logit scale (offline, synthetic)
    x = [r["abs_logit_max"] for r in num]
    for key, lab, ls in (("sdpa_cpu", "fused", "-"), ("explicit", "explicit, bf16 logits", "-"),
                         ("E1_fp32S", "explicit, fp32 logits", "--")):
        ax[1].plot(x, [r[key]["dQ"] * 100 for r in num], ls=ls, marker="o", label=lab,
                   color={"sdpa_cpu": "#444444", "explicit": C["softpick"], "E1_fp32S": C["gated"]}[key])
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"max $|$logit$|$")
    ax[1].set_ylabel(r"error of $\partial L/\partial Q$ (%)")
    ax[1].set_title("(b) gradient error")
    ax[1].legend(loc="upper left", fontsize=6.0, handlelength=1.6)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "fig_bf16")


ALL = {"teaser": fig_teaser, "dissociation": fig_dissociation, "stability": fig_stability, "abstention": fig_abstention,
       "kv_length": fig_kv_length, "bf16": fig_bf16}

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
