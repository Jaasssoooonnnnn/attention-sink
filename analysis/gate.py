"""Reproduction gate verdict and figures (HYPOTHESES.md §G).

python analysis/gate.py [--group repro_gate]
Writes figures/gate_*.png and results/<group>/_verdict.json (thresholds copied from HYPOTHESES.md).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, COLORS, LABELS, arm_of, load_rows, load_curve, ma_layers, savefig  # noqa: E402


def tok0_ratio(diag):
    pl = diag["per_layer"]["ma_tok0_norm_ratio"]
    return float(np.max(pl[:-1])) if len(pl) > 1 else float(pl[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="repro_gate")
    a = ap.parse_args()
    rows = {arm_of(r["config"]): r for r in load_rows(a.group)}
    curves = {k: load_curve(a.group, r["name"]) for k, r in rows.items()}
    order = [k for k in ["softmax", "vscale", "gated", "softpick", "gated-frozen"] if k in rows]

    # ---- verdict -----------------------------------------------------------------------------
    fin = {k: curves[k]["diag"][-1] for k in order if curves[k]["diag"]}
    m = {}
    for k, d in fin.items():
        m[k] = {"step": d["step"], "sink03": d["sink_rate_0.3"], "sink02": d["sink_rate_0.2"],
                "fattn": d["fattn_mean"], "tok0_ratio": tok0_ratio(d), "ma_ratio_max": d["ma_ratio_max"],
                "rgs_median": d.get("rgs_median"), "ma_absmax_max": d["ma_absmax_max"], "ma_layers": ma_layers(d), "val_loss": rows[k]["final_val_loss"],
                "sink03_rest": d["sink_rate_0.3_rest"], "zero_row_frac": d["zero_row_frac_mean"]}
    # v1.2 (HYPOTHESES, post-review, pre-data): MA = mid-layer max|h| + 2402.17762 criterion.
    # v1.1 checks (BOS norm ratio as the MA quantity) are kept under checks_v1_1 for comparison.
    v = {"metrics": m, "checks": {}, "checks_v1_1": {}}
    S = m.get("softmax")
    if S:
        early = [d for d in curves["softmax"]["diag"] if d["step"] == 200]
        e200 = early[0]["sink_rate_0.3"] if early else None
        g1 = bool(S["sink03"] >= 0.15 and (e200 is None or S["sink03"] > e200))
        c, o = v["checks"], v["checks_v1_1"]
        c["G1_softmax_sink"] = o["G1_softmax_sink"] = g1
        c["G2_softmax_MA"] = bool(S["ma_layers"] >= 1)
        o["G2_softmax_MA"] = bool(S["tok0_ratio"] >= 10)
        if "gated" in m:
            G = m["gated"]
            attn = G["fattn"] <= S["fattn"] / 3 and G["sink03"] <= S["sink03"] / 3
            c["G3_gated_suppresses"] = bool(attn and G["ma_layers"] == 0 and G["ma_absmax_max"] <= S["ma_absmax_max"] / 3)
            o["G3_gated_suppresses"] = bool(attn and G["tok0_ratio"] <= S["tok0_ratio"] / 3)
        if "softpick" in m:
            P = m["softpick"]
            c["D1_softpick_neither"] = bool(P["sink03"] <= 0.05 and P["ma_layers"] == 0
                                            and P["ma_absmax_max"] <= S["ma_absmax_max"] / 3)
            o["D1_softpick_neither"] = bool(P["sink03"] <= 0.05 and P["tok0_ratio"] <= S["tok0_ratio"] / 3)
        if "vscale" in m:
            V = m["vscale"]
            sink_rgs = (V["sink03"] >= 0.5 * S["sink03"] and V["rgs_median"] is not None
                        and V["rgs_median"] < S["rgs_median"])
            c["D2_vscale_separates"] = bool(sink_rgs and V["ma_layers"] == 0 and V["ma_absmax_max"] <= 0.5 * S["ma_absmax_max"])
            o["D2_vscale_separates"] = bool(sink_rgs and V["tok0_ratio"] <= 0.5 * S["tok0_ratio"])
        for k, chk in (("gate_pass", c), ("gate_pass_v1_1", o)):
            v[k] = all(chk.get(x, False) for x in ("G1_softmax_sink", "G2_softmax_MA", "G3_gated_suppresses"))
    with open(os.path.join(REPO, "results", a.group, "_verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps(v, indent=1))

    # ---- fig 1: emergence over training --------------------------------------------------------
    fig, ax = plt.subplots(1, 5, figsize=(21, 3.8))
    for k in order:
        ds = curves[k]["diag"]
        st = [d["step"] for d in ds]
        tok = rows[k]["config"]["train"]["batch_size"] * rows[k]["config"]["data"]["seq_len"]
        x = np.array(st) * tok / 1e9
        kw = dict(color=COLORS[k], label=LABELS[k], lw=1.8)
        ax[0].plot(x, [d["sink_rate_0.3"] for d in ds], **kw)
        ax[1].plot(x, [d["fattn_mean"] for d in ds], **kw)
        ax[2].plot(x, [d["ma_absmax_max"] for d in ds], **kw)
        ax[3].plot(x, [tok0_ratio(d) for d in ds], **kw)
        ax[4].plot(x, [d.get("rgs_median", np.nan) for d in ds], **kw)
    titles = ["sink rate (ε=0.3)", "mean attention on BOS", "max |h| (layers < L)",
              "BOS norm / other tokens", "gradient-sink ratio R_GS"]
    for a_, ti in zip(ax, titles):
        a_.set_title(ti, fontsize=11)
        a_.set_xlabel("training tokens (B)")
        a_.grid(alpha=0.3)
    for i in (2, 3, 4):
        ax[i].set_yscale("log")
    ax[0].legend(fontsize=8, frameon=False)
    savefig(fig, f"{a.group}_emergence.png")

    # ---- fig 2: per-layer profile at the end ---------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    for k in order:
        d = fin[k]
        L = len(d["per_layer"]["ma_tok0_norm_ratio"])
        ph = rows[k]["final_diag_per_head"]
        a1 = np.array(ph["alpha1"]).mean(1)
        kw = dict(color=COLORS[k], label=LABELS[k], marker="o", ms=3)
        ax[0].plot(range(L), a1, **kw)
        ax[1].plot(range(L), d["per_layer"]["ma_absmax"], **kw)
        ax[2].plot(range(L), d["per_layer"]["ma_tok0_norm_ratio"], **kw)
        if "rgs" in d["per_layer"]:
            ax[3].plot(range(L), d["per_layer"]["rgs"], **kw)
    for a_, ti in zip(ax, ["BOS sink score α₀ (mean over heads)", "max |h| per layer",
                            "BOS norm / other tokens", "R_GS per layer"]):
        a_.set_title(ti, fontsize=11)
    for i in (1, 2, 3):
        ax[i].set_yscale("log")
    for a_ in ax:
        a_.set_xlabel("layer")
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8, frameon=False)
    savefig(fig, f"{a.group}_layers.png")

    # ---- fig 3: function-eval preview (single seed; exploratory, not a hypothesis test) -----------
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ws = [32, 64, 128, 256]
    for k in order:
        e = rows[k]["evals"]
        if "kv" in e and e["kv"]:
            g = e["kv"]["grid"]
            ax[0].plot(ws, [g[f"k0_w{w}"]["delta"] for w in ws], color=COLORS[k], ls="--", marker="o", ms=3)
            ax[0].plot(ws, [g[f"k1_w{w}"]["delta"] for w in ws], color=COLORS[k], marker="o", ms=3, label=LABELS[k])
            ax[1].plot(ws, [g[f"k0_w{w}"]["delta"] - g[f"k1_w{w}"]["delta"] for w in ws], color=COLORS[k], marker="o", label=LABELS[k])
        if "length" in e:
            Ls = sorted(e["length"], key=int)
            ax[2].plot([int(L) for L in Ls], [e["length"][L]["rel_degradation"] for L in Ls], color=COLORS[k], marker="o", label=LABELS[k])
    ax[0].set_title("KV eviction: Δloss vs window (solid: keep BOS, dashed: not)", fontsize=10)
    ax[1].set_title("gain from keeping BOS = Δ(k=0) − Δ(k=1)", fontsize=10)
    ax[2].set_title("length extrapolation: relative loss rise beyond 1k", fontsize=10)
    for a_ in ax[:2]:
        a_.set_xscale("log", base=2)
        a_.set_xlabel("window (tokens)")
    ax[0].set_yscale("log")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("test length")
    for a_ in ax:
        a_.grid(alpha=0.3)
    ax[1].legend(fontsize=8, frameon=False)
    savefig(fig, f"{a.group}_evals_preview.png")


if __name__ == "__main__":
    main()
