"""Mechanism check for the quantization result (HYPOTHESES appendix D2). Reads results/quant_mech/*.json
and, for the validity check, results/quant/*.json.

  python analysis/quant_mech.py     # writes results/quant_mech/_verdict.json and figures/quant_mech.png

Cells, all W8A8 (D = loss increase over fp32):
  A  ranges from all positions,  first token quantized   (the appendix-D setting)
  B  ranges from all positions,  first token left in fp32
  C  ranges from positions >= 1, first token quantized   (its values are clipped)
  E  ranges from positions >= 1, first token left in fp32
C_a = D(C) - D(E): cost of clipping the first token.  R_a = D(B) - D(E): cost of the stretched range.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, COLORS, LABELS, load_rows
from quant import MAIN, FLOOR, LO, HI, arm

CELLS = ["A", "B", "C", "E"]
ESTS = ("minmax", "pct")


def rho(X, r_head):
    """The appendix-D index applied to a per-arm quantity X."""
    free = 0.5 * (X["gated"] + X["softpick"])
    gap = X["softmax"] - free
    out = {"values": X, "free": free, "gap_softmax_free": gap, "r_head": r_head}
    out["null"] = bool(gap < FLOOR or gap < 2 * r_head)
    if not out["null"]:
        out["rho"] = (X["vscale"] - free) / gap
    return out


def main():
    by = {}
    for r in load_rows("quant_mech"):
        by.setdefault(arm(r), []).append(r)
    old = {r["name"]: r for r in load_rows("quant")}
    D = lambda r, c, e: r["variants"][f"{c}/{e}"]["delta"]
    res = {"n_rows": sum(len(v) for v in by.values()), "cells": {}, "validity": {}, "resid": {}}

    # validity: cell A reproduces the appendix-D W8A8 number
    worst = 0.0
    for rs in by.values():
        for r in rs:
            for e in ESTS:
                worst = max(worst, abs(D(r, "A", e) - old[r["name"]]["variants"][f"W8A8/{e}"]["delta"]))
    res["validity"] = {"max_abs_diff_A_vs_appendix_D": worst, "ok": bool(worst <= 0.01)}

    head = by.get("gated-head", [])
    rng = lambda xs: max(xs) - min(xs)
    for e in ESTS:
        res["cells"][e] = {a: {c: D(by[a][0], c, e) for c in CELLS} for a in MAIN}
        res["cells"][e]["gated-head"] = [{c: D(r, c, e) for c in CELLS} for r in head]
    for a in MAIN:
        res["resid"][a] = [{"layer": x["layer"], "absmax0": x["absmax0"], "absmax_rest": x["absmax_rest"]}
                           for x in by[a][0]["resid"]]

    v = {}
    for e in ESTS:
        cl = res["cells"][e]
        C = {a: cl[a]["C"] - cl[a]["E"] for a in MAIN}
        R = {a: cl[a]["B"] - cl[a]["E"] for a in MAIN}
        Ch = [h["C"] - h["E"] for h in cl["gated-head"]]
        Rh = [h["B"] - h["E"] for h in cl["gated-head"]]
        free_A = 0.5 * (cl["gated"]["A"] + cl["softpick"]["A"])
        f = {a: (cl[a]["A"] - cl[a]["B"]) / (cl[a]["A"] - free_A) for a in ("softmax", "vscale")}
        v[e] = {"clip": {**rho(C, rng(Ch)), "head": Ch}, "range": {**rho(R, rng(Rh)), "head": Rh},
                "recovery_f": f, "residual_E": {a: cl[a]["E"] for a in MAIN},
                "residual_E_head": [h["E"] for h in cl["gated-head"]]}
    mm, pc = v["minmax"], v["pct"]
    c1 = (not mm["clip"]["null"]) and mm["clip"]["rho"] >= HI
    c2 = (not mm["range"]["null"]) and mm["range"]["rho"] <= LO
    c3 = all(x >= 0.75 for x in pc["recovery_f"].values())
    refuted = mm["clip"]["null"] or any(x <= 0.25 for x in pc["recovery_f"].values())
    v["conditions"] = {"1_minmax_clip_follows_sink": bool(c1), "2_minmax_range_follows_MA": bool(c2),
                       "3_pct_exempting_first_token_recovers": bool(c3)}
    v["class"] = ("invalid" if not res["validity"]["ok"] else "supported" if (c1 and c2 and c3)
                  else "refuted" if refuted else "partial")
    res["verdict"] = v
    with open(os.path.join(REPO, "results", "quant_mech", "_verdict.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    rnd = lambda o: json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 3))
    print(json.dumps(rnd({"validity": res["validity"], "cells": res["cells"], "verdict": v}), indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    names = ["as before", "first token\nkept in fp32", "ranges without\nfirst token", "both"]
    for ax, e in zip(axes, ESTS):
        w = 0.2
        for i, a in enumerate(MAIN):
            y = [res["cells"][e][a][c] for c in ("A", "B", "C", "E")]
            ax.bar(np.arange(4) + (i - 1.5) * w, y, w * 0.92, color=COLORS[a], label=LABELS[a])
        ax.set_xticks(range(4), names, fontsize=8)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color="#555", lw=0.6)
        ax.set_title({"minmax": "ranges from running min-max", "pct": "ranges from 99.999% percentiles"}[e],
                     fontsize=10, loc="left")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("loss increase after 8-bit quantization (nats)")
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    p = os.path.join(REPO, "figures", "quant_mech.png")
    fig.savefig(p, dpi=200)
    print("wrote", os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()
