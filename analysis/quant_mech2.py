"""Quantization with the document-boundary tokens exempt (HYPOTHESES appendix D4). Reads
results/quant_mech2/*.json and, for the validity check, results/quant_mech/*.json.

  python analysis/quant_mech2.py     # writes results/quant_mech2/_verdict.json and figures/quant_mech2.png

Cells, all W8A8; "sink tokens" are position 0 and every EOT position:
  E  ranges without the first token, first token in fp32          (appendix D2's cell E)
  F  ranges without sink tokens,     sink tokens in fp32
  G  ranges without sink tokens,     only the first token in fp32 (EOT is clipped)
g = (D_softmax(E) - D_softmax(F)) / (D_softmax(E) - free(E)), min-max.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, COLORS, LABELS, load_rows
from quant import MAIN, arm

CELLS = ["E", "G", "F"]
ESTS = ("minmax", "pct")


def main():
    by = {}
    for r in load_rows("quant_mech2"):
        by.setdefault(arm(r), []).append(r)
    old = {r["name"]: r for r in load_rows("quant_mech")}
    D = lambda r, c, e: r["variants"][f"{c}/{e}"]["delta"]
    worst = max(abs(D(r, "E", e) - old[r["name"]]["variants"][f"E/{e}"]["delta"]) for rs in by.values() for r in rs for e in ESTS)
    res = {"n_rows": sum(len(v) for v in by.values()), "validity": {"max_abs_diff_E_vs_appendix_D2": worst, "ok": bool(worst <= 0.01)},
           "n_eot": by["softmax"][0]["n_eot"], "cells": {}, "verdict": {}}
    for e in ESTS:
        res["cells"][e] = {a: {c: D(by[a][0], c, e) for c in CELLS} for a in MAIN}
        res["cells"][e]["gated-head"] = [{c: D(r, c, e) for c in CELLS} for r in by.get("gated-head", [])]
        cl = res["cells"][e]
        free_E = 0.5 * (cl["gated"]["E"] + cl["softpick"]["E"])
        g = (cl["softmax"]["E"] - cl["softmax"]["F"]) / (cl["softmax"]["E"] - free_E)
        res["verdict"][e] = {"free_E": free_E, "g_softmax": g,
                             "clip_eot_cost_G_minus_F": {a: cl[a]["G"] - cl[a]["F"] for a in MAIN},
                             "range_eot_cost_E_minus_G": {a: cl[a]["E"] - cl[a]["G"] for a in MAIN}}
    g = res["verdict"]["minmax"]["g_softmax"]
    res["verdict"]["class"] = ("invalid" if not res["validity"]["ok"] else "supported" if g >= 0.75
                               else "refuted" if g <= 0.25 else "partial")
    res["resid_mid_absmax"] = {a: {k: [x[k] for x in by[a][0]["resid"][1:11]] for k in ("absmax0", "absmax_rest", "absmax_nosink")}
                               for a in MAIN}
    with open(os.path.join(REPO, "results", "quant_mech2", "_verdict.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    rnd = lambda o: json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 3))
    print(json.dumps(rnd({k: res[k] for k in ("validity", "n_eot", "cells", "verdict")}), indent=1))
    print({a: [round(max(v["absmax_rest"])), round(max(v["absmax_nosink"]))] for a, v in res["resid_mid_absmax"].items()})

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    names = ["first token\nexempt", "+ boundary tokens\nout of the ranges", "+ boundary tokens\nexempt too"]
    for ax, e in zip(axes, ESTS):
        w = 0.2
        for i, a in enumerate(MAIN):
            ax.bar(np.arange(3) + (i - 1.5) * w, [res["cells"][e][a][c] for c in CELLS], w * 0.92, color=COLORS[a], label=LABELS[a])
        ax.set_xticks(range(3), names, fontsize=8)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color="#555", lw=0.6)
        ax.set_title({"minmax": "ranges from running min-max", "pct": "ranges from 99.999% percentiles"}[e], fontsize=10, loc="left")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("loss increase after 8-bit quantization (nats)")
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    p = os.path.join(REPO, "figures", "quant_mech2.png")
    fig.savefig(p, dpi=200)
    print("wrote", os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()
