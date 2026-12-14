"""Post-training quantization (HYPOTHESES appendix D, PROTOCOL §4.10). Reads results/quant/*.json.

  python analysis/quant.py      # writes results/quant/_verdict.json and figures/quant.png

D = loss(8-bit fake-quantized) - loss(fp32). Verdict on W8A8 with the running min-max estimator,
repeated with the percentile estimator; single seed per arm, so a preliminary observation.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, COLORS, LABELS, load_rows

MAIN = ["softmax", "vscale", "gated", "softpick"]
FLOOR, LO, HI = 0.05, 0.25, 0.75


def arm(r):
    gm = r.get("gate_mode") or "learned"
    return r["attn"] + (f"-{gm}" if r["attn"] == "gated" and gm != "learned" else "")


def verdict(D, r_head):
    """D: arm -> delta for one estimator. Returns the appendix-D class."""
    free = 0.5 * (D["gated"] + D["softpick"])
    gap = D["softmax"] - free
    out = {"free": free, "gap_softmax_free": gap, "r_head": r_head}
    if gap < FLOOR or (r_head is not None and gap < 2 * r_head):
        out["class"] = "null"
        return out
    rho = (D["vscale"] - free) / gap
    out["rho"] = rho
    out["class"] = "follows_MA" if rho <= LO else "follows_sink" if rho >= HI else "partial"
    return out


def main():
    rows = load_rows("quant")
    by = {}
    for r in rows:
        by.setdefault(arm(r), []).append(r)
    missing = [a for a in MAIN if a not in by]
    if missing:
        print("missing arms:", missing)
    res = {"n_rows": len(rows), "arms": {}, "verdict": {}}
    for a, rs in sorted(by.items()):
        res["arms"][a] = [{"name": r["name"], "seed": r.get("seed"), "base_loss": r["base_loss"],
                           "mid_absmax": r["mid_absmax"],
                           "delta": {k: v["delta"] for k, v in r["variants"].items()}} for r in rs]
    head = by.get("gated-head", [])
    if not missing:
        for est in ("minmax", "pct"):
            key = f"W8A8/{est}"
            D = {a: by[a][0]["variants"][key]["delta"] for a in MAIN}
            hd = [r["variants"][key]["delta"] for r in head]
            r_head = (max(hd) - min(hd)) if len(hd) >= 2 else None
            res["verdict"][est] = {"D": D, "D_head": hd, **verdict(D, r_head)}
        c = {res["verdict"][e]["class"] for e in ("minmax", "pct")}
        res["verdict"]["robust"] = len(c) == 1
        # premise: V-scale sits in the no-massive-activation cell on these weights
        res["verdict"]["mid_absmax"] = {a: by[a][0]["mid_absmax"] for a in MAIN}
    out = os.path.join(REPO, "results", "quant", "_verdict.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["verdict"], indent=1))

    if missing:
        return
    keys = ["W8", "A8_linear", "A8_resid", "A8", "W8A8"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, est in zip(axes, ("minmax", "pct")):
        w = 0.2
        for i, a in enumerate(MAIN):
            v = by[a][0]["variants"]
            y = [v[k if k == "W8" else f"{k}/{est}"]["delta"] for k in keys]
            ax.bar(np.arange(len(keys)) + (i - 1.5) * w, y, w * 0.92, color=COLORS[a], label=LABELS[a])
        ax.set_xticks(range(len(keys)), ["weights\nonly", "linear\nin/out", "residual\nstream", "all\nactivations",
                                          "weights +\nactivations"], fontsize=8)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color="#555", lw=0.6)
        ax.set_title({"minmax": "ranges from running min-max", "pct": "ranges from 99.999% percentiles"}[est],
                     fontsize=10, loc="left")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("loss increase after 8-bit quantization (nats)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    p = os.path.join(REPO, "figures", "quant.png")
    fig.savefig(p, dpi=200)
    print("wrote", os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()
