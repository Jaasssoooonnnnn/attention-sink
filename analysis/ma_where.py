"""Where the massive activations outside the first token sit (HYPOTHESES appendix D3; descriptive).
Reads results/ma_where/*.json.

  python analysis/ma_where.py     # writes results/ma_where/_summary.json and figures/ma_where.png

Top row: per layer, max|h| of the first token, of the document-boundary token (EOT, median over its
occurrences) and of an ordinary position (median over positions >= 1). Bottom row: attention each of
them receives as a key in the next layer (mean over heads and later queries).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, LABELS, load_rows
from quant import MAIN, arm

SER = (("first token", "#1f4e79", "o"), ("document boundary (EOT)", "#c0504d", "s"), ("ordinary position", "#8a8a8a", "^"))


def main():
    by = {arm(r): r for r in load_rows("ma_where")}
    summ = {}
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey="row")
    for j, a in enumerate(MAIN):
        Ls = by[a]["layers"]
        mid = Ls[1:11]
        act = [[L["bos_tokmax"] for L in Ls], [L["eot"]["tokmax_median"] for L in Ls], [L["median"] for L in Ls]]
        rcv = [[L["recv_next"]["bos"] for L in Ls[:-1]], [L["eot"]["recv_next_median"] for L in Ls[:-1]],
               [L["recv_next"]["rest_mean"] for L in Ls[:-1]]]
        rng = lambda xs: [float(min(xs)), float(max(xs))]
        summ[a] = {
            "n_eot": by[a]["n_eot"], "n_seq": by[a]["n_seq"],
            "n_out_by_layer": [L["n_out"] for L in Ls],
            "out_token_types": sorted({t["str"] for L in Ls if "out" in L for t in L["out"]["tokens"]}),
            "out_frac_is_eot": [L["out"]["frac_is_eot"] for L in Ls if "out" in L],
            "eot_frac_outlier_by_layer": [L["eot"]["frac_outlier"] for L in Ls],
            "eot_is_layer_max_L1_10": [bool(abs(L["eot"]["tokmax_max"] - L["quantiles"]["100"]) < 1e-3) for L in mid],
            "mid": {"bos_tokmax": rng([L["bos_tokmax"] for L in mid]), "eot_tokmax_median": rng([L["eot"]["tokmax_median"] for L in mid]),
                    "rest_median": rng([L["median"] for L in mid]),
                    "eot_over_median": rng([L["eot"]["tokmax_median"] / L["median"] for L in mid]),
                    "eot_over_bos": rng([L["eot"]["tokmax_median"] / L["bos_tokmax"] for L in mid]),
                    "eot_cos0": rng([L["eot"]["cos0_median"] for L in mid]), "rest_cos0": rng([L["cos0_median_rest"] for L in mid]),
                    "after_eot_over_median": rng([L["after_eot"]["tokmax_median"] / L["median"] for L in mid]),
                    "recv_bos": rng(rcv[0][1:]), "recv_eot": rng(rcv[1][1:]), "recv_rest": rng(rcv[2][1:])},
            "bos_top_dims_L5": Ls[5]["bos_top_dims"][:3],
            "out_argdim_L2": Ls[2]["out"]["argdim_top"] if "out" in Ls[2] else None,
        }
        for k, (name, col, mk) in enumerate(SER):
            axes[0, j].plot(range(len(Ls)), act[k], color=col, marker=mk, ms=4, lw=1.6, label=name)
            axes[1, j].plot(range(1, len(Ls)), rcv[k], color=col, marker=mk, ms=4, lw=1.6)
        axes[0, j].set_title(LABELS[a], fontsize=10, loc="left")
        axes[1, j].set_xlabel("layer")
        axes[1, j].set_xticks(range(0, len(Ls), 2))
        for ax in axes[:, j]:
            ax.set_yscale("log")
            ax.grid(axis="y", color="#e6e5e0", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("largest |activation| at the position")
    axes[1, 0].set_ylabel("attention received as a key")
    axes[0, 3].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    p = os.path.join(REPO, "figures", "ma_where.png")
    fig.savefig(p, dpi=200)
    with open(os.path.join(REPO, "results", "ma_where", "_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    rnd = lambda o: json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 3))
    print(json.dumps(rnd(summ), indent=1))
    print("wrote", os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()
