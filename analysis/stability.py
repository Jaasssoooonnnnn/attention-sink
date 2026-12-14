"""H1 stability analysis + per-arm LR choice for the function sweep (PROTOCOL §4.1-4.2).

python analysis/stability.py
Writes figures/stability_*.png, results/stability/_summary.json, results/stability/_lr_choice.json.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (REPO, COLORS, LABELS, arm_of, load_rows, load_curve, step_series, spike_events,  # noqa: E402
                    soft_diverged, ma_layers, check_hardware, savefig)

GROUP = "stability"
ARMS = ["softmax", "vscale", "gated", "softpick"]


def main():
    rows = load_rows(GROUP)
    hw = check_hardware(rows, GROUP)
    cells = defaultdict(list)
    design = defaultdict(list)   # H1 invalidity (b): D1/D2 at M scale, lr=1e-3, warmup=200 (HYPOTHESES v1.2)
    for r in rows:
        c = r["config"]
        cur = load_curve(GROUP, r["name"])
        st, loss, gn, lr = step_series(cur)
        if c["train"]["lr"] == 1e-3 and c["train"]["warmup"] == 200 and cur["diag"] and not r["diverged"]:
            d = cur["diag"][-1]
            design[arm_of(c)].append({"sink03": d["sink_rate_0.3"], "ma_layers": ma_layers(d),
                                      "ma_absmax_max": d["ma_absmax_max"], "rgs_median": d.get("rgs_median")})
        wu = c["train"]["warmup"]
        hard = bool(r["diverged"])
        soft = soft_diverged(loss, start=max(wu, 1))
        rec = {"name": r["name"], "seed": c["seed"], "hard": hard, "soft": soft, "div": hard or soft,
               "spikes": {t: spike_events(loss, start=max(wu, 50), thresh=t) for t in (0.1, 0.25, 0.5)},
               "final_val": r["final_val_loss"] if not hard else None,
               "clip_frac": r["clipped_steps"] / max(1, r["steps_done"]),
               "gnorm_max": float(np.nanmax(gn)) if len(gn) else None,
               # schedule check: logged lr must match the configured schedule
               "lr_peak_logged": float(np.nanmax(lr)) if len(lr) else None}
        cells[(arm_of(c), c["train"]["lr"], wu)].append(rec)

    summary = {}
    for (arm, lr, wu), rs in sorted(cells.items()):
        fv = [x["final_val"] for x in rs if x["final_val"] is not None]
        summary[f"{arm}|{lr:g}|{wu}"] = {
            "n": len(rs), "n_div": sum(x["div"] for x in rs), "n_hard": sum(x["hard"] for x in rs),
            "spikes_0.25": [x["spikes"][0.25] for x in rs],
            "final_val_mean": float(np.mean(fv)) if fv else None, "final_val_sd": float(np.std(fv, ddof=1)) if len(fv) > 1 else None,
            "lr_peak_logged": [x["lr_peak_logged"] for x in rs]}
    D = {a: sum(v["n_div"] for k, v in summary.items() if k.startswith(a + "|")) for a in ARMS}
    dm = {a: {k: float(np.mean([x[k] for x in v if x[k] is not None])) for k in v[0]} for a, v in design.items() if v}
    checks = {}
    if {"softmax", "softpick", "vscale"} <= set(dm):
        S, P, V = dm["softmax"], dm["softpick"], dm["vscale"]
        checks["D1_softpick_neither"] = bool(P["sink03"] <= 0.05 and P["ma_layers"] == 0
                                             and P["ma_absmax_max"] <= S["ma_absmax_max"] / 3)
        checks["D2_vscale_separates"] = bool(V["sink03"] >= 0.5 * S["sink03"] and V["ma_layers"] == 0
                                             and V["ma_absmax_max"] <= 0.5 * S["ma_absmax_max"]
                                             and V["rgs_median"] < S["rgs_median"])
        checks["softmax_has_MA"] = bool(S["ma_layers"] >= 1)
    out = {"cells": summary, "divergences_per_arm_of_24": D, "gpu": hw,
           "design_check_M_lr1e-3_wu200": {"metrics_seed_mean": dm, "checks": checks},
           "n_rows": len(rows), "expected_rows": 96}
    json.dump(out, open(os.path.join(REPO, "results", GROUP, "_summary.json"), "w"), indent=1)

    # LR choice rule (HYPOTHESES §0.7 / PROTOCOL §4.2): warmup=200 row, lowest 3-seed mean final val loss
    choice = {}
    for a in ARMS:
        cand = [(v["final_val_mean"], float(k.split("|")[1])) for k, v in summary.items()
                if k.startswith(a + "|") and k.endswith("|200") and v["final_val_mean"] is not None and v["n_div"] == 0]
        if cand:
            best = min(cand)
            choice[a] = {"lr": best[1], "val": best[0], "at_grid_edge_low": best[1] == min(c[1] for c in cand)}
    choice["gated-const"] = choice.get("gated")   # control uses gated's LR (HYPOTHESES v1.3 §C)
    json.dump(choice, open(os.path.join(REPO, "results", GROUP, "_lr_choice.json"), "w"), indent=1)
    print(json.dumps({"divergences": D, "design_check": checks, "lr_choice": choice}, indent=1))

    # figure: final val loss vs LR, both warmups; diverged cells marked
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for j, wu in enumerate((200, 0)):
        for a in ARMS:
            xs, ys, es, dx = [], [], [], []
            for k, v in summary.items():
                arm, lr, w = k.split("|")
                if arm != a or int(w) != wu:
                    continue
                if v["final_val_mean"] is not None and v["n_div"] < v["n"]:
                    xs.append(float(lr)); ys.append(v["final_val_mean"]); es.append(v["final_val_sd"] or 0)
                if v["n_div"]:
                    dx.append((float(lr), v["n_div"]))
            o = np.argsort(xs)
            ax[j].errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(es)[o], color=COLORS[a], label=LABELS[a],
                           marker="o", capsize=3)
            for lr, n in dx:
                ax[j].annotate(f"✕{n}", (lr, ax[j].get_ylim()[1] if ys else 4), color=COLORS[a], fontsize=8)
        ax[j].set_xscale("log", base=2)
        ax[j].set_xticks([1e-3, 2e-3, 4e-3, 8e-3], ["1e-3", "2e-3", "4e-3", "8e-3"])
        ax[j].minorticks_off()
        ax[j].set_title(f"final val loss vs peak LR (warmup={wu})")
        ax[j].set_xlabel("peak LR")
        ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=8, frameon=False)
    ax[2].bar(range(len(ARMS)), [D[a] for a in ARMS], color=[COLORS[a] for a in ARMS])
    ax[2].set_xticks(range(len(ARMS)), [a for a in ARMS])
    ax[2].set_title("divergent runs out of 24 (H1 primary)")
    savefig(fig, "stability_overview.png")


if __name__ == "__main__":
    main()
