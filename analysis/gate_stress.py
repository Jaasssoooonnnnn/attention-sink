"""HYPOTHESES appendix G: the scalar-gate and constant-gate controls in the four stress cells.

  python analysis/gate_stress.py  ->  results/stability_gate/_verdict.json

Primary metric: final val loss at 1.05B tokens, per cell against the existing softmax runs of the same
cell (results/stability for warmup 0, results/stability_fail for warmup 200), HYPOTHESES §0 rule.
Descriptive: the same comparison against gated, clipped steps, and the gradient norm by parameter group
(the group_gnorm field, which only the new runs have).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stability_posthoc as SP                                      # noqa: E402
from common import REPO, arm_of, load_curve, load_rows, step_series  # noqa: E402

G = "stability_gate"
CELLS = [(0, 4e-3, "stability"), (0, 8e-3, "stability"), (200, 16e-3, "stability_fail"), (200, 32e-3, "stability_fail")]
NEW = ["gated-head", "gated-const"]
TOK = 512 * 1024 / 1e9
WINDOWS = [(100, 300), (300, 600), (600, 1000), (1000, 1600), (1600, 2000)]
GROUPS = ["embed", "head", "ln_f", "b0_attn", "b0_mlp", "b0_gate"]


def stats(cell):
    f = SP.seeds(cell, "final")
    return {"mean": float(np.mean(f)), "sd": float(np.std(f, ddof=1)), "n": len(f), "seeds": [float(x) for x in f],
            "n_div": int(sum(SP.seeds(cell, "div"))), "spikes": int(sum(SP.seeds(cell, "spikes")))}


def main():
    rows = load_rows(G)
    new = SP.collect(G)
    ref = {g: SP.collect(g) for g in ("stability", "stability_fail")}
    lr_ok = True
    for r in rows:
        _, _, _, lr = step_series(load_curve(G, r["name"]))
        lr_ok &= bool(len(lr)) and abs(float(np.nanmax(lr)) - r["config"]["train"]["lr"]) <= 1e-6 * r["config"]["train"]["lr"] + 1e-9
    out = {"n_rows": len(rows),
           "valid": {"n_rows_24": len(rows) == 24, "all_ok": all(r.get("status") == "ok" for r in rows),
                     "all_steps_done": all(r["steps_done"] == r["config"]["train"]["steps"] for r in rows),
                     "lr_schedule_ok": lr_ok,
                     "gate_mode_ok": all(arm_of(r["config"]) in NEW for r in rows),
                     "one_commit": sorted({(r["env"]["git"], r["env"]["git_dirty"]) for r in rows})},
           "hardware": {}, "cells": {}}
    for r in rows:
        out["hardware"][r["env"]["gpu"]] = out["hardware"].get(r["env"]["gpu"], 0) + 1
    tally = {a: {"lower": 0, "higher": 0, "consistent": 0, "undetermined": 0} for a in NEW}
    for wu, lr, rg in CELLS:
        cell = {"softmax": ref[rg][("softmax", lr, wu)], "gated": ref[rg][("gated", lr, wu)]}
        cell.update({a: new[(a, lr, wu)] for a in NEW})
        rec = {"reference_group": rg, "arms": {a: stats(c) for a, c in cell.items()}, "vs_softmax": {}, "vs_gated": {}}
        for a in NEW:
            c = SP.compare(SP.seeds(cell[a], "final"), SP.seeds(cell["softmax"], "final"), SP.FLOOR)
            st = ("lower" if c["delta"] < 0 else "higher") if c["rule_h"] == "different" else c["rule_h"]
            tally[a][st] += 1
            rec["vs_softmax"][a] = c | {"state": st}
            rec["vs_gated"][a] = SP.compare(SP.seeds(cell[a], "final"), SP.seeds(cell["gated"], "final"), SP.FLOOR)
        out["cells"][f"wu{wu}_lr{lr:g}"] = rec
    out["tally_vs_softmax"] = tally

    def robust(a):
        t = tally[a]
        if t["lower"] >= 3:
            return "robust"
        if t["consistent"] + t["higher"] >= 3:
            return "not robust"
        return "undetermined"
    v = {a: robust(a) for a in NEW}
    if v["gated-const"] == "robust":
        reading = "a learnable per-dimension scale on the output is enough"
    elif v["gated-head"] == "robust" and v["gated-const"] == "not robust":
        reading = "a query-dependent gate is needed; one scalar per head is enough"
    elif v["gated-head"] == "not robust" and v["gated-const"] == "not robust":
        reading = "a per-dimension query-dependent gate is needed"
    else:
        reading = "undetermined"
    out["verdict"] = v | {"reading": reading}

    # descriptive: clipped steps and gradient norm by parameter group (median per window, mean over seeds)
    desc = {}
    for r in rows:
        c = r["config"]
        key = f"{arm_of(c)}_wu{c['train']['warmup']}_lr{c['train']['lr']:g}"
        acc = [[] for _ in WINDOWS]
        for e in load_curve(G, r["name"])["train"]:
            if "group_gnorm" not in e:
                continue
            g = e["group_gnorm"]
            for i, (lo, hi) in enumerate(WINDOWS):
                if lo <= e["step"] < hi:
                    acc[i].append([g.get(k, np.nan) for k in GROUPS] + [e["gnorm"][-1]])
        d = desc.setdefault(key, {"clipped": [], "med": []})
        d["clipped"].append(r["clipped_steps"])
        d["med"].append([np.median(np.array(a), axis=0) for a in acc])
    out["gradient"] = {"windows_btok": [[round(lo * TOK, 2), round(hi * TOK, 2)] for lo, hi in WINDOWS], "groups": GROUPS + ["total"], "runs": {}}
    for key, d in sorted(desc.items()):
        m = np.mean(np.array(d["med"]), axis=0)
        out["gradient"]["runs"][key] = {"clipped_steps": d["clipped"],
                                        "median": {k: [None if np.isnan(x) else round(float(x), 3) for x in m[:, j]]
                                                   for j, k in enumerate(GROUPS + ["total"])}}
    with open(os.path.join(REPO, "results", G, "_verdict.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("valid:", out["valid"], "| hardware:", out["hardware"])
    for k, rec in out["cells"].items():
        print(f"\n{k}  (reference: {rec['reference_group']})")
        for a, s in rec["arms"].items():
            extra = ""
            if a in NEW:
                c, cg = rec["vs_softmax"][a], rec["vs_gated"][a]
                extra = (f"   vs softmax {c['delta']:+.2f} (p={c['p']:.3f}) {c['state']:12s} | vs gated {cg['delta']:+.2f} "
                         f"(p={cg['p']:.3f}) {cg['rule_h']}")
            print(f"  {a:12s} {s['mean']:.2f} ± {s['sd']:.2f}  seeds {[round(x, 2) for x in s['seeds']]}  div {s['n_div']}{extra}")
    print("\ntally vs softmax:", tally)
    print("verdict:", out["verdict"])
    print("\ngradient norm, median per window (B tokens):", out["gradient"]["windows_btok"])
    for key, d in out["gradient"]["runs"].items():
        print(f"  {key}  clipped {d['clipped_steps']} of 2000")
        for k in ("total", "embed", "head", "b0_attn", "b0_mlp", "b0_gate"):
            print(f"     {k:8s}", d["median"][k])


if __name__ == "__main__":
    main()
