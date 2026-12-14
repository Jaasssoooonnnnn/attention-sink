"""H1-Q (QK-norm) and H1-P (implementation path) per HYPOTHESES v1.3.

python analysis/stability_robust.py
Compares divergence counts in the four high-pressure cells (LR {4e-3, 8e-3} x warmup {200, 0} x 3
seeds = 12 runs per arm) with the same cells of the main stability grid.
Writes results/stability_qknorm/_summary.json and results/stability_explicit/_summary.json.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, arm_of, load_rows, load_curve, step_series, spike_events, soft_diverged, check_hardware  # noqa: E402

CELLS = {(4e-3, 200), (4e-3, 0), (8e-3, 200), (8e-3, 0)}


def counts(group):
    rows = load_rows(group)
    hw = check_hardware(rows, group)
    D, S, N = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in rows:
        c = r["config"]
        cell = (c["train"]["lr"], c["train"]["warmup"])
        if cell not in CELLS:
            continue
        _, loss, _, _ = step_series(load_curve(group, r["name"]))
        wu = c["train"]["warmup"]
        a = arm_of(c)
        N[a] += 1
        D[a] += int(bool(r["diverged"]) or soft_diverged(loss, start=max(wu, 1)))
        S[a] += spike_events(loss, start=max(wu, 50), thresh=0.25)
    return {a: {"n": N[a], "D": D[a], "spikes": S[a]} for a in N}, hw


def verdict_q(main, q):
    dm = main["softmax"]["D"] - main["gated"]["D"]
    dq = q["softmax-qk"]["D"] - q["gated-qk"]["D"]
    if abs(dm) < 3:
        return "descriptive only (main grid: softmax and gated agree in these cells)"
    if abs(dq) >= 3 and (dq > 0) == (dm > 0):
        return "difference robust to QK-norm"
    if abs(dq) <= 1:
        return "QK-norm removes the difference"
    return "undetermined"


def verdict_p(main, p):
    d = abs(p["softmax-expl"]["D"] - main["softmax"]["D"])
    return "path confound excluded" if d <= 1 else ("softpick difference may come from the numerical path" if d >= 3 else "undetermined")


def main():
    m, mhw = counts("stability")
    for group, key, fn in (("stability_qknorm", "H1-Q", verdict_q), ("stability_explicit", "H1-P", verdict_p)):
        rows = load_rows(group)
        if not rows:
            continue
        x, hw = counts(group)
        complete = sum(v["n"] for v in x.values()) == (24 if key == "H1-Q" else 12)
        out = {"main_grid_same_cells": m, key: x, "gpu": hw, "complete": complete,
               "verdict": fn(m, x) if complete else "incomplete"}
        json.dump(out, open(os.path.join(REPO, "results", group, "_summary.json"), "w"), indent=1)
        print(key, json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
