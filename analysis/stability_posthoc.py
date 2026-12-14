"""Post-hoc: HYPOTHESES §0 decision rule applied to the stability grid's per-cell final val loss and
to loss-spike counts. Does not replace the pre-registered H1 verdict (primary metric: divergence count).

python analysis/stability_posthoc.py      # writes results/stability/_posthoc_verdicts.json

Two rules are reported side by side:
  rule_h : HYPOTHESES §0 (gap > 2 pooled SD, Welch p < 0.05, above the floor; consistent if < 1 SD or below floor)
  rule_p : proposal (gap > 2 pooled SD and above the floor; same if < 1 SD) -- no Welch test, no floor shortcut
"""
import json
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import ttest_ind, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, arm_of, load_rows, load_curve, step_series, spike_events, soft_diverged  # noqa: E402

ARMS = ["softmax", "vscale", "gated", "softpick"]
LRS = [1e-3, 2e-3, 4e-3, 8e-3]
WUS = [200, 0]
FLOOR = 0.01   # nats


def compare(x, y, floor):
    x, y = np.array(x, float), np.array(y, float)
    d = float(x.mean() - y.mean())
    sd = float(np.sqrt((x.std(ddof=1) ** 2 + y.std(ddof=1) ** 2) / 2))
    p = float(ttest_ind(x, y, equal_var=False).pvalue) if sd > 0 else (0.0 if d else 1.0)
    big = abs(d) > 2 * sd and abs(d) > floor
    rule_h = "different" if big and p < 0.05 else ("consistent" if abs(d) < sd or abs(d) < floor else "undetermined")
    rule_p = "different" if big else ("same" if abs(d) < sd else "undetermined")
    return {"delta": d, "pooled_sd": sd, "p": p, "rule_h": rule_h, "rule_p": rule_p}


def collect(group):
    """(arm, lr, warmup) -> seed -> {final, val@1500, spikes, div}."""
    out = defaultdict(dict)
    for r in load_rows(group):
        c = r["config"]
        cur = load_curve(group, r["name"])
        _, loss, _, _ = step_series(cur)
        wu = c["train"]["warmup"]
        ev = {e["step"]: e["val_loss"] for e in cur["eval"]}
        steps = c["train"]["steps"]
        out[(arm_of(c), c["train"]["lr"], wu)][c["seed"]] = {
            "final": r["final_val_loss"], "val_75": ev.get(int(steps * 0.75)),
            "spikes": spike_events(loss, start=max(wu, 50), thresh=0.25),
            "div": bool(r["diverged"]) or soft_diverged(loss, start=max(wu, 1))}
    return out


def seeds(cell, key):
    return [cell[s][key] for s in sorted(cell)]


def main():
    g = collect("stability")
    out = {"note": "post-hoc; H1's pre-registered primary metric is the divergence count",
           "final_val": {}, "spikes": {}, "fp32_fix_cell": {}}

    # 1) per-cell final val loss, all arm pairs
    tally = defaultdict(lambda: defaultdict(int))
    for wu in WUS:
        for lr in LRS:
            cell = {a: g[(a, lr, wu)] for a in ARMS}
            rec = {"mean_sd": {a: [float(np.mean(seeds(cell[a], "final"))), float(np.std(seeds(cell[a], "final"), ddof=1))]
                               for a in ARMS},
                   "n_div": {a: int(sum(seeds(cell[a], "div"))) for a in ARMS}, "pairs": {}}
            for a, b in combinations(ARMS, 2):
                c = compare(seeds(cell[b], "final"), seeds(cell[a], "final"), FLOOR)   # delta = b - a
                # §0.5: is the gap narrowing over the last quarter of training?
                d75 = float(np.mean(seeds(cell[b], "val_75")) - np.mean(seeds(cell[a], "val_75")))
                c["delta_at_75pct"] = d75
                c["confounded_by_divergence"] = bool(rec["n_div"][a] or rec["n_div"][b])
                rec["pairs"][f"{b}-{a}"] = c
                tally[f"{b}-{a}"][c["rule_h"]] += 1
            out["final_val"][f"lr{lr:g}_wu{wu}"] = rec
    out["final_val_tally_rule_h"] = {k: dict(v) for k, v in tally.items()}

    # 2) spikes: Wilcoxon signed-rank paired by (cell, seed) (H1 auxiliary metric), and §0 rule on per-seed totals
    keys = [(lr, wu, s) for wu in WUS for lr in LRS for s in (0, 1, 2)]
    sp = {a: np.array([g[(a, lr, wu)][s]["spikes"] for lr, wu, s in keys]) for a in ARMS}
    nodiv = np.array([not any(g[(a, lr, wu)][s]["div"] for a in ARMS) for lr, wu, s in keys])
    out["spikes"]["total"] = {a: int(sp[a].sum()) for a in ARMS}
    out["spikes"]["total_excl_divergent_pairs"] = {a: int(sp[a][nodiv].sum()) for a in ARMS}
    out["spikes"]["by_cell"] = {a: {f"lr{lr:g}_wu{wu}": [int(g[(a, lr, wu)][s]["spikes"]) for s in (0, 1, 2)]
                                    for wu in WUS for lr in LRS} for a in ARMS}
    out["spikes"]["pairs"] = {}
    for a, b in combinations(ARMS, 2):
        rec = {}
        for tag, m in (("all24", np.ones(len(keys), bool)), ("excl_divergent", nodiv)):
            d = (sp[b] - sp[a])[m]
            nz = int((d != 0).sum())
            rec[tag] = {"n_pairs": int(m.sum()), "n_nonzero": nz, "sum_diff": int(d.sum()),
                        "wilcoxon_p": float(wilcoxon(d).pvalue) if nz else 1.0}
        tot = lambda arm: [int(sum(g[(arm, lr, wu)][s]["spikes"] for lr in LRS for wu in WUS)) for s in (0, 1, 2)]
        rec["seed_totals"] = {a: tot(a), b: tot(b)}
        rec["rule_on_seed_totals"] = compare(tot(b), tot(a), 0.0)
        out["spikes"]["pairs"][f"{b}-{a}"] = rec

    # 3) the cell where the explicit path diverged (lr 8e-3, warmup 200), after the fp32-logit fix
    f = collect("explicit_fix")
    cell = {a: g[(a, 8e-3, 200)] for a in ("softmax", "vscale", "gated")}
    cell.update({a: f[(a, 8e-3, 200)] for a in ("softmax-expl-f32", "softpick-f32")})
    out["fp32_fix_cell"]["mean_sd"] = {a: [float(np.mean(seeds(v, "final"))), float(np.std(seeds(v, "final"), ddof=1))]
                                       for a, v in cell.items()}
    out["fp32_fix_cell"]["spikes"] = {a: seeds(v, "spikes") for a, v in cell.items()}
    out["fp32_fix_cell"]["pairs"] = {f"{b}-{a}": compare(seeds(cell[b], "final"), seeds(cell[a], "final"), FLOOR)
                                     for a, b in (("softmax-expl-f32", "softpick-f32"), ("softmax", "softmax-expl-f32"),
                                                  ("softmax", "softpick-f32"), ("vscale", "softpick-f32"),
                                                  ("gated", "softpick-f32"), ("softmax", "gated"), ("softmax", "vscale"))}

    # 4) softpick against softmax run through the same explicit implementation (both with bf16 logits)
    e = collect("stability_explicit")
    out["explicit_like_for_like"] = {}
    for wu in WUS:
        for lr in (4e-3, 8e-3):
            a, b = e[("softmax-expl", lr, wu)], g[("softpick", lr, wu)]
            c = compare(seeds(b, "final"), seeds(a, "final"), FLOOR)   # delta = softpick - explicit softmax
            c["mean"] = {"softmax-expl": float(np.mean(seeds(a, "final"))), "softpick": float(np.mean(seeds(b, "final")))}
            c["n_div"] = {"softmax-expl": int(sum(seeds(a, "div"))), "softpick": int(sum(seeds(b, "div")))}
            out["explicit_like_for_like"][f"lr{lr:g}_wu{wu}"] = c

    json.dump(out, open(os.path.join(REPO, "results", "stability", "_posthoc_verdicts.json"), "w"), indent=1)

    # console summary
    short = {"different": "DIFF", "consistent": "same", "undetermined": "und.", "same": "same"}
    print("final val loss per cell: mean (sd) | delta vs softmax [rule_h/rule_p, p, delta@75%]")
    for k, rec in out["final_val"].items():
        print(f"\n{k}   n_div={rec['n_div']}")
        print("   " + "  ".join(f"{a} {m:.3f}({s:.3f})" for a, (m, s) in rec["mean_sd"].items()))
        for pk, c in rec["pairs"].items():
            print(f"   {pk:17s} d={c['delta']:+.3f} sd={c['pooled_sd']:.3f} p={c['p']:.3f} "
                  f"{short[c['rule_h']]}/{short[c['rule_p']]}  d@75%={c['delta_at_75pct']:+.3f}"
                  + ("  [divergent cell]" if c["confounded_by_divergence"] else ""))
    print("\ntally (rule_h):", json.dumps(out["final_val_tally_rule_h"]))
    print("\nspikes total:", out["spikes"]["total"], " excl. divergent pairs:", out["spikes"]["total_excl_divergent_pairs"])
    for pk, r in out["spikes"]["pairs"].items():
        c = r["rule_on_seed_totals"]
        print(f"   {pk:17s} all24: nz={r['all24']['n_nonzero']} sum={r['all24']['sum_diff']:+d} p={r['all24']['wilcoxon_p']:.3f} | "
              f"excl.div: nz={r['excl_divergent']['n_nonzero']} sum={r['excl_divergent']['sum_diff']:+d} "
              f"p={r['excl_divergent']['wilcoxon_p']:.3f} | seed totals {r['seed_totals']} {short[c['rule_h']]}/{short[c['rule_p']]}")
    print("\nfp32-fix cell (lr 8e-3, warmup 200):")
    print("   " + "  ".join(f"{a} {m:.3f}({s:.3f})" for a, (m, s) in out["fp32_fix_cell"]["mean_sd"].items()))
    print("   spikes:", out["fp32_fix_cell"]["spikes"])
    for pk, c in out["fp32_fix_cell"]["pairs"].items():
        print(f"   {pk:32s} d={c['delta']:+.3f} sd={c['pooled_sd']:.3f} p={c['p']:.3f} {short[c['rule_h']]}/{short[c['rule_p']]}")
    print("\nsoftpick - explicit softmax (same implementation, bf16 logits):")
    for k, c in out["explicit_like_for_like"].items():
        print(f"   {k:14s} d={c['delta']:+.3f} sd={c['pooled_sd']:.3f} p={c['p']:.3f} {short[c['rule_h']]}/{short[c['rule_p']]}  n_div={c['n_div']}")


if __name__ == "__main__":
    main()
