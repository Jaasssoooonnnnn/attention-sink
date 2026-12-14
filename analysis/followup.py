"""Follow-up experiments after the midterm feedback (HYPOTHESES v1.15 / v1.16). Rules are the ones written
there before the data; nothing is tuned here.

python analysis/followup.py      # writes results/_followup_verdicts.json

  appendix E   explicit fp32 softmax vs the fused (SDPA) softmax in all 8 cells of the stability grid
               (groups explicit_fp32_grid + the 8e-3/warmup-200 cell of explicit_fix, against stability)
  appendix F   do the no-warmup gaps hold at 5B tokens (group stability_long)
  H1-F2        final loss of the four arms where softmax stops learning (group stability_fail)
A section whose group is incomplete is reported as {"incomplete": n_rows}.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stability_posthoc as SP                                      # noqa: E402
from common import REPO, arm_of, load_rows, load_curve, step_series, soft_diverged  # noqa: E402

LRS, WUS = SP.LRS, SP.WUS


def flags_ok(rows, **want):
    return all(all(bool(r["config"]["model"].get(k)) == v for k, v in want.items()) for r in rows)


def lr_ok(group, rows):
    """Logged peak LR equals the configured one (the schedule ran as configured)."""
    for r in rows:
        _, _, _, lr = step_series(load_curve(group, r["name"]))
        if len(lr) and abs(float(np.nanmax(lr)) - r["config"]["train"]["lr"]) > 1e-6 * r["config"]["train"]["lr"] + 1e-9:
            return False
    return True


def cell_stats(c):
    f = SP.seeds(c, "final")
    return {"mean": float(np.mean(f)), "sd": float(np.std(f, ddof=1)), "n_div": int(sum(SP.seeds(c, "div"))),
            "spikes": int(sum(SP.seeds(c, "spikes"))), "n": len(f)}


def appendix_e():
    rows = load_rows("explicit_fp32_grid")
    if len(rows) < 21:
        return {"incomplete": len(rows)}
    main, grid, fix, wu0 = (SP.collect(g) for g in ("stability", "explicit_fp32_grid", "explicit_fix", "explicit_fix_wu0"))
    arm = "softmax-expl-f32"
    out = {"n_rows": len(rows), "hardware": {},
           "invalid": {"flags_true": flags_ok(rows, force_explicit=True, explicit_fp32_scores=True),
                       "all_ok": all(r.get("status") == "ok" for r in rows), "lr_schedule_ok": lr_ok("explicit_fp32_grid", rows)},
           "cells": {}}
    for r in rows:
        g = (r.get("env") or {}).get("gpu")
        out["hardware"][g] = out["hardware"].get(g, 0) + 1
    n_diff, n_div, any_cell_div = 0, 0, False
    for wu in WUS:
        for lr in LRS:
            e = (fix if (lr, wu) == (8e-3, 200) else grid)[(arm, lr, wu)]
            s = main[("softmax", lr, wu)]
            c = SP.compare(SP.seeds(e, "final"), SP.seeds(s, "final"), SP.FLOOR)   # delta = explicit - fused
            rec = {"explicit_f32": cell_stats(e), "fused": cell_stats(s), "explicit_minus_fused": c}
            n_diff += c["rule_h"] == "different"
            n_div += rec["explicit_f32"]["n_div"]
            any_cell_div = any_cell_div or rec["explicit_f32"]["n_div"] >= 2
            out["cells"][f"lr{lr:g}_wu{wu}"] = rec
    out["n_cells_different"], out["n_div_explicit"] = int(n_diff), int(n_div)
    out["class"] = ("equivalent" if n_diff == 0 and n_div == 0
                    else "not equivalent" if n_diff >= 2 or any_cell_div else "undetermined")
    # Written rule: unless "equivalent", appendix B is judged again with explicit fp32 softmax as the control.
    # Computed in every case so both controls can be shown side by side.
    n_lower, hi_lower, cells = 0, False, {}
    for lr in LRS:
        f, e = wu0[("softpick-f32", lr, 0)], grid[(arm, lr, 0)]
        c = SP.compare(SP.seeds(f, "final"), SP.seeds(e, "final"), SP.FLOOR)        # softpick-f32 - explicit softmax
        lower = c["delta"] < 0 and c["rule_h"] == "different"
        n_lower += lower
        hi_lower = hi_lower or (lower and lr in (4e-3, 8e-3))
        cells[f"lr{lr:g}_wu0"] = c
    out["appendix_B_with_explicit_control"] = {
        "cells": cells, "n_cells_lower_than_softmax": int(n_lower),
        "class": "sink-free is more robust" if n_lower >= 3 and hi_lower else "not supported by this control alone"}
    return out


def appendix_f():
    G = "stability_long"
    rows = load_rows(G)
    if len(rows) < 12:
        return {"incomplete": len(rows)}
    arms = ["softmax", "vscale", "gated", "softpick-f32"]
    g = SP.collect(G)
    out = {"n_rows": len(rows), "hardware": {},
           "invalid": {"all_ok": all(r.get("status") == "ok" for r in rows), "lr_schedule_ok": lr_ok(G, rows),
                       "softpick_fp32": flags_ok([r for r in rows if r["config"]["model"]["attn"] == "softpick"],
                                                 explicit_fp32_scores=True)}}
    for r in rows:
        k = (r.get("env") or {}).get("gpu")
        out["hardware"][k] = out["hardware"].get(k, 0) + 1
    cell = {a: g[(a, 4e-3, 0)] for a in arms}
    out["arms"] = {a: cell_stats(cell[a]) | {"per_seed": [float(x) for x in SP.seeds(cell[a], "final")]} for a in arms}
    out["invalid"]["softmax_diverged_lt_2"] = out["arms"]["softmax"]["n_div"] < 2
    out["vs_softmax"] = {a: SP.compare(SP.seeds(cell[a], "final"), SP.seeds(cell["softmax"], "final"), SP.FLOOR)
                         for a in arms[1:]}
    # gap along training: val loss at the eval step nearest to 20..100% of the run, 3-seed means
    ev = {}
    for r in rows:
        cur = load_curve(G, r["name"])
        ev.setdefault(arm_of(r["config"]), {})[r["config"]["seed"]] = {e["step"]: e["val_loss"] for e in cur["eval"]}
    steps = rows[0]["config"]["train"]["steps"]
    traj = {}
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        common = set.intersection(*[set(d) for a in arms for d in ev[a].values()])
        st = min(common, key=lambda s: abs(s - frac * steps))
        m = {a: float(np.mean([ev[a][s][st] for s in sorted(ev[a])])) for a in arms}
        traj[f"{int(frac * 100)}%"] = {"step": int(st), "softmax": m["softmax"],
                                       "minus_softmax": {a: m[a] - m["softmax"] for a in arms[1:]}}
    out["trajectory"] = traj

    def state(a):
        c = out["vs_softmax"][a]
        return "lower" if c["delta"] < 0 and c["rule_h"] == "different" else c["rule_h"]
    sg, sp = state("gated"), state("softpick-f32")
    out["class"] = ("gap holds" if sg == sp == "lower" else "gap gone" if sg == sp == "consistent"
                    else "mechanism-specific" if {sg, sp} == {"lower", "consistent"} else "undetermined")
    out["vscale"] = state("vscale")
    return out


def h1_f2():
    G = "stability_fail"
    rows = load_rows(G)
    if len(rows) < 48:
        return {"incomplete": len(rows)}
    arms = ["softmax", "vscale", "gated", "softpick-f32"]
    g = SP.collect(G)
    out = {"n_rows": len(rows), "hardware": {},
           "invalid": {"all_ok": all(r.get("status") in ("ok", "diverged", "blowup") for r in rows), "lr_schedule_ok": lr_ok(G, rows),
                       "softpick_fp32": flags_ok([r for r in rows if r["config"]["model"]["attn"] == "softpick"],
                                                 explicit_fp32_scores=True)},
           "status": {}, "cells": {}}
    for r in rows:
        k = (r.get("env") or {}).get("gpu")
        out["hardware"][k] = out["hardware"].get(k, 0) + 1
        out["status"][r.get("status")] = out["status"].get(r.get("status"), 0) + 1
    tally = {a: {"lower": 0, "higher": 0, "consistent": 0, "undetermined": 0} for a in arms[1:]}
    n_not_failing = 0
    for wu in WUS:
        for lr in (16e-3, 32e-3):
            cell = {a: g[(a, lr, wu)] for a in arms}
            rec = {"arms": {a: cell_stats(cell[a]) | {"n_below_4p2": int(sum(x < 4.2 for x in SP.seeds(cell[a], "final")))}
                            for a in arms}, "vs_softmax": {}}
            n_not_failing += rec["arms"]["softmax"]["mean"] < 4.22
            for a in arms[1:]:
                c = SP.compare(SP.seeds(cell[a], "final"), SP.seeds(cell["softmax"], "final"), SP.FLOOR)
                st = ("lower" if c["delta"] < 0 else "higher") if c["rule_h"] == "different" else c["rule_h"]
                tally[a][st] += 1
                rec["vs_softmax"][a] = c | {"state": st}
            out["cells"][f"lr{lr:g}_wu{wu}"] = rec
    out["tally"] = tally
    out["invalid"]["softmax_in_failing_regime"] = n_not_failing < 2
    G_, P_, V_ = tally["gated"], tally["softpick-f32"], tally["vscale"]
    worse = [a for a in arms[1:] if tally[a]["higher"] >= 3]
    if G_["lower"] >= 3 and P_["lower"] >= 3:
        sub = ("mediated by MA" if V_["lower"] >= 3 else "direct effect of the sink" if V_["consistent"] >= 3
               else "partial or undetermined")
        cls = f"sink-free arms learn better here ({sub})"
    elif (G_["lower"] >= 3 and P_["lower"] <= 1) or (P_["lower"] >= 3 and G_["lower"] <= 1):
        cls = "mechanism-specific"
    elif all(tally[a]["consistent"] >= 3 for a in arms[1:]):
        cls = "all four fail alike"
    else:
        cls = "undetermined"
    out["class"], out["worse_than_softmax"] = cls, worse
    # LR sensitivity (Wortsman et al. 2024): mean over LR of min(final, init) - best final, per arm and warmup.
    main, fix, wu0 = SP.collect("stability"), SP.collect("explicit_fix"), SP.collect("explicit_fix_wu0")
    init = float(np.log(50304))
    sens = {}
    for wu in WUS:
        for a in arms:
            vals, src = [], []
            for lr in LRS + [16e-3, 32e-3]:
                if lr >= 16e-3:
                    c, s = g[(a, lr, wu)], "stability_fail"
                elif a != "softpick-f32":
                    c, s = main[(a, lr, wu)], "stability"
                elif ("softpick-f32", lr, wu) in wu0:
                    c, s = wu0[("softpick-f32", lr, wu)], "explicit_fix_wu0"
                elif ("softpick-f32", lr, wu) in fix:
                    c, s = fix[("softpick-f32", lr, wu)], "explicit_fix"
                else:
                    c, s = main[("softpick", lr, wu)], "stability (bf16 path)"
                vals.append(min(float(np.mean(SP.seeds(c, "final"))), init))
                src.append(s)
            sens[f"{a}_wu{wu}"] = {"lr_sensitivity": float(np.mean(vals) - min(vals)), "final_by_lr": vals, "source": src}
    out["lr_sensitivity"] = sens
    return out


def main():
    out = {"appendix_E": appendix_e(), "appendix_F": appendix_f(), "H1_F2": h1_f2()}
    p = os.path.join(REPO, "results", "_followup_verdicts.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, "->", v.get("class", v))
    print("wrote", os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()
