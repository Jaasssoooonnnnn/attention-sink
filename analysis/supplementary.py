"""Verdicts for the three v1.9 supplementary experiments, by the rules written before the runs.

  python analysis/supplementary.py     # writes results/function/_supplementary.json

  §C2          scalar per-head gate (gated-head, 3 seeds, group function)
  appendix B   softpick with fp32 logits in the four no-warmup cells (group explicit_fix_wu0)
  appendix C   per-layer effective rank (seed-0 retrains, group function_rank); descriptive
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, arm_of, load_rows, ma_layers  # noqa: E402
import stability_posthoc as SP  # noqa: E402
import verdicts as V  # noqa: E402

S = "softmax"


def mean(m, k, a):
    return float(np.mean([v for v in V.vals(m, k, a) if v is not None]))


def c2(m):
    H, G = "gated-head", "gated"
    out = {"n_seeds": len(m["sink03"][H])}
    rows = {r["config"]["seed"]: r for r in V.tuned(load_rows("function"))
            if arm_of(r["config"]) == H and not V.F.is_probe(r["config"]) and not r["config"]["inject"]["enabled"]}
    grows = {r["config"]["seed"]: r for r in V.tuned(load_rows("function"))
             if arm_of(r["config"]) == G and not V.F.is_probe(r["config"]) and not r["config"]["inject"]["enabled"]}
    srows = {r["config"]["seed"]: r for r in V.tuned(load_rows("function"))
             if arm_of(r["config"]) == S and not V.F.is_probe(r["config"]) and not r["config"]["inject"]["enabled"]}
    fv = lambda rs: [rs[s]["final_val_loss"] for s in sorted(rs)]
    out["final_val"] = {H: fv(rows), G: fv(grows), S: fv(srows)}
    out["params_non_embedding"] = {H: rows[0]["params"]["non_embedding"], S: srows[0]["params"]["non_embedding"]}
    out["invalid"] = {"any_diverged": any(bool(r["diverged"]) for r in rows.values()),
                      "val_gap_vs_gated": float(np.mean(fv(rows)) - np.mean(fv(grows))),
                      "val_gap_over_0.05": bool(np.mean(fv(rows)) - np.mean(fv(grows)) > 0.05),
                      "param_mismatch": rows[0]["params"]["non_embedding"] != srows[0]["params"]["non_embedding"]}
    # design check C2
    sink = {a: mean(m, "sink03", a) for a in (S, G, H, "gated-const")}
    out["design"] = {"sink03": sink, "ma_absmax": {a: mean(m, "ma_absmax", a) for a in (S, G, H)},
                     "removes_sink": bool(sink[H] <= 0.5 * sink[S])}
    # H3: migration to the scalar gate, per seed
    ref = m["abl_meanize_bos"][S]
    per = {}
    for s in sorted(ref):
        per[s] = {"c_head_gate": m["abl_meanize_gate"][H][s], "c_head_bos": m["abl_meanize_bos"][H].get(s),
                  "c_gated_gate": m["abl_meanize_gate"][G][s], "c_softmax_bos": ref[s],
                  "r": m["abl_meanize_gate"][H][s] / ref[s], "gate_mean": m["gate_mean"][H][s],
                  "gate_lower_frac": m["gate_lower_frac"][H][s],
                  "head_over_gated": m["abl_meanize_gate"][H][s] / m["abl_meanize_gate"][G][s]}
    out["H3_per_seed"] = per
    sup = [out["design"]["removes_sink"] and v["r"] >= 0.3 and v["gate_lower_frac"] is not None and v["gate_lower_frac"] >= 2 / 3
           for v in per.values()]
    out["H3_migration_supports"] = sup
    out["H3_migration"] = ("not applicable (keeps sink)" if not out["design"]["removes_sink"]
                           else "supported 3/3" if all(sup) else f"{sum(sup)}/3 seeds")
    ratio = float(np.mean([v["c_head_gate"] for v in per.values()]) / np.mean([v["c_gated_gate"] for v in per.values()]))
    out["H3_scalar_share"] = {"c_head_mean": float(np.mean([v["c_head_gate"] for v in per.values()])),
                              "c_gated_mean": float(np.mean([v["c_gated_gate"] for v in per.values()])),
                              "c_softmax_mean": float(np.mean(list(ref.values()))), "ratio_head_over_gated": ratio,
                              "class": "mostly scalar abstention" if ratio >= 0.5 else
                                       "mostly per-dimension selection" if ratio <= 0.25 else "both"}
    # H4a
    a_g = V.compare(V.vals(m, "H4a_2048", H), V.vals(m, "H4a_2048", G), "ratio")
    a_s = V.compare(V.vals(m, "H4a_2048", H), V.vals(m, "H4a_2048", S), "ratio")
    cls = ("scalar query-dependent gate suffices" if a_g["verdict"] == "consistent" and a_s["verdict"] == "different"
           else "needs the per-dimension gate" if a_s["verdict"] == "consistent" and a_g["verdict"] == "different"
           else "undetermined")
    out["H4a"] = {"means": {a: mean(m, "H4a_2048", a) for a in (S, G, H)}, "vs_gated": a_g, "vs_softmax": a_s, "class": cls}
    # descriptive
    out["descriptive"] = {k: {"means": {a: mean(m, k, a) for a in (S, G, H) if a in m[k]},
                              "vs_softmax": V.compare(V.vals(m, k, H), V.vals(m, k, S), "loss"),
                              "vs_gated": V.compare(V.vals(m, k, H), V.vals(m, k, G), "loss")}
                          for k in ("H2_auc", "H4b_A64")}
    out["descriptive"]["final_val"] = {"vs_softmax": V.compare(fv(rows), fv(srows), "loss"),
                                       "vs_gated": V.compare(fv(rows), fv(grows), "loss")}
    return out


def appendix_b():
    main, fix = SP.collect("stability"), SP.collect("explicit_fix_wu0")
    rows = load_rows("explicit_fix_wu0")
    out = {"n_rows": len(rows), "invalid": {"fp32_flag_all_true": all(r["config"]["model"].get("explicit_fp32_scores") for r in rows),
                                              "all_ok": all(r.get("status") == "ok" for r in rows)}, "cells": {}}
    n_lower, hi_lower, gate_specific = 0, False, True
    for lr in SP.LRS:
        f = fix[("softpick-f32", lr, 0)]
        cell = {"mean": {"softpick-f32": float(np.mean(SP.seeds(f, "final")))}, "n_div": {"softpick-f32": int(sum(SP.seeds(f, "div")))},
                "spikes": {"softpick-f32": int(sum(SP.seeds(f, "spikes")))}}
        for a in ("softmax", "vscale", "gated", "softpick"):
            c = main[(a, lr, 0)]
            cell["mean"][a] = float(np.mean(SP.seeds(c, "final")))
            cell["n_div"][a] = int(sum(SP.seeds(c, "div")))
            cell["spikes"][a] = int(sum(SP.seeds(c, "spikes")))
            cell["f32_vs_" + a] = SP.compare(SP.seeds(f, "final"), SP.seeds(c, "final"), SP.FLOOR)
        vs, vg = cell["f32_vs_softmax"], cell["f32_vs_gated"]
        lower = vs["delta"] < 0 and vs["rule_h"] == "different"
        n_lower += lower
        if lr in (4e-3, 8e-3):
            hi_lower = hi_lower or lower
            not_lower = not (vs["delta"] < 0 and vs["rule_h"] != "consistent")   # consistent or higher
            gated_below = vg["delta"] > 0 and vg["rule_h"] == "different"         # gated lower than softpick-f32
            gate_specific = gate_specific and not_lower and gated_below
        out["cells"][f"lr{lr:g}_wu0"] = cell
    out["n_cells_lower_than_softmax"] = int(n_lower)
    out["class"] = ("sink-free is more robust" if n_lower >= 3 and hi_lower
                    else "gate-specific" if gate_specific else "undetermined")
    return out


def appendix_c(m):
    out = {"arms": {}, "retrain_check": {}}
    orig = {arm_of(r["config"]): r for r in V.tuned(load_rows("function"))
            if r["config"]["seed"] == 0 and not V.F.is_probe(r["config"]) and not r["config"]["inject"]["enabled"]}
    rk = {arm_of(r["config"]): r for r in load_rows("function_rank")}
    head = [r for r in V.tuned(load_rows("function"))
            if arm_of(r["config"]) == "gated-head" and not V.F.is_probe(r["config"]) and not r["config"]["inject"]["enabled"]]
    def desc(r):
        pl = r["final_diag"]["per_layer"]
        d = {}
        for suf in ("", "_rest", "_restc"):
            e = np.array(pl["erank" + suf], float)
            d["erank" + suf] = [round(float(x), 2) for x in e]
            d["erank" + suf + "_min"] = float(e.min()); d["erank" + suf + "_argmin"] = int(e.argmin())
            d["aniso" + suf + "_max"] = float(np.max(pl["aniso" + suf]))
        return d
    for a, r in rk.items():
        out["arms"][a] = desc(r)
        dg = r["final_diag"]
        out["retrain_check"][a] = {"val_retrain": r["final_val_loss"], "val_orig": orig[a]["final_val_loss"],
                                   "val_gap": r["final_val_loss"] - orig[a]["final_val_loss"],
                                   "within_0.01": bool(abs(r["final_val_loss"] - orig[a]["final_val_loss"]) <= 0.01),
                                   "sink03": dg["sink_rate_0.3"], "ma_absmax": dg["ma_absmax_max"], "ma_layers": ma_layers(dg),
                                   "rgs": dg.get("rgs_median")}
    if head:
        hs = [desc(r) for r in sorted(head, key=lambda r: r["config"]["seed"])]
        out["arms"]["gated-head"] = {k: [h[k] for h in hs] for k in hs[0] if k.endswith("_min") or k.endswith("_max")}
    rc = out["retrain_check"]
    if all(a in rc for a in ("softmax", "vscale", "softpick")):
        out["D1"] = bool(rc["softpick"]["sink03"] <= 0.05 and rc["softpick"]["ma_layers"] == 0
                         and rc["softpick"]["ma_absmax"] <= rc[S]["ma_absmax"] / 3)
        out["D2"] = bool(rc["vscale"]["sink03"] >= 0.5 * rc[S]["sink03"] and rc["vscale"]["ma_layers"] == 0
                         and rc["vscale"]["ma_absmax"] <= 0.5 * rc[S]["ma_absmax"] and rc["vscale"]["rgs"] < rc[S]["rgs"])
        A = out["arms"]
        out["expectations"] = {
            "softmax_mid_collapse_aniso_gt_0.9": bool(A[S]["aniso_max"] > 0.9),
            "vscale_collapses_aniso_gt_0.9": bool(A["vscale"]["aniso_max"] > 0.9),
            "gated_collapses": bool(A["gated"]["aniso_max"] > 0.9), "softpick_collapses": bool(A["softpick"]["aniso_max"] > 0.9),
            "rest_erank_min": {a: A[a]["erank_rest_min"] for a in ("softmax", "vscale", "gated", "softpick")}}
    return out


def main():
    m = V.per_seed("function")
    out = {"C2": c2(m), "appendix_B": appendix_b(), "appendix_C": appendix_c(m)}
    p = os.path.join(REPO, "results", "function", "_supplementary.json")
    json.dump(out, open(p, "w"), indent=1, default=float)
    rnd = lambda o: json.loads(json.dumps(o, default=float), parse_float=lambda x: round(float(x), 4))
    print(json.dumps(rnd(out), indent=1))


if __name__ == "__main__":
    main()
