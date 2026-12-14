"""Pre-registered verdicts for H2-H4, §C and §L (HYPOTHESES §0 rules), from result rows.

python analysis/verdicts.py      # writes results/function/_verdicts.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import ttest_ind

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, arm_of, load_rows, load_curve, ma_layers  # noqa: E402
import function as F  # noqa: E402

FLOOR = {"loss": 0.01, "ratio": 0.05}


def compare(x, y, kind):
    """§0: 'different' / 'consistent' / 'undetermined' for arm x vs reference y (per-seed lists)."""
    x, y = np.array(x, float), np.array(y, float)
    d = x.mean() - y.mean()
    sd = np.sqrt((x.std(ddof=1) ** 2 + y.std(ddof=1) ** 2) / 2)
    p = float(ttest_ind(x, y, equal_var=False).pvalue)
    if abs(d) > 2 * sd and p < 0.05 and abs(d) > FLOOR[kind]:
        v = "different"
    elif abs(d) < sd or abs(d) < FLOOR[kind]:
        v = "consistent"
    else:
        v = "undetermined"
    return {"delta": float(d), "pooled_sd": float(sd), "p": p, "verdict": v}


def tuned(rows):
    choice = json.load(open(os.path.join(REPO, "results", "stability", "_lr_choice.json")))
    def ok(r):
        a = arm_of(r["config"]); c = choice["gated" if a.startswith("gated") else a]
        return abs(r["config"]["train"]["lr"] - c["lr"]) < 1e-12 or r["config"]["group"] == "scale_L"
    return [r for r in rows if ok(r)]


def per_seed(group):
    rows = tuned(load_rows(group))
    m = defaultdict(lambda: defaultdict(dict))   # metric -> arm -> seed -> value
    for r in rows:
        c = r["config"]; a = arm_of(c); s = c["seed"]
        if F.is_probe(c):
            ps = F.probe_stats(load_curve(group, r["name"]))
            m["H2_auc"][a][s] = ps["auc"]; m["H2_code_start"][a][s] = ps["code_start"]
            m["H2_code_drop"][a][s] = ps["code_start"] - ps["code_end"]
            continue
        if c["inject"]["enabled"]:
            continue
        e = r["evals"]
        if "length" in e:
            m["H4a_2048"][a][s] = e["length"]["2048"]["rel_degradation"]
        if "kv" in e:
            g = e["kv"]["grid"]
            m["H4b_A64"][a][s] = g["k1_w64"]["delta"]; m["H4b_G64"][a][s] = g["k0_w64"]["delta"] - g["k1_w64"]["delta"]
        if "migration" in e:
            d = e["migration"]["diag"]; ab = e.get("abstain", {})
            m["sink03"][a][s] = d["sink_rate_0.3"]; m["ma_layers"][a][s] = ma_layers(d)
            m["ma_absmax"][a][s] = d["ma_absmax_max"]; m["rgs"][a][s] = d.get("rgs_median")
            m["zero_row"][a][s] = d.get("zero_row_frac_mean", 0.0)
            m["gate_mean"][a][s] = d.get("gate_mean")
            pl = d.get("per_layer", {})
            if "gate_when_bos_hi" in pl:
                hi, lo = np.array(pl["gate_when_bos_hi"], float), np.array(pl["gate_when_bos_lo"], float)
                okk = np.isfinite(hi) & np.isfinite(lo)
                m["gate_lower_frac"][a][s] = float((hi[okk] < lo[okk]).mean()) if okk.any() else None
            for k in ("meanize_bos", "meanize_gate", "meanize_rowmass"):
                if k in ab:
                    m["abl_" + k][a][s] = ab[k]
            m["delim_sink"][a][s] = max(d.get(f"sink_rate_0.3_{n}", 0) for n in ("eos", "newline", "period", "comma"))
            m["rest_sink"][a][s] = d.get("sink_rate_0.3_rest", 0)
    return m


def vals(m, k, a):
    return [m[k][a][s] for s in sorted(m[k][a])]


def main():
    m = per_seed("function")
    out = {}
    S = "softmax"
    # H2 primary
    out["H2"] = {"invalid_a_softmax_drop": float(np.mean(vals(m, "H2_code_drop", S))),
                 "invalid_b_start_spread": float(max(np.mean(vals(m, "H2_code_start", a)) for a in m["H2_code_start"])
                                                 - min(np.mean(vals(m, "H2_code_start", a)) for a in m["H2_code_start"])),
                 **{a: compare(vals(m, "H2_auc", a), vals(m, "H2_auc", S), "loss") for a in ("gated", "softpick", "vscale", "gated-const")}}
    out["H4a"] = {a: compare(vals(m, "H4a_2048", a), vals(m, "H4a_2048", S), "ratio") for a in ("gated", "softpick", "vscale", "gated-const")}
    out["H4a"]["gated-const_vs_gated"] = compare(vals(m, "H4a_2048", "gated-const"), vals(m, "H4a_2048", "gated"), "ratio")
    out["H4b"] = {a: compare(vals(m, "H4b_A64", a), vals(m, "H4b_A64", S), "loss") for a in ("gated", "softpick", "vscale", "gated-const")}
    out["H4b"]["gated-const_vs_gated"] = compare(vals(m, "H4b_A64", "gated-const"), vals(m, "H4b_A64", "gated"), "loss")
    # H3 per seed (3/3 rule)
    ref = {s: m["abl_meanize_bos"][S][s] for s in m["abl_meanize_bos"][S]}
    h3 = {"softmax_meanize_bos": ref}
    h3["gated"] = {s: {"r": m["abl_meanize_gate"]["gated"][s] / ref[s], "gate_mean": m["gate_mean"]["gated"][s],
                       "gate_lower_frac": m["gate_lower_frac"]["gated"][s]} for s in ref}
    h3["softpick"] = {s: {"r": m["abl_meanize_rowmass"]["softpick"][s] / ref[s], "zero_row": m["zero_row"]["softpick"][s],
                          "delim_sink": m["delim_sink"]["softpick"][s], "rest_sink": m["rest_sink"]["softpick"][s]} for s in ref}
    h3["gated_supports"] = [v["r"] >= 0.3 and v["gate_mean"] < 0.3 and v["gate_lower_frac"] >= 2 / 3 for v in h3["gated"].values()]
    h3["softpick_supports"] = [v["r"] >= 0.3 and (v["zero_row"] > 0.1 or v["delim_sink"] >= 0.05 or v["rest_sink"] >= 0.05)
                               for v in h3["softpick"].values()]
    out["H3"] = h3
    # design checks at M after 5B tokens (function-sweep end)
    mean = lambda k, a: float(np.mean([v for v in vals(m, k, a) if v is not None]))
    out["design_M_5B"] = {a: {k: mean(k, a) for k in ("sink03", "ma_layers", "ma_absmax", "rgs")} for a in m["sink03"]}
    dm = out["design_M_5B"]
    out["design_M_5B"]["D1"] = dm["softpick"]["sink03"] <= 0.05 and dm["softpick"]["ma_layers"] == 0 and dm["softpick"]["ma_absmax"] <= dm[S]["ma_absmax"] / 3
    out["design_M_5B"]["D2"] = (dm["vscale"]["sink03"] >= 0.5 * dm[S]["sink03"] and dm["vscale"]["ma_layers"] == 0
                                and dm["vscale"]["ma_absmax"] <= 0.5 * dm[S]["ma_absmax"] and dm["vscale"]["rgs"] < dm[S]["rgs"])
    out["design_M_5B"]["C1"] = dm["gated-const"]["sink03"] >= 0.5 * dm[S]["sink03"]
    # §L: 300M, 1 seed, signs vs softmax compared with M
    L = per_seed("scale_L")
    sl = {}
    for k in ("H4a_2048", "H4b_A64", "sink03", "ma_layers", "ma_absmax", "rgs"):
        if S not in L[k]:
            continue
        sl[k] = {}
        for a in ("gated", "softpick", "vscale"):
            if a in L[k] and a in m[k]:
                dl = L[k][a][0] - L[k][S][0]; dmm = float(np.mean(vals(m, k, a)) - np.mean(vals(m, k, S)))
                sl[k][a] = {"L_delta": dl, "M_delta": dmm, "same_sign": bool(np.sign(dl) == np.sign(dmm))}
    for k in ("abl_meanize_bos", "abl_meanize_gate", "abl_meanize_rowmass"):
        sl[k] = {a: v[0] for a, v in L[k].items()}
    sl["final_val"] = {arm_of(r["config"]): r["final_val_loss"] for r in load_rows("scale_L")}
    sl["diverged"] = {arm_of(r["config"]): bool(r["diverged"]) for r in load_rows("scale_L")}
    out["scale_L"] = sl
    json.dump(out, open(os.path.join(REPO, "results", "function", "_verdicts.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
