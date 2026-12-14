"""H2 (plasticity), H3 (migration), H4 (length, KV) summaries from function/ and migration/ rows.

python analysis/function.py
Writes results/function/_summary.json and figures/function_*.png.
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
from common import REPO, COLORS, LABELS, arm_of, load_rows, load_curve, ma_layers, check_hardware, savefig  # noqa: E402

ARMS = ["softmax", "vscale", "gated", "softpick", "gated-const"]


def ms(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return (float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else None, len(x)) if x else (None, None, 0)


def eval_at(curve, step, key):
    for r in curve["eval"]:
        if r["step"] == step:
            return r.get(key)
    return None


def is_probe(cfg):
    return bool(cfg["inject"]["enabled"] and cfg["inject"]["ratio"] >= 1.0 and (cfg.get("init_from") or {}).get("reset_step"))


def probe_stats(curve):
    """H2 primary (HYPOTHESES v1.3): AUC = step-weighted mean code val loss over the probe (trapezoid,
    from step 0 = the parent's step-8640 weights), plus start/end code loss and general-loss rise."""
    ev = [r for r in curve["eval"] if r.get("aux_val_loss") is not None]
    if len(ev) < 2:
        return None
    st = np.array([r["step"] for r in ev], float)
    lc = np.array([r["aux_val_loss"] for r in ev], float)
    lg = np.array([r["val_loss"] for r in ev], float)
    trap = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trap(lc, st) / (st[-1] - st[0]))
    return {"auc": auc, "code_start": float(lc[0]), "code_end": float(lc[-1]), "rel_auc": float(lc[0] - auc),
            "gen_rise": float(lg[-1] - lg[0]), "steps": st.tolist(), "code": lc.tolist()}


def main():
    rows = load_rows("function")
    hw = check_hardware(rows, "function")
    mains = {r["name"]: r for r in rows if not r["config"]["inject"]["enabled"]}
    # HYPOTHESES v1.4 §0.7: primary analyses use only runs at each arm's tuned LR; provisional
    # LR-1e-3 runs of arms tuned to another LR are reported separately (LR sensitivity)
    cp = os.path.join(REPO, "results", "stability", "_lr_choice.json")
    choice = json.load(open(cp)) if os.path.exists(cp) else None
    def tuned(r):
        if choice is None:
            return True
        a = arm_of(r["config"])
        c = choice.get("gated" if a.startswith("gated") else a)
        return c is not None and abs(r["config"]["train"]["lr"] - c["lr"]) < 1e-12
    if choice is None:
        print("WARNING: no results/stability/_lr_choice.json; using all main runs (provisional LR)")
    sens = {n: r for n, r in mains.items() if not tuned(r)}
    mains = {n: r for n, r in mains.items() if tuned(r)}
    probes = [r for r in rows if is_probe(r["config"])]
    branches = [r for r in rows if r["config"]["inject"]["enabled"] and not is_probe(r["config"])]
    # primary metrics per HYPOTHESES v1.2: H4a at 2048, H4b absolute dL(k=1, w=64), H2 baseline parent@9600
    out = {"H2": defaultdict(lambda: defaultdict(list)), "H2_probe": defaultdict(lambda: defaultdict(list)), "H4a": defaultdict(list), "H4a_4096": defaultdict(list),
           "H4b": defaultdict(list), "H4b_best": defaultdict(list), "H4b_G": defaultdict(list),
           "H3": defaultdict(lambda: defaultdict(list)), "final_val": defaultdict(list)}

    for r in mains.values():
        a = arm_of(r["config"])
        out["final_val"][a].append(r["final_val_loss"])
        ln = r["evals"].get("length", {})
        if ln:
            out["H4a"][a].append(ln["2048"]["rel_degradation"] if "2048" in ln else None)
            out["H4a_4096"][a].append(ln["4096"]["rel_degradation"] if "4096" in ln else None)
        kv = r["evals"].get("kv", {})
        if kv:
            g = kv["grid"]
            out["H4b"][a].append(g["k1_w64"]["delta"])
            out["H4b_best"][a].append(min(g["k0_w64"]["delta"], g["k1_w64"]["delta"]))
            out["H4b_G"][a].append(g["k0_w64"]["delta"] - g["k1_w64"]["delta"])

    probe_curves = defaultdict(list)
    for r in probes:
        a = arm_of(r["config"])
        ps = probe_stats(load_curve("function", r["name"]))
        if ps is None:
            continue
        probe_curves[a].append((ps["steps"], ps["code"]))
        for k in ("auc", "rel_auc", "code_start", "code_end", "gen_rise"):
            out["H2_probe"][a][k].append(ps[k])
        out["H2_probe"][a]["diverged"].append(bool(r["diverged"]))

    for b in branches:   # H2 secondary: last-10% injection
        a = arm_of(b["config"])
        pname = b["config"]["init_from"]["parent"]
        p = mains.get(pname)
        if p is None:
            continue
        step0 = b["config"]["init_from"]["step"]
        pc = load_curve("function", pname)
        bc = load_curve("function", b["name"])
        L_new0 = eval_at(pc, step0, "aux_val_loss")
        L_newP = p.get("final_aux_val_loss")          # parent at the same final step (9600)
        out["H2"][a]["dL_new"].append(None if L_newP is None else L_newP - b["final_aux_val_loss"])
        out["H2"][a]["dL_new_from_branch_point"].append(None if L_new0 is None else L_new0 - b["final_aux_val_loss"])
        out["H2"][a]["dL_gen"].append(b["final_val_loss"] - p["final_val_loss"])
        out["H2"][a]["parent_gen_at_branch"].append(eval_at(pc, step0, "val_loss"))

    # H3 inputs: in-job migration diagnostics of the main runs (current protocol), or rows from a
    # separate checkpoint evaluation (results/migration/) if one was run
    mig = [{"cfg": r["config"], "evals": r["evals"], "diag": r["evals"]["migration"]["diag"]}
           for r in mains.values() if "migration" in r["evals"]]
    mig += [{"cfg": r["run_config"], "evals": r["evals"], "diag": r["diag"]} for r in load_rows("migration")]
    for r in mig:
        a = arm_of(r["cfg"])
        ab = r["evals"].get("abstain", {})
        for k, v in ab.items():
            if k != "base":
                out["H3"][a]["abstain_" + k].append(v)
        dg = r["diag"]
        for k in ("gate_mean", "zero_row_frac_mean", "sink_rate_0.3", "sink_rate_0.3_rest", "sink_rate_0.3_eos",
                  "sink_rate_0.3_newline", "sink_rate_0.3_period", "fattn_mean", "rgs_median", "ma_absmax_max", "ma_tok0_norm_ratio_max"):
            if k in dg:
                out["H3"][a][k].append(dg[k])
        if "per_layer" in dg and "ma_absmax" in dg["per_layer"]:
            out["H3"][a]["ma_layers"].append(ma_layers(dg))
        pl = dg.get("per_layer", {})
        if "gate_when_bos_hi" in pl:
            hi, lo = np.array(pl["gate_when_bos_hi"], float), np.array(pl["gate_when_bos_lo"], float)
            ok = np.isfinite(hi) & np.isfinite(lo)
            out["H3"][a]["frac_layers_gate_lower_when_bos_hi"].append(float((hi[ok] < lo[ok]).mean()) if ok.any() else None)

    sens_val = defaultdict(list)
    for r in sens.values():
        sens_val[arm_of(r["config"])].append(r["final_val_loss"])
    summ = {"gpu": hw, "final_val": {a: ms(v) for a, v in out["final_val"].items()},
            "lr_sensitivity_provisional_runs_final_val": {a: ms(v) for a, v in sens_val.items()},
            "H4a_rel_degradation_2048": {a: ms(v) for a, v in out["H4a"].items()},
            "H4a_rel_degradation_4096": {a: ms(v) for a, v in out["H4a_4096"].items()},
            "H4b_dL_k1_w64": {a: ms(v) for a, v in out["H4b"].items()},
            "H4b_best_dL_w64": {a: ms(v) for a, v in out["H4b_best"].items()},
            "H4b_G_w64": {a: ms(v) for a, v in out["H4b_G"].items()},
            "H2_probe_primary": {a: {k: ms(v) for k, v in d.items()} for a, d in out["H2_probe"].items()},
            "H2_inject_secondary": {a: {k: ms(v) for k, v in d.items()} for a, d in out["H2"].items()},
            "H3": {a: {k: ms(v) for k, v in d.items()} for a, d in out["H3"].items()}}
    os.makedirs(os.path.join(REPO, "results", "function"), exist_ok=True)
    json.dump(summ, open(os.path.join(REPO, "results", "function", "_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))

    panels = [("H2 probe: code-loss AUC (lower = faster)", {a: out["H2_probe"][a]["auc"] for a in out["H2_probe"]}),
              ("H2 secondary: injection new-domain drop", {a: out["H2"][a]["dL_new"] for a in out["H2"]}),
              ("H4a relative degradation at 2048", out["H4a"]),
              ("H4b loss rise, BOS + 64 recent tokens", out["H4b"])]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    for i, (title, d) in enumerate(panels):
        arms = [a for a in ARMS if a in d and d[a]]
        for j, a in enumerate(arms):
            vals = [v for v in d[a] if v is not None]
            ax[i].bar(j, np.mean(vals) if vals else 0, color=COLORS[a], alpha=0.8)
            ax[i].scatter([j] * len(vals), vals, color="k", s=10, zorder=3)
        ax[i].set_xticks(range(len(arms)), arms, rotation=20)
        ax[i].set_title(title, fontsize=10)
        ax[i].grid(alpha=0.3, axis="y")
    savefig(fig, "function_overview.png")

    if probe_curves:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for a in ARMS:
            for i, (st, lc) in enumerate(probe_curves.get(a, [])):
                ax.plot(np.array(st) * 512 * 1024 / 1e9, lc, color=COLORS[a], lw=1.4, alpha=0.8,
                        label=LABELS[a] if i == 0 else None)
        ax.set_xlabel("code tokens in probe (B)")
        ax.set_ylabel("code val loss")
        ax.set_title("H2 probe: constant LR, reset optimizer, 100% code", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        savefig(fig, "function_h2_probe.png")


if __name__ == "__main__":
    main()
