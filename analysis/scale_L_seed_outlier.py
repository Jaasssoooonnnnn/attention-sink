"""Why does one 300M softmax seed depend on its sink ~50x more than the other two?

Reads only results/ (scale_L and function groups). Writes results/scale_L/_seed_outlier.json and
figures/scale_L_seed_outlier.png. All numbers in the write-up come from the JSON.

Quantities (definitions in PROTOCOL.md §3, §4.6, §4.7):
  cost_meanize   evals.abstain.meanize_bos       (delta nats, explicit attention path)
  cost_redirect  evals.abstain.redirect_bos      (delta nats, explicit attention path)
  G(w)           kv k0_w - k1_w                  (delta nats; evicting BOS vs keeping it, SDPA path)
  explicit_offset  migration diag_loss (64 seqs, explicit path, no ablation) - abstain base (128 seqs, SDPA)
                   a per-run constant if the explicit path itself is healthy
  bos_bcast[l,h] fattn[l,h] * v-norm ratio[l,h]: mean BOS attention mass per query times |v_BOS| / mean |v_t|
                 (t >= 4), i.e. the BOS value's share of a head's output in units of a typical value norm.
                 V-scale uses veff_norm_ratio (value after the V-scale), others vnorm_ratio (identical there).
  ma_writer      argmax over layers l < L-1 of mlp_out_tok0[l]: the block whose MLP writes the massive
                 activation onto token 0.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, COLORS, LABELS, arm_of, load_rows, load_curve, step_series, spike_events, savefig  # noqa: E402

OUT = os.path.join(REPO, "results", "scale_L", "_seed_outlier.json")
WINDOWS = (32, 64, 128, 256)


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, p + k + "."))
        else:
            o[p + k] = v
    return o


def ph_arrays(r):
    ph = r["evals"]["migration"]["diag_per_head"]
    vkey = "veff_norm_ratio" if r["config"]["model"]["attn"] == "vscale" else "vnorm_ratio"
    return {k: np.array(ph[k], dtype=float) for k in ("alpha1", "fattn", "entropy", vkey)} | {"v": np.array(ph[vkey], dtype=float)}


def bcast(F, V):
    P = F * V
    l, h = np.unravel_index(int(np.nanargmax(P)), P.shape)
    return P, int(l), int(h)


def writer(pl):
    m = np.array(pl["mlp_out_tok0"], dtype=float)
    return int(np.argmax(m[:-2] if len(m) > 2 else m))


def run_summary(r):
    e = r["evals"]
    ab, kv = e["abstain"], e["kv"]["grid"]
    mig = e["migration"]["diag"]
    pl = mig["per_layer"]
    a = ph_arrays(r)
    P, l, h = bcast(a["fattn"], a["v"])
    wl = writer(pl)
    absmax, rest = np.array(pl["ma_absmax"]), np.array(pl["ma_rest_absmax"])
    return {
        "name": r["name"], "arm": arm_of(r["config"]), "seed": r["config"]["seed"],
        "lr": r["config"]["train"]["lr"],
        "final_val_loss": r["final_val_loss"], "final_aux_val_loss": r["final_aux_val_loss"],
        "cost_meanize": ab["meanize_bos"], "cost_redirect": ab["redirect_bos"],
        "abstain_base": ab["base"],
        "explicit_offset": mig["diag_loss"] - ab["base"],
        "G": {w: kv[f"k0_w{w}"]["delta"] - kv[f"k1_w{w}"]["delta"] for w in WINDOWS},
        "kv_keepbos_w64": kv["k1_w64"]["delta"], "kv_nobos_w64": kv["k0_w64"]["delta"],
        "len_rel_2048": e["length"]["2048"]["rel_degradation"],
        "len_rel_8192": e["length"]["8192"]["rel_degradation"],
        "sink_rate_0.3": mig["sink_rate_0.3"], "fattn_mean": mig["fattn_mean"],
        "entropy_mean": mig["entropy_mean"], "sink_rate_0.3_eos": mig["sink_rate_0.3_eos"],
        "ma_absmax_max": mig["ma_absmax_max"], "ma_tok0_norm_ratio_max": mig["ma_tok0_norm_ratio_max"],
        "rgs_median": mig.get("rgs_median"),
        "ma_writer_layer": wl, "mlp_out_tok0_L0_3": [float(x) for x in pl["mlp_out_tok0"][:4]],
        "ma_rest_over_bos_at_writer": float(rest[wl] / absmax[wl]),
        "ma_rest_over_bos_mid_median": float(np.median(rest[:-1] / absmax[:-1])),
        "bos_bcast_max": float(P[l, h]), "bos_bcast_argmax": [l, h],
        "bos_bcast_argmax_head": {"alpha1": float(a["alpha1"][l, h]), "fattn": float(a["fattn"][l, h]),
                                  "v_ratio": float(a["v"][l, h]), "entropy": float(a["entropy"][l, h])},
        "bos_bcast_layer0_sum": float(P[0].sum()),
        "n_nonfinite_per_head": int(sum((~np.isfinite(x)).sum() for x in a.values())),
    }


def trajectory(r):
    cu = load_curve(r["group"], r["name"])
    vkey = "veff_norm_ratio" if r["config"]["model"]["attn"] == "vscale" else "vnorm_ratio"
    out = []
    for d in cu["diag"]:
        ph = d["per_head"]
        F, V, A = (np.array(ph[k], dtype=float) for k in ("fattn", vkey, "alpha1"))
        P0 = F[0] * V[0]
        h = int(np.argmax(P0))
        out.append({"step": d["step"], "diag_loss": d["diag_loss"], "sink_rate_0.3": d["sink_rate_0.3"],
                    "ma_absmax_max": d["ma_absmax_max"], "ma_writer_layer": writer(d["per_layer"]),
                    "mlp_out_tok0_L0_3": [float(x) for x in d["per_layer"]["mlp_out_tok0"][:4]],
                    "L0_bcast_max": float(P0[h]), "L0_bcast_head": h, "L0_head_alpha1": float(A[0, h]),
                    "L0_head_fattn": float(F[0, h]), "L0_head_v_ratio": float(V[0, h])})
    st, lo, gn, _ = step_series(cu)
    dyn = {"loss_spike_events_after_warmup": spike_events(lo, 500), "max_gnorm_after_warmup": float(gn[500:].max()),
           "argmax_gnorm_step": int(st[500 + int(np.argmax(gn[500:]))]), "nonfinite_steps": int((~np.isfinite(lo)).sum()),
           "steps_logged": int(len(st))}
    return out, dyn


def first_step(traj, pred):
    for t in traj:
        if pred(t):
            return t["step"]
    return None


def main():
    L = {r["config"]["seed"]: r for r in load_rows("scale_L") if arm_of(r["config"]) == "softmax"}
    seeds = sorted(L)

    # --- sanity: configs, env, code version
    fc = {s: flat(L[s]["config"]) for s in seeds}
    keys = sorted(set().union(*[fc[s].keys() for s in seeds]))
    cfg_diff = {k: [fc[s].get(k) for s in seeds] for k in keys
                if len({json.dumps(fc[s].get(k)) for s in seeds}) > 1 and k not in ("name", "seed")}
    sanity = {"config_differences_other_than_name_seed": cfg_diff,
              "env": {s: L[s]["env"] for s in seeds},
              "resumed_from": {s: L[s]["resumed_from"] for s in seeds},
              "status": {s: L[s]["status"] for s in seeds},
              "steps_done": {s: L[s]["steps_done"] for s in seeds},
              "clipped_steps": {s: L[s]["clipped_steps"] for s in seeds},
              "note_git": "asink/ code differs between 76445cb (s0) and 15d4275/ab6be86 (s1, s2) only by the "
                          "default-off explicit_fp32_scores flag (commit 3767621); s1 and s2 ran on code with the "
                          "same attention/ablation semantics."}

    per_seed, traj, dyn = {}, {}, {}
    for s in seeds:
        per_seed[s] = run_summary(L[s])
        traj[s], dyn[s] = trajectory(L[s])
        sanity.setdefault("training_dynamics", {})[s] = dyn[s]

    out_seed = max(seeds, key=lambda s: per_seed[s]["cost_meanize"])
    others = [s for s in seeds if s != out_seed]

    # --- cross-run table: every softmax-type-attention run with in-job migration + abstain rows
    cross = []
    for g in ("scale_L", "function"):
        for r in load_rows(g):
            arm = arm_of(r["config"])
            if arm not in ("softmax", "vscale", "gated-const"):
                continue
            if r["config"].get("inject", {}).get("enabled") or r["config"].get("init_from"):
                continue
            if "migration" not in r["evals"] or "abstain" not in r["evals"]:
                continue
            s = run_summary(r)
            s["group"] = g
            cross.append(s)
    bc = sorted(cross, key=lambda x: -x["bos_bcast_max"])
    cm = sorted(cross, key=lambda x: -x["cost_meanize"])
    ranking = {
        "n_runs": len(cross),
        "top_bos_bcast": [(x["name"], round(x["bos_bcast_max"], 3)) for x in bc[:4]],
        "top_cost_meanize": [(x["name"], round(x["cost_meanize"], 3)) for x in cm[:4]],
        "bos_bcast_outlier_over_next": bc[0]["bos_bcast_max"] / bc[1]["bos_bcast_max"],
        "cost_meanize_outlier_over_next": cm[0]["cost_meanize"] / cm[1]["cost_meanize"],
        "same_run_tops_both": bc[0]["name"] == cm[0]["name"],
        "meanize_exceeds_redirect": [x["name"] for x in cross if x["cost_meanize"] > x["cost_redirect"]],
    }

    t_out = traj[out_seed]
    timeline = {
        "outlier_first_step_writer_is_L1_and_stays": None,
        "outlier_first_step_L0_bcast_gt_0.5": first_step(t_out, lambda t: t["L0_bcast_max"] > 0.5),
        "outlier_first_step_L0_bcast_gt_1.0": first_step(t_out, lambda t: t["L0_bcast_max"] > 1.0),
        "others_max_L0_bcast_over_training": {s: max(t["L0_bcast_max"] for t in traj[s] if t["step"] >= 300)
                                              for s in others},
        "final_writer_layer": {s: per_seed[s]["ma_writer_layer"] for s in seeds},
    }
    for i, t in enumerate(t_out):
        if all(u["ma_writer_layer"] == 1 for u in t_out[i:]):
            timeline["outlier_first_step_writer_is_L1_and_stays"] = t["step"]
            break

    res = {"outlier_seed": out_seed, "other_seeds": others, "sanity": sanity, "per_seed": per_seed,
           "cross_run": cross, "ranking": ranking, "timeline": timeline,
           "trajectory": traj}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", os.path.relpath(OUT, REPO))

    # --- console summary
    keys_print = ["final_val_loss", "cost_meanize", "cost_redirect", "explicit_offset", "kv_keepbos_w64",
                  "kv_nobos_w64", "len_rel_2048", "sink_rate_0.3", "fattn_mean", "ma_absmax_max",
                  "ma_tok0_norm_ratio_max", "rgs_median", "ma_writer_layer", "ma_rest_over_bos_at_writer",
                  "bos_bcast_max", "bos_bcast_argmax", "bos_bcast_layer0_sum"]
    for k in keys_print:
        print(f"{k:28s}", "  ".join(f"s{s}={per_seed[s][k]}" if not isinstance(per_seed[s][k], float)
                                    else f"s{s}={per_seed[s][k]:.3f}" for s in seeds))
    print("G(w)", {s: {w: round(v, 3) for w, v in per_seed[s]["G"].items()} for s in seeds})
    print("head", {s: per_seed[s]["bos_bcast_argmax_head"] for s in seeds})
    print(json.dumps(ranking, indent=1))
    print(json.dumps(timeline, indent=1))

    # --- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seed_col = {out_seed: COLORS["softmax"]}
    for s, c in zip(others, ("#9a9a9a", "#c9c9c9")):
        seed_col[s] = c
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    ax = ax.ravel()
    for s in seeds:
        st = [t["step"] for t in traj[s] if t["step"] >= 300]
        ax[0].plot(st, [t["L0_bcast_max"] for t in traj[s] if t["step"] >= 300], color=seed_col[s], lw=2,
                   label=f"seed {s}  (abstention cost {per_seed[s]['cost_meanize']:.2f} nat)")
    ax[0].set_xlabel("training step")
    ax[0].set_ylabel("max over layer-0 heads of\nBOS mass x |v_BOS| / |v_typ|")
    ax[0].set_title("A layer-0 head broadcasts a large BOS value", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)

    for s in seeds:
        m = np.array(L[s]["evals"]["migration"]["diag"]["per_layer"]["mlp_out_tok0"])
        ax[1].plot(np.arange(len(m)), m, color=seed_col[s], lw=2, marker="o", ms=3, label=f"seed {s}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("layer")
    ax[1].set_ylabel("MLP output norm at BOS (final)")
    ax[1].set_title("Massive activation written in layer 1 vs layer 2", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)

    for x in cross:
        mk = "o" if x["group"] == "scale_L" else "s"
        ax[2].scatter(x["bos_bcast_max"], x["cost_meanize"], color=COLORS[x["arm"]], marker=mk, s=40,
                      edgecolor="white", linewidth=0.8, zorder=3)
    for a in ("softmax", "vscale", "gated-const"):
        ax[2].scatter([], [], color=COLORS[a], marker="o", s=40, label=LABELS[a])
    ax[2].scatter([], [], color="k", marker="o", s=30, label="300M")
    ax[2].scatter([], [], color="k", marker="s", s=30, label="85M")
    o = per_seed[out_seed]
    ax[2].annotate(f"300M softmax seed {out_seed}", (o["bos_bcast_max"], o["cost_meanize"]),
                   xytext=(-110, -6), textcoords="offset points", fontsize=8)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("max over all heads of BOS mass x |v_BOS| / |v_typ|")
    ax[2].set_ylabel("abstention cost, meanize_bos (nat)")
    ax[2].set_title(f"One run is extreme on both (n = {len(cross)} runs)", fontsize=10)
    ax[2].legend(fontsize=7, frameon=False, loc="center right")
    for s in seeds:
        ax[3].plot(WINDOWS, [per_seed[s]["G"][w] for w in WINDOWS], color=seed_col[s], lw=2, marker="o", ms=4,
                   label=f"seed {s}")
    ax[3].set_xscale("log", base=2)
    ax[3].set_xticks(WINDOWS, [str(w) for w in WINDOWS])
    ax[3].set_xlabel("sliding window w (tokens)")
    ax[3].set_ylabel("loss(no BOS, window w) - loss(BOS + window w)")
    ax[3].set_title("Evicting BOS: constant cost in seed 1, decaying in others", fontsize=10)
    ax[3].legend(fontsize=8, frameon=False)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    savefig(fig, "scale_L_seed_outlier.png")


if __name__ == "__main__":
    main()
