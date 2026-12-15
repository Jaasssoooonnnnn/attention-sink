"""Readers for results/<group>/<name>.json (one row) and .jsonl (curve)."""
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["softmax", "vscale", "gated", "softpick", "gated-const"]
COLORS = {"softmax": "#1f4e79", "vscale": "#7fa7d1", "gated": "#c0504d", "softpick": "#e3a33b",
          "gated-frozen": "#9a9a9a", "gated-const": "#9a9a9a", "gated-head": "#7b3f3d"}
LABELS = {"softmax": "softmax (sink+MA)", "vscale": "V-scale (sink, no MA)", "gated": "gated (neither)",
          "softpick": "softpick (neither)", "gated-frozen": "gated, frozen gate",
          "gated-const": "gated, input-independent gate", "gated-head": "gated, scalar gate per head"}


def arm_of(cfg):
    m = cfg["model"]
    gm = m.get("gate_mode", "learned")
    a = m["attn"] + (f"-{gm}" if m["attn"] == "gated" and gm != "learned" else "")
    a += "-gate" if m.get("out_gate") else ""
    return (a + ("-qk" if m.get("qk_norm") else "") + ("-expl" if m.get("force_explicit") else "")
            + ("-f32" if m.get("explicit_fp32_scores") else ""))


def load_rows(group):
    rows = []
    for p in sorted(glob.glob(os.path.join(REPO, "results", group, "*.json"))):
        if os.path.basename(p).startswith("_"):   # analysis outputs, not run rows
            continue
        with open(p) as f:
            line = f.readline()
        if not line.strip():
            continue
        r = json.loads(line)
        r["_path"] = p
        rows.append(r)
    return rows


def check_hardware(rows, group):
    """GPU models seen in a group, for troubleshooting only (not reported per model; HYPOTHESES §H)."""
    models = {}
    for r in rows:
        g = (r.get("env") or {}).get("gpu")
        if g:
            models[g] = models.get(g, 0) + 1
    return models


def load_curve(group, name):
    p = os.path.join(REPO, "results", group, name + ".jsonl")
    out = {"train": [], "eval": [], "diag": []}
    if not os.path.exists(p):
        return out
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(r.get("kind", "other"), []).append(r)
    # de-duplicate by step (a resumed run may re-emit the boundary record); keep the last
    for k in ("eval", "diag"):
        d = {}
        for r in out[k]:
            d[r["step"]] = r
        out[k] = [d[s] for s in sorted(d)]
    return out


def step_series(curve):
    """Per-step arrays (step, loss, gnorm, lr) reconstructed from train blocks."""
    steps, loss, gn, lr = [], [], [], []
    seen = set()
    for b in curve["train"]:
        for i in range(b["n"]):
            s = b["step"] + i
            if s in seen:
                continue
            seen.add(s)
            steps.append(s); loss.append(b["loss"][i]); gn.append(b["gnorm"][i]); lr.append(b["lr"][i])
    o = np.argsort(steps)
    return (np.array(steps)[o], np.array(loss, dtype=float)[o], np.array(gn, dtype=float)[o],
            np.array(lr, dtype=float)[o])


def spike_events(loss, start, thresh=0.25, win=50):
    """Steps (after `start`) where loss exceeds the median of the previous `win` steps by `thresh`;
    consecutive spike steps form one event. PROTOCOL.md §4.1."""
    ev, prev = 0, False
    for t in range(max(start, win), len(loss)):
        ref = np.median(loss[t - win:t])
        sp = np.isfinite(loss[t]) and loss[t] - ref > thresh
        if sp and not prev:
            ev += 1
        prev = sp
    return ev


def soft_diverged(loss, start, rise=1.0, hold=100):
    """EMA(0.9) loss exceeds its running minimum by `rise` nats for `hold` consecutive steps."""
    ema, mn, run = None, np.inf, 0
    for t, x in enumerate(loss):
        if not np.isfinite(x):
            return True
        ema = x if ema is None else 0.9 * ema + 0.1 * x
        if t < start:
            continue
        mn = min(mn, ema)
        run = run + 1 if ema - mn > rise else 0
        if run >= hold:
            return True
    return False


def ma_layers(diag, thr_abs=100.0, thr_ratio=1000.0):
    """Number of layers l < L meeting the 2402.17762 MA criterion (HYPOTHESES v1.2)."""
    pl = diag["per_layer"]
    ab, ra = pl["ma_absmax"][:-1] or pl["ma_absmax"], pl["ma_ratio"][:-1] or pl["ma_ratio"]
    return int(sum(1 for a, r in zip(ab, ra) if a > thr_abs and r > thr_ratio))


def savefig(fig, name):
    os.makedirs(os.path.join(REPO, "figures"), exist_ok=True)
    p = os.path.join(REPO, "figures", name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print("wrote", os.path.relpath(p, REPO))
