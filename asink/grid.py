"""Expand a grid YAML into tasks.jsonl and packed task lists.

  python -m asink.grid configs/grids/stability.yaml [--out queue]

Grid YAML:
  group: stability            # must match the base config's group
  queue: stability            # optional queue/<queue>/ and job-name key (default: group)
  base: configs/stability_base.yaml
  axes: {model.attn: [...], train.lr: [...], seed: [0,1,2]}    # cartesian product
  arms: {softmax: [model.attn=softmax, train.lr=2e-3], ...}  # optional, crossed with axes
  extra: [[overrides...], ...]  # optional additional single tasks
  est_min: {softmax: 12, gated: 12, softpick: 20, vscale: 12}  # per-task minutes by arm (H200)
  pack_hours: 4
  pack_n: 2                   # optional fixed pack size (overrides pack_hours)
An arm override list may contain "@base=configs/x.yaml" to use another base config for that arm.
Axes are expanded with the first-listed axis varying slowest; list model.attn last so every pack
interleaves arms and a partially finished sweep stays balanced across arms.
"""
import argparse
import itertools
import json
import os
import re

import yaml

from .config import build_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tid(ov):
    s = "__".join(o.replace("model.", "").replace("train.", "") for o in ov)
    return re.sub(r"[^A-Za-z0-9_=-]", "p", s).replace("=", "-")


def expand(grid):
    axes = grid.get("axes", {})
    keys = list(axes)
    arms = grid.get("arms") or {"_": []}   # optional per-arm override lists, varied fastest
    combos = []
    for vals in itertools.product(*[axes[k] for k in keys]):
        for arm, arm_ov in arms.items():
            ov = [f"{k}={v}" for k, v in zip(keys, vals)] + list(arm_ov)
            if any(o.split("=", 1)[1] in ("None", "null", "TBD", "") for o in ov):
                raise SystemExit(f"unfilled value in {ov}: tune first (HYPOTHESES.md)")
            combos.append(ov)
    for ov in grid.get("extra", []) or []:
        combos.append(list(ov))
    return combos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--out", default="queue")
    a = ap.parse_args()
    grid = yaml.safe_load(open(a.grid))
    out = os.path.join(REPO, a.out, grid.get("queue", grid["group"]))   # queue dir; results still go to group
    os.makedirs(out, exist_ok=True)
    tasks, seen = [], set()
    for ov in expand(grid):
        base = grid["base"]
        bo = [o for o in ov if o.startswith("@base=")]   # per-arm base config ("@base=path")
        if bo:
            base, ov = bo[-1].split("=", 1)[1], [o for o in ov if not o.startswith("@base=")]
        cfg = build_config(os.path.join(REPO, base), ov)
        assert cfg["group"] == grid["group"], (cfg["group"], grid["group"])
        if cfg["name"] in seen:
            raise SystemExit(f"duplicate run name {cfg['name']}")
        seen.add(cfg["name"])
        est = grid.get("est_min", {})
        est = est.get(cfg["model"]["attn"], 10) if isinstance(est, dict) else est
        task_id = tid(ov) if base == grid["base"] else tid([os.path.splitext(os.path.basename(base))[0]] + ov)
        tasks.append({"id": task_id, "config": base, "overrides": ov, "name": cfg["name"], "est_min": est})
    with open(os.path.join(out, "tasks.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    # greedy packing in listed order
    # pack_n: fixed-size packs instead (e.g. 2 = a probe and the injection branch that then deletes
    # their shared branch point, run in that order in one job)
    budget = grid.get("pack_hours", 4) * 60
    n = grid.get("pack_n")
    packs, cur, cur_min = [], [], 0
    for t in tasks:
        if cur and ((n and len(cur) >= n) or (not n and cur_min + t["est_min"] > budget)):
            packs.append(cur)
            cur, cur_min = [], 0
        cur.append(t["id"])
        cur_min += t["est_min"]
    if cur:
        packs.append(cur)
    for p in glob_packs(out):
        os.remove(p)
    for i, p in enumerate(packs):
        with open(os.path.join(out, f"pack_{i:03d}.txt"), "w") as f:
            f.write("\n".join(p) + "\n")
    tot = sum(t["est_min"] for t in tasks) / 60
    print(f"{len(tasks)} tasks, {len(packs)} packs, est {tot:.1f} GPU-h -> {out}")


def glob_packs(out):
    import glob
    return glob.glob(os.path.join(out, "pack_*.txt"))


if __name__ == "__main__":
    main()
