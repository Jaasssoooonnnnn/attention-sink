"""Fill train.lr=TBD in the post-stability grids from results/stability/_lr_choice.json (PROTOCOL §4.2).

python scripts/fill_function_lr.py      # run analysis/stability.py first
Each line with train.lr=TBD gets the LR chosen for its model.attn (the gated controls use gated's LR),
times the grid's top-level lr_scale (scale_L: 0.75, an un-swept assumption).
Refuses if any arm's best LR sits at the low grid edge (rule: run lr=5e-4 x 3 seeds first) or is missing.
"""
import json
import os
import re
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDS = ("function.yaml", "function_branches.yaml", "scale_L.yaml")
choice = json.load(open(os.path.join(REPO, "results", "stability", "_lr_choice.json")))
arms = ("softmax", "gated", "softpick", "vscale")
bad = [a for a in arms if not choice.get(a)]
if bad:
    sys.exit(f"no LR choice for {bad}")
edge = [a for a in arms if choice[a]["at_grid_edge_low"]]
if edge and not os.environ.get("ALLOW_EDGE"):
    sys.exit(f"best LR at the low grid edge for {edge}: run lr=5e-4 (3 seeds, warmup 200) first")
for g in GRIDS:
    p = os.path.join(REPO, "configs", "grids", g)
    text = open(p).read()
    scale = float(yaml.safe_load(text).get("lr_scale", 1.0))
    out = []
    for line in text.split("\n"):
        if "train.lr=TBD" in line:
            m = re.search(r"model\.attn=(\w+)", line)
            if not m or m.group(1) not in arms:
                sys.exit(f"{g}: cannot tell the arm of: {line}")
            line = line.replace("train.lr=TBD", f"train.lr={choice[m.group(1)]['lr'] * scale:.4g}")
        out.append(line)
    open(p, "w").write("\n".join(out))
    print("filled", g, {a: round(choice[a]["lr"] * scale, 6) for a in arms})
