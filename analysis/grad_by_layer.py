"""Where the pre-clip gradient norm sits in the 5B no-warmup runs (results/stability_long).

  python analysis/grad_by_layer.py  ->  results/stability_long/_grad_by_layer.json

The curve logs one per-block gradient snapshot every 10 steps (asink.diagnostics.layer_grad_norms, taken
before clipping) and the total norm of every step. The snapshot belongs to the last step of its record, so
the norm of everything outside the blocks (embeddings, final norm, output head) is
sqrt(total^2 - sum_blocks^2) at that step. Reported: median over the snapshots of a token window, then
mean over the three seeds. Descriptive only.
"""
import json
import os

import numpy as np

from common import REPO, arm_of, load_curve, load_rows

G = "stability_long"
TOK = 512 * 1024 / 1e9                                   # billions of tokens per step
WINDOWS = [(100, 300), (300, 600), (600, 1000), (1000, 1600), (1600, 2400), (2400, 4000), (4000, 6400), (6400, 9600)]
PARTS = ["block0", "blocks1-11", "outside_blocks", "total"]
ARMS = ["softmax", "vscale", "softpick-f32", "gated"]

per_arm = {}
for r in load_rows(G):
    acc = [[] for _ in WINDOWS]
    for e in load_curve(G, r["name"])["train"]:
        if "layer_gnorm" not in e:
            continue
        lg, g = np.array(e["layer_gnorm"]), e["gnorm"][-1]
        row = (lg[0], np.sqrt((lg[1:] ** 2).sum()), max(g * g - (lg ** 2).sum(), 0.0) ** 0.5, g)
        for i, (lo, hi) in enumerate(WINDOWS):
            if lo <= e["step"] < hi:
                acc[i].append(row)
    per_arm.setdefault(arm_of(r["config"]), []).append(
        {"med": [np.median(np.array(a), axis=0) for a in acc], "clipped": r["clipped_steps"], "steps": r["steps_done"]})

out = {"windows_btok": [[round(lo * TOK, 2), round(hi * TOK, 2)] for lo, hi in WINDOWS], "parts": PARTS, "arms": {}}
print("windows (B tokens): " + "  ".join(f"{lo * TOK:.2f}-{hi * TOK:.2f}" for lo, hi in WINDOWS))
for a in ARMS:
    runs = per_arm[a]
    assert len(runs) == 3, (a, len(runs))
    m = np.mean(np.array([x["med"] for x in runs]), axis=0)          # (window, part)
    out["arms"][a] = {"median_gnorm": {p: [round(float(v), 3) for v in m[:, k]] for k, p in enumerate(PARTS)},
                      "clipped_steps": [x["clipped"] for x in runs], "steps": runs[0]["steps"]}
    print(f"\n{a}   clipped steps {[x['clipped'] for x in runs]} of {runs[0]['steps']}")
    for k, p in enumerate(PARTS):
        print(f"  {p:15s}" + "  ".join(f"{v:9.2f}" for v in m[:, k]))
with open(os.path.join(REPO, "results", G, "_grad_by_layer.json"), "w") as f:
    json.dump(out, f, indent=1)
print("\nwrote results/stability_long/_grad_by_layer.json")
