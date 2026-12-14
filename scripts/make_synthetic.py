"""Tiny Zipf-distributed token files with the real corpus layout, for smoke tests only."""
import os
import sys

import numpy as np

root = sys.argv[1]
rng = np.random.default_rng(0)
for dom in ("fineweb_edu", "code_python"):
    os.makedirs(os.path.join(root, dom), exist_ok=True)
    for split, n in (("train_000", 2_000_000), ("val_000", 200_000)):
        x = np.minimum(rng.zipf(1.3, n), 50255).astype(np.uint16)
        x[rng.random(n) < 0.002] = 50256          # documents separators
        x[rng.random(n) < 0.03] = 198             # newlines
        x.tofile(os.path.join(root, dom, split + ".bin"))
print("ok", root)
