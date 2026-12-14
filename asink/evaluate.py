"""Checkpoint-only evaluation (no training): migration diagnostics (H3) and re-runnable evals.

  python -m asink.evaluate --config configs/migration.yaml --ckpt <path/final.pt> [key=val ...]

Writes results/<group>/<run name>.json with averaged diagnostics over n_chunks diag batches plus
the requested evals. The run name is taken from the checkpoint's config.

Abstention ablations only (no diagnostics; same 128 val windows as the in-training final eval):

  python -m asink.evaluate --config configs/migration.yaml --ckpt <path/final.pt> --abstain-only \
      --out <file.json> [--ablations a,b,...]
"""
import argparse
import json
import os

import torch

from .config import build_config
from .data import Source, make_batch, fixed_val_windows
from .diagnostics import migration_diag
from .evals import length_extrapolation, kv_eviction, abstention_ablation, val_loss
from .model import GPT, ModelConfig
from .train import env_info, REPO



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--abstain-only", action="store_true", help="only the abstention ablations, written to --out")
    ap.add_argument("--out", help="output JSON path for --abstain-only")
    ap.add_argument("--ablations", help="comma-separated subset (default: all for the checkpoint's arm)")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    ev = build_config(a.config, a.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    rcfg = ck["config"]
    model = GPT(ModelConfig(**rcfg["model"])).to(device)
    model.load_state_dict(ck["model"])
    d = rcfg["data"]
    root = ev["data"]["root"]
    val_src = Source(os.path.join(root, d["main"]), "val", d["seq_len"], seed=0)
    if a.abstain_only:
        assert a.out, "--abstain-only needs --out"
        names = a.ablations.split(",") if a.ablations else None
        ab = abstention_ablation(model, fixed_val_windows(val_src, 128), device, names=names)
        row = {"name": rcfg["name"], "source_group": rcfg["group"], "ckpt": os.path.abspath(a.ckpt),
               "ckpt_step": ck["step"], "attn": rcfg["model"]["attn"], "abstain": ab, "env": env_info()}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            f.write(json.dumps(row) + "\n")
        os.replace(a.out + ".tmp", a.out)
        print("[done]", a.out, json.dumps(ab))
        return
    ec = ev["eval"]
    out_dir = os.path.join(REPO, ev["results_root"], ev["group"])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, rcfg["name"] + ".json")
    if os.path.exists(out_path):
        print("[skip]", out_path)
        return

    mg = migration_diag(model, fixed_val_windows(val_src, ec["n_chunks"] * ec["chunk"]), device,
                        chunk=ec["chunk"], with_grad=ec.get("with_grad", True))
    row = {"name": rcfg["name"], "group": ev["group"], "source_group": rcfg["group"], "ckpt": a.ckpt,
           "ckpt_step": ck["step"], "run_config": rcfg, "eval_config": ev,
           "diag": mg["diag"], "diag_per_head": mg["diag_per_head"],
           "val_loss": val_loss(model, fixed_val_windows(val_src, 256), 16, device), "evals": {}}
    fe = ec.get("evals", [])
    if "length" in fe:
        row["evals"]["length"] = length_extrapolation(model, val_src, device, d["seq_len"])
    if "kv" in fe:
        row["evals"]["kv"] = kv_eviction(model, fixed_val_windows(val_src, 64), device)
    if "abstain" in fe:
        row["evals"]["abstain"] = abstention_ablation(model, fixed_val_windows(val_src, 128), device)
    row["env"] = env_info()
    with open(out_path + ".tmp", "w") as f:
        f.write(json.dumps(row) + "\n")
    os.replace(out_path + ".tmp", out_path)
    print("[done]", out_path)


if __name__ == "__main__":
    main()
