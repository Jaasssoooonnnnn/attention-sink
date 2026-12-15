"""Single-GPU training with resumable checkpoints and one-JSON-line results.

python -m asink.train --config configs/x.yaml [key.sub=value ...]

Outputs (relative to repo root):
  results/<group>/<name>.json    one line: config + final metrics + env + timing
  results/<group>/<name>.jsonl   curve: per-step loss/grad-norm/lr blocks, evals, diagnostics
Checkpoints: <ckpt.root>/<group>/<name>/{latest.pt, step_<N>.pt, final.pt}
"""
import argparse
import json
import math
import os
import platform
import queue
import signal
import sys
import socket
import subprocess
import threading
import time

import numpy as np
import torch

from .config import build_config, default_name
from .data import Source, TrainStream, make_batch, fixed_val_windows, load_meta
from .diagnostics import diagnose, group_grad_norms, layer_grad_norms, migration_diag
from .evals import val_loss, length_extrapolation, kv_eviction, abstention_ablation
from .model import GPT, ModelConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lr_at(step, t):
    lr, W, S = t["lr"], t["warmup"], t["steps"]
    lo = lr * t["min_lr_frac"]
    if W > 0 and step < W:
        return lr * (step + 1) / W
    if t["schedule"] == "constant":
        return lr
    if t["schedule"] == "wsd":
        d0 = int(S * (1 - t["decay_frac"]))
        if step < d0:
            return lr
        return lr - (lr - lo) * (step - d0) / max(1, S - d0)
    p = (step - W) / max(1, S - W)
    return lo + 0.5 * (lr - lo) * (1 + math.cos(math.pi * min(1.0, p)))


def env_info():
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        info["git"] = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                                              stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--", "asink"],
                                        stderr=subprocess.DEVNULL).decode().strip()
        info["git_dirty"] = bool(dirty)
    except Exception:
        info["git"] = None
    return info


class Prefetch:
    def __init__(self, stream, start, steps, device):
        self.q = queue.Queue(maxsize=3)
        self.stream, self.device = stream, device
        self.t = threading.Thread(target=self._run, args=(start, steps), daemon=True)
        self.t.start()

    def _run(self, start, steps):
        for s in range(start, steps):
            wins, n_inj = self.stream.windows(s)
            arr = np.stack([np.asarray(w, dtype=np.int64) for w in wins])
            self.q.put((s, arr, n_inj))

    def get(self):
        return self.q.get()


def to_xy(arr, device):
    return make_batch(list(arr), device)


def jsonl_truncate(path, max_step):
    if not os.path.exists(path):
        return
    keep = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("step", -1) <= max_step:
                keep.append(line if line.endswith("\n") else line + "\n")
    with open(path, "w") as f:
        f.writelines(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = build_config(args.config, args.overrides)
    t, lg = cfg["train"], cfg["log"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    res_dir = os.path.join(REPO, cfg["results_root"], cfg["group"])
    os.makedirs(res_dir, exist_ok=True)
    row_path = os.path.join(res_dir, cfg["name"] + ".json")
    curve_path = os.path.join(res_dir, cfg["name"] + ".jsonl")
    ck_dir = os.path.join(cfg["ckpt"]["root"], cfg["group"], cfg["name"])
    os.makedirs(ck_dir, exist_ok=True)
    if os.path.exists(row_path):
        print(f"[skip] result exists: {row_path}")
        return

    mcfg = ModelConfig(**cfg["model"])
    model = GPT(mcfg).to(device)
    params = model.count_params()
    opt = torch.optim.AdamW(model.param_groups(t["weight_decay"]), lr=t["lr"], betas=(t["beta1"], t["beta2"]),
                            eps=t["adam_eps"], fused=device.type == "cuda")

    d = cfg["data"]
    main_src = Source(os.path.join(d["root"], d["main"]), "train", d["seq_len"], seed=cfg["seed"])
    val_src = Source(os.path.join(d["root"], d["main"]), "val", d["seq_len"], seed=0)
    aux_root = os.path.join(d["root"], d["aux"]) if d.get("aux") else None
    aux_val = Source(aux_root, "val", d["seq_len"], seed=0) if aux_root and os.path.isdir(aux_root) else None
    inj = cfg["inject"]
    inj_src, inj_start, inj_stop = None, None, None
    if inj["enabled"]:
        inj_src = Source(aux_root, "train", d["seq_len"], seed=cfg["seed"] + 1000)
        inj_start = int(round(inj["start_frac"] * t["steps"]))
        inj_stop = int(round(inj["stop_frac"] * t["steps"])) if inj.get("stop_frac") else None
    stream = TrainStream(main_src, t["batch_size"], inj_src, inj_start, inj["ratio"], inj_stop)

    val_w = fixed_val_windows(val_src, lg["val_seqs"])
    aux_w = fixed_val_windows(aux_val, lg["val_seqs"]) if aux_val else None
    diag_x, diag_y = make_batch(fixed_val_windows(val_src, lg["diag_seqs"]), device)

    # ---- resume / branch ----
    start = 0
    latest = os.path.join(ck_dir, "latest.pt")
    resumed_from = None
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        resumed_from = latest
        jsonl_truncate(curve_path, start - 1)
    elif cfg.get("init_from"):
        bf = cfg["init_from"]
        if bf.get("parent") == "auto":  # parent = this exact config without the injection
            pc = json.loads(json.dumps(cfg))
            pc["inject"]["enabled"] = False
            for k, v in (bf.get("parent_set") or {}).items():   # e.g. a probe's own warmup differs
                node = pc
                for part in k.split(".")[:-1]:
                    node = node[part]
                node[k.split(".")[-1]] = v
            bf["parent"] = default_name(pc)
        if bf.get("parent"):  # branch from a sibling run's kept checkpoint in the same ckpt root
            bf["path"] = os.path.join(cfg["ckpt"]["root"], bf.get("group", cfg["group"]), bf["parent"],
                                      f"step_{bf['step']}.pt")
        ck = torch.load(bf["path"], map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if not bf.get("reset_optimizer"):
            opt.load_state_dict(ck["opt"])
        start = 0 if bf.get("reset_step") else ck["step"]
        resumed_from = bf["path"]
        if os.path.exists(curve_path):
            os.remove(curve_path)
    elif os.path.exists(curve_path):
        os.remove(curve_path)

    cmodel = torch.compile(model) if (t["compile"] and device.type == "cuda") else model
    curve = open(curve_path, "a")

    def emit(rec):
        curve.write(json.dumps(rec) + "\n")
        curve.flush()

    def save(path, step, weights_only=False):
        tmp = path + ".tmp"
        sd = model.state_dict()
        if weights_only and cfg["ckpt"].get("final_dtype") == "bf16":
            sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
        obj = {"model": sd, "step": step, "config": cfg}
        if not weights_only:
            obj["opt"] = opt.state_dict()
        torch.save(obj, tmp)
        os.replace(tmp, path)

    keep_steps = {int(round(f * t["steps"])) for f in cfg["ckpt"]["keep_fracs"]}
    diag_steps = set(lg["diag_early"]) | set(range(0, t["steps"] + 1, lg["diag_every"])) | {t["steps"]}
    # also evaluate at kept checkpoints (e.g. the injection branch point, PROTOCOL §4.4)
    eval_steps = set(range(0, t["steps"] + 1, lg["eval_every"])) | {t["steps"]} | keep_steps
    cap = int(os.environ.get("ASINK_MAX_MICRO") or 0)   # memory-only knob: lowers the micro-batch on
    if cap and t["micro_batch"] > cap:                    # small GPUs; effective batch is unchanged
        print(f"[train] micro_batch {t['micro_batch']} -> {cap} (ASINK_MAX_MICRO)", flush=True)
        t["micro_batch"] = cap
    n_micro = t["batch_size"] // t["micro_batch"]
    assert n_micro * t["micro_batch"] == t["batch_size"]

    def evaluate(step):
        rec = {"step": step, "kind": "eval", "val_loss": val_loss(model, val_w, lg["eval_bs"], device)}
        if aux_w is not None:
            rec["aux_val_loss"] = val_loss(model, aux_w, lg["eval_bs"], device)
        emit(rec)
        return rec

    def run_diag(step):
        dg = diagnose(model, diag_x, diag_y)
        dg.update(step=step, kind="diag")
        emit(dg)
        return dg

    want_exit = {"flag": False}

    def _on_signal(signum, frame):
        want_exit["flag"] = True
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    t0 = time.time()
    last_ck = time.time()
    tok_per_step = t["batch_size"] * d["seq_len"]
    block = {"loss": [], "gnorm": [], "lr": [], "inj": []}
    nonfinite, blowup_run, stop_reason = 0, 0, None
    last_eval, last_diag = None, None
    first_nonfinite = None
    clipped = 0
    tp_t, tp_steps = time.time(), 0
    pf = Prefetch(stream, start, t["steps"], device) if start < t["steps"] else None

    step = start
    while step < t["steps"]:
        if step in eval_steps:
            last_eval = evaluate(step)
        if step in diag_steps:
            last_diag = run_diag(step)
        s, arr, n_inj = pf.get()
        assert s == step
        lr = lr_at(step, t)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = torch.zeros((), device=device)
        for mi in range(n_micro):
            x, y = to_xy(arr[mi * t["micro_batch"]:(mi + 1) * t["micro_batch"]], device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, loss = cmodel(x, y)
            (loss / n_micro).backward()
            loss_acc += loss.detach().float() / n_micro
        log_step = step % lg["every"] == 0
        lgn = layer_grad_norms(model) if log_step else None
        ggn = group_grad_norms(model) if log_step else None
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"] if t["grad_clip"] else float("inf"))
        lv, gv = float(loss_acc), float(gn)
        finite = math.isfinite(lv) and math.isfinite(gv)
        if finite:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if t["grad_clip"] and gv > t["grad_clip"]:
            clipped += 1
        block["loss"].append(lv)
        block["gnorm"].append(gv)
        block["lr"].append(lr)
        block["inj"].append(n_inj)
        if not finite:
            nonfinite += 1
            first_nonfinite = first_nonfinite if first_nonfinite is not None else step
            stop_reason = "nonfinite"
        sb = cfg["stop_on_blowup"]
        blowup_run = blowup_run + 1 if (finite and lv > sb["loss"] and step > t["warmup"]) else 0
        if blowup_run >= sb["patience_steps"]:
            stop_reason = "blowup"
        tp_steps += 1
        step += 1
        emitted = False
        if log_step or stop_reason or step == t["steps"]:
            emitted = True
            el = time.time() - tp_t
            rec = {"step": step - len(block["loss"]), "kind": "train", "n": len(block["loss"]),
                   "loss": block["loss"], "gnorm": block["gnorm"], "lr": block["lr"],
                   "tok_per_s": tp_steps * tok_per_step / max(el, 1e-9)}
            if any(block["inj"]):
                rec["inj"] = block["inj"]
            if lgn is not None:
                rec["layer_gnorm"] = lgn
                rec["group_gnorm"] = ggn
            emit(rec)
            block = {"loss": [], "gnorm": [], "lr": [], "inj": []}
            tp_t, tp_steps = time.time(), 0
        if step in keep_steps:
            save(os.path.join(ck_dir, f"step_{step}.pt"), step)
        # periodic resume point, only right after a curve block was flushed so no steps go unlogged
        if emitted and not stop_reason and time.time() - last_ck > cfg["ckpt"]["every_min"] * 60:
            save(latest, step)
            last_ck = time.time()
        if want_exit["flag"] and emitted and not stop_reason:
            save(latest, step)
            curve.close()
            print(f"[preempt] saved {latest} at step {step}", flush=True)
            sys.exit(99)
        if stop_reason:
            break

    final = {}
    if stop_reason is None:
        last_eval = evaluate(step)
        last_diag = run_diag(step)
        if cfg["ckpt"]["keep_final"]:
            save(os.path.join(ck_dir, "final.pt"), step, weights_only=cfg["ckpt"].get("final_weights_only", True))
        fe = cfg["final_evals"]
        if "length" in fe:
            final["length"] = length_extrapolation(model, val_src, device, d["seq_len"])
        if "kv" in fe:
            final["kv"] = kv_eviction(model, fixed_val_windows(val_src, 64), device)
        if "abstain" in fe:
            final["abstain"] = abstention_ablation(model, fixed_val_windows(val_src, 128), device)
        if "migration" in fe:  # H3 diagnostics in-job, so no final checkpoint has to be kept
            final["migration"] = migration_diag(model, fixed_val_windows(val_src, 64), device)
    if os.path.exists(latest):
        os.remove(latest)
    curve.close()

    row = {
        "name": cfg["name"], "group": cfg["group"], "config": cfg, "params": params,
        "status": "ok" if stop_reason is None else stop_reason,
        "diverged": stop_reason is not None, "first_nonfinite_step": first_nonfinite,
        "steps_done": step, "tokens": step * tok_per_step, "clipped_steps": clipped,
        "final_val_loss": last_eval["val_loss"] if last_eval else None,
        "final_aux_val_loss": last_eval.get("aux_val_loss") if last_eval else None,
        "final_diag": {k: v for k, v in (last_diag or {}).items() if k not in ("per_head",)},
        "final_diag_per_head": (last_diag or {}).get("per_head"),
        "evals": final, "resumed_from": resumed_from,
        "wall_s_this_segment": time.time() - t0, "env": env_info(),
        "data_meta": {k: load_meta(os.path.join(d["root"], k)).get("n_train_tokens") for k in (d["main"], d.get("aux")) if k},
    }
    with open(row_path + ".tmp", "w") as f:
        f.write(json.dumps(row) + "\n")
    os.replace(row_path + ".tmp", row_path)
    bf = cfg.get("init_from") or {}
    if stop_reason is None and bf.get("delete_after") and os.path.exists(bf.get("path", "")):
        if bf.get("keep_weights"):   # keep a weights-only copy (no optimizer) for later reset-optimizer probes
            ck = torch.load(bf["path"], map_location="cpu", weights_only=False)
            wpath = bf["path"][:-3] + "_weights.pt"
            torch.save({"model": ck["model"], "step": ck["step"], "config": ck["config"]}, wpath + ".tmp")
            os.replace(wpath + ".tmp", wpath)
            del ck
            print(f"[cleanup] kept weights-only copy {wpath}")
        os.remove(bf["path"])   # branch point no longer needed (scratch quota)
        print(f"[cleanup] removed {bf['path']}")
    print(f"[done] {cfg['name']} status={row['status']} val={row['final_val_loss']}")


if __name__ == "__main__":
    main()
