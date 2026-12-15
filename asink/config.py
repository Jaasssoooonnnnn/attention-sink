"""YAML config with `include:` inheritance and dotted CLI overrides (key.sub=value)."""
import copy
import os

import yaml

DEFAULTS = {
    "group": "scratch",
    "name": None,
    "seed": 0,
    "model": {"vocab_size": 50304, "d_model": 512, "n_layers": 8, "n_heads": 8, "d_ff": 1536,
              "attn": "softmax", "gate_mode": "learned", "rope_base": 10000.0, "norm_eps": 1e-5,
              "init_std": 0.02, "softpick_eps": 1e-6, "vscale_sigma": 0.02, "match_params": True,
              "qk_norm": False, "force_explicit": False, "explicit_fp32_scores": False, "out_gate": False},
    "data": {"root": "data", "main": "fineweb_edu", "aux": "code_python", "seq_len": 1024},
    "train": {"batch_size": 256, "micro_batch": 32, "steps": 1000, "lr": 1e-3, "min_lr_frac": 0.1,
              "warmup": 100, "schedule": "cosine", "decay_frac": 0.2, "weight_decay": 0.1,
              "beta1": 0.9, "beta2": 0.95, "adam_eps": 1e-8, "grad_clip": 1.0, "compile": True},
    "inject": {"enabled": False, "start_frac": 0.9, "ratio": 0.25, "stop_frac": None},
    "init_from": None,          # {"path": ckpt file, "reset_step": bool, "reset_optimizer": bool}
    "log": {"every": 10, "eval_every": 250, "diag_every": 500, "diag_early": [0, 50, 100, 200, 400, 800],
            "val_seqs": 256, "diag_seqs": 8, "eval_bs": 16},
    "ckpt": {"root": "ckpt", "every_min": 30,
             "keep_fracs": [], "keep_final": True},
    "final_evals": [],          # subset of: length, kv, abstain
    "results_root": "runs/results",   # cluster-side, gitignored; pulled into results/ (source of truth)
    "stop_on_blowup": {"loss": 9.0, "patience_steps": 200},
}


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = copy.deepcopy(v)
    return d


def load_yaml(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    inc = cfg.pop("include", None)
    if inc:
        incs = inc if isinstance(inc, list) else [inc]
        base = {}
        for p in incs:
            deep_update(base, load_yaml(os.path.join(os.path.dirname(path), p)))
        cfg = deep_update(base, cfg)
    return cfg


def parse_value(s):
    return yaml.safe_load(s)


def set_dotted(cfg, key, value):
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if d.get(p) is None:
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def build_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        deep_update(cfg, load_yaml(path))
    # cluster-specific roots come from the environment so configs stay cluster-agnostic
    if os.environ.get("ASINK_DATA_ROOT"):
        cfg["data"]["root"] = os.environ["ASINK_DATA_ROOT"]
    if os.environ.get("ASINK_CKPT_ROOT"):
        cfg["ckpt"]["root"] = os.environ["ASINK_CKPT_ROOT"]
    for o in overrides:
        k, v = o.split("=", 1)
        set_dotted(cfg, k, parse_value(v))
    if not cfg.get("name"):
        cfg["name"] = default_name(cfg)
    return cfg


def default_name(cfg):
    m, t = cfg["model"], cfg["train"]
    gm = m.get("gate_mode", "learned")
    arm = m["attn"] + (f"-{gm}" if m["attn"] == "gated" and gm != "learned" else "")
    arm += "-gate" if m.get("out_gate") else ""
    arm += ("-qk" if m.get("qk_norm") else "") + ("-expl" if m.get("force_explicit") else "")
    arm += "-f32" if m.get("explicit_fp32_scores") else ""
    s = f"{arm}_d{m['d_model']}L{m['n_layers']}_lr{t['lr']:g}_wu{t['warmup']}_s{cfg['seed']}"
    if not t.get("grad_clip"):
        s += "_noclip"
    elif t["grad_clip"] != 1.0:
        s += f"_clip{t['grad_clip']:g}"
    if cfg.get("inject", {}).get("enabled"):
        s += f"_inj{cfg['inject']['ratio']:g}"
    return s
