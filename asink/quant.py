"""Post-training fake quantization, eval only (PROTOCOL.md §4.10, HYPOTHESES appendix D).

  python -m asink.quant --ckpt <path/final.pt> --out results/quant/<name>.json

Setup after 2306.12929: symmetric per-tensor weights, asymmetric per-site activations with static
ranges, final linear layer (and here the embedding table) left in floating point. The forward pass
runs in fp32 with autocast off; nothing is trained. D = loss(quantized) - loss(fp32) on fixed val windows.

Activation sites: the embedding output, the residual stream after each of the two additions in a
block ("resid"), and the input and output of every linear layer inside a block ("linear"; q/k/v/gate
share the ln1 output as one site, w1/w3 share the ln2 output).

--mech (HYPOTHESES appendix D2): W8A8 in four cells, ranges estimated with or without position 0
crossed with position 0 quantized or left in fp32 at every activation site.
--mech2 (appendix D4): the same with the document-boundary tokens; "sink tokens" are position 0 and
every EOT position.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Source, make_batch, fixed_val_windows, EOS_ID
from .model import GPT, ModelConfig

ESTIMATORS = ("minmax", "pct")
SHARED_IN = {"q": "attn_in", "k": "attn_in", "v": "attn_in", "gate": "attn_in", "w1": "mlp_in", "w3": "mlp_in"}
# (name, quantize weights, activation groups)
VARIANTS = (("W8", True, ()), ("A8_resid", False, ("resid",)), ("A8_linear", False, ("linear",)),
            ("A8", False, ("resid", "linear")), ("W8A8", True, ("resid", "linear")))
# cells: (name, positions the ranges are estimated from, positions left in fp32)
#   ranges: "all" | "rest" (positions >= 1) | "nosink" (neither position 0 nor EOT positions)
#   exempt: None | "first" (position 0) | "sink" (position 0 and EOT positions)
MECH_CELLS = (("A", "all", None), ("B", "all", "first"), ("C", "rest", None), ("E", "rest", "first"))   # appendix D2
MECH2_CELLS = (("E", "rest", "first"), ("F", "nosink", "sink"), ("G", "nosink", "first"))              # appendix D4
RANGE_KEY = {"all": "", "rest": "_rest", "nosink": "_nosink"}


def kth(x, frac):
    """The frac-quantile of a tensor by order statistic (torch.quantile is limited to 16M elements)."""
    n = x.numel()
    k = min(max(int(math.ceil(frac * n)), 1), n)
    return torch.kthvalue(x.reshape(-1), k).values.item()


def quantize_weight(w, bits=8):
    """Symmetric uniform, one scale per tensor, range max|w|."""
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().max().item() / qmax
    if s == 0:
        return w.clone()
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s


def quantize_act(x, lo, hi, bits=8):
    """Asymmetric uniform on [lo, hi] widened to contain 0, so that 0 is represented exactly."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    n = 2 ** bits - 1
    s = (hi - lo) / n
    if s <= 0:
        return x
    zp = round(-lo / s)
    return (torch.clamp(torch.round(x / s) + zp, 0, n) - zp) * s


class Site:
    """Static range of one activation site: EMA over calibration batches of (min, max) and of the
    (1 - pct, pct) quantiles. With rest=True a second set of ranges ("<estimator>_rest") is estimated
    from positions >= 1 only, and the largest |x| is tracked separately for position 0 and the rest;
    when observe() is also given the (B,T) mask of sink tokens, a third set ("<estimator>_nosink") is
    estimated from the positions outside the mask."""

    def __init__(self, momentum, pct, rest=False):
        self.mom, self.pct, self.rest = momentum, pct, rest
        self.r = {}            # estimator -> [lo, hi]
        self.absmax = 0.0      # largest |x| seen in calibration
        self.absmax0 = 0.0     # ... at position 0
        self.absmax_rest = 0.0  # ... at positions >= 1
        self.absmax_nosink = 0.0  # ... outside the sink-token mask
        self.absmed = None     # median |x| of the first calibration batch
        self.n = 0

    def observe(self, x, keep=None):
        x = x.detach().float()
        new = {"minmax": [x.min().item(), x.max().item()],
               "pct": [kth(x, 1.0 - self.pct), kth(x, self.pct)]}
        if self.rest:
            xr = x[:, 1:]
            new["minmax_rest"] = [xr.min().item(), xr.max().item()]
            new["pct_rest"] = [kth(xr, 1.0 - self.pct), kth(xr, self.pct)]
            self.absmax0 = max(self.absmax0, x[:, 0].abs().max().item())
            self.absmax_rest = max(self.absmax_rest, xr.abs().max().item())
            if keep is not None:
                xs = x[~keep]
                new["minmax_nosink"] = [xs.min().item(), xs.max().item()]
                new["pct_nosink"] = [kth(xs, 1.0 - self.pct), kth(xs, self.pct)]
                self.absmax_nosink = max(self.absmax_nosink, xs.abs().max().item())
        for e, (lo, hi) in new.items():
            if self.n == 0:
                self.r[e] = [lo, hi]
            else:
                self.r[e] = [self.mom * self.r[e][0] + (1 - self.mom) * lo,
                             self.mom * self.r[e][1] + (1 - self.mom) * hi]
        self.absmax = max(self.absmax, x.abs().max().item())
        if self.absmed is None:
            self.absmed = kth(x.abs(), 0.5)
        self.n += 1


class QuantGPT:
    """Wraps a GPT. mode: "off" (plain forward) | "calib" (observe ranges) | "quant" (fake-quantize
    the activation groups in self.groups with estimator self.est). Weight quantization is switched
    separately with set_weights(). ranges / exempt: see MECH_CELLS (anything but ranges="all" needs
    rest=True at construction)."""

    def __init__(self, model: GPT, bits=8, momentum=0.9, pct=0.99999, rest=False):
        self.m = model.eval()
        self.bits, self.mom, self.pct, self.rest = bits, momentum, pct, rest
        self.mode, self.est, self.groups = "off", "minmax", ()
        self.ranges, self.exempt, self._keep = "all", None, None
        self.sites, self._seen, self.lin = {}, set(), {}
        for i, blk in enumerate(model.blocks):
            for n, mod in list(blk.attn.named_children()) + list(blk.mlp.named_children()):
                if isinstance(mod, nn.Linear):
                    self.lin[f"b{i}.{n}"] = mod
                    mod.register_forward_pre_hook(self._pre(f"b{i}.{SHARED_IN.get(n, n + '.in')}"))
                    mod.register_forward_hook(self._post(f"b{i}.{n}.out"))
        self.w_fp = {n: m.weight.data.clone() for n, m in self.lin.items()}
        self.w_q = {n: quantize_weight(w, bits) for n, w in self.w_fp.items()}

    def _act(self, name, x, group):
        if self.mode == "calib":
            if name not in self._seen:   # a shared input is observed once per batch
                self._seen.add(name)
                if name not in self.sites:
                    self.sites[name] = Site(self.mom, self.pct, self.rest)
                self.sites[name].observe(x, self._keep)
            return x
        if self.mode == "quant" and group in self.groups:
            lo, hi = self.sites[name].r[self.est + RANGE_KEY[self.ranges]]
            q = quantize_act(x.float(), lo, hi, self.bits).type_as(x)
            if self.exempt is not None and q is not x:
                if self.exempt == "first":
                    q[:, 0] = x[:, 0]
                else:
                    q[self._keep] = x[self._keep]
            return q
        return x

    def _pre(self, name):
        def hook(mod, args):
            return (self._act(name, args[0], "linear"),)
        return hook

    def _post(self, name):
        def hook(mod, args, out):
            return self._act(name, out, "linear")
        return hook

    def set_weights(self, quant):
        src = self.w_q if quant else self.w_fp
        for n, mod in self.lin.items():
            mod.weight.data.copy_(src[n])

    @torch.no_grad()
    def loss_sum(self, idx, targets):
        """Sum of token losses. Same computation as GPT.forward, with the residual-stream sites exposed."""
        m = self.m
        cos, sin = m.rope(idx.shape[1], idx.device)
        self._seen = set()
        self._keep = idx == EOS_ID          # sink tokens: every EOT position and position 0
        self._keep[:, 0] = True
        h = self._act("embed", m.embed(idx), "resid")
        for i, blk in enumerate(m.blocks):
            h = self._act(f"b{i}.res1", h + blk.attn(blk.ln1(h), cos, sin), "resid")
            h = self._act(f"b{i}.res2", h + blk.mlp(blk.ln2(h)), "resid")
        logits = m.head(m.ln_f(h))
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), reduction="sum")

    def calibrate(self, batches, device):
        self.mode = "calib"
        self.set_weights(False)
        for w in batches:
            x, y = make_batch(w, device)
            self.loss_sum(x, y)
        self.mode = "off"

    def val_loss(self, windows, bs, device, weights=False, groups=(), est="minmax", ranges="all", exempt=None):
        self.set_weights(weights)
        self.groups, self.est = tuple(groups), est
        self.ranges, self.exempt = ranges, exempt
        self.mode = "quant" if groups else "off"
        tot, n = 0.0, 0
        for i in range(0, len(windows), bs):
            x, y = make_batch(windows[i:i + bs], device)
            tot += self.loss_sum(x, y).item()
            n += y.numel()
        self.mode = "off"
        self.set_weights(False)
        return tot / n

    def resid_stats(self):
        L = len(self.m.blocks)
        rows = []
        for i in range(L):
            s = self.sites[f"b{i}.res2"]
            row = {"layer": i, "absmax": s.absmax, "absmed": s.absmed, "minmax": s.r["minmax"], "pct": s.r["pct"]}
            if self.rest:
                row.update({"absmax0": s.absmax0, "absmax_rest": s.absmax_rest, "absmax_nosink": s.absmax_nosink,
                            "minmax_rest": s.r["minmax_rest"], "pct_rest": s.r["pct_rest"],
                            "minmax_nosink": s.r["minmax_nosink"], "pct_nosink": s.r["pct_nosink"]})
            rows.append(row)
        return rows


def run(model, calib_batches, val_windows, device, bs=8, bits=8, log=print):
    q = QuantGPT(model, bits=bits)
    t0 = time.time()
    q.calibrate(calib_batches, device)
    log(f"[quant] calibrated {len(q.sites)} sites on {len(calib_batches)} batches in {time.time() - t0:.0f}s")
    base = q.val_loss(val_windows, bs, device)
    out = {"base_loss": base, "variants": {}}
    for name, wq, groups in VARIANTS:
        for est in (ESTIMATORS if groups else (None,)):
            key = name if est is None else f"{name}/{est}"
            loss = q.val_loss(val_windows, bs, device, weights=wq, groups=groups, est=est or "minmax")
            out["variants"][key] = {"loss": loss, "delta": loss - base}
            log(f"[quant] {key:18s} loss {loss:.4f}  delta {loss - base:+.4f}  ({time.time() - t0:.0f}s)")
    rs = q.resid_stats()
    out["resid"] = rs
    out["mid_absmax"] = max(r["absmax"] for r in rs[:-1]) if len(rs) > 1 else rs[0]["absmax"]
    return out


def run_mech(model, calib_batches, val_windows, device, bs=8, bits=8, log=print, cells=MECH_CELLS):
    """Appendix D2 (MECH_CELLS) or D4 (MECH2_CELLS): W8A8 in each cell, for both estimators."""
    q = QuantGPT(model, bits=bits, rest=True)
    t0 = time.time()
    q.calibrate(calib_batches, device)
    log(f"[mech] calibrated {len(q.sites)} sites on {len(calib_batches)} batches in {time.time() - t0:.0f}s")
    base = q.val_loss(val_windows, bs, device)
    out = {"base_loss": base, "variants": {}}
    for est in ESTIMATORS:
        for cell, ranges, exempt in cells:
            loss = q.val_loss(val_windows, bs, device, weights=True, groups=("resid", "linear"), est=est,
                              ranges=ranges, exempt=exempt)
            out["variants"][f"{cell}/{est}"] = {"loss": loss, "delta": loss - base}
            log(f"[mech] {cell}/{est:7s} loss {loss:.4f}  delta {loss - base:+.4f}  ({time.time() - t0:.0f}s)")
    out["resid"] = q.resid_stats()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.environ.get("ASINK_DATA_ROOT"))
    ap.add_argument("--n-val", type=int, default=128)
    ap.add_argument("--n-calib", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--calib-seed", type=int, default=1234)
    ap.add_argument("--mech", action="store_true", help="appendix D2 cells instead of the appendix D variants")
    ap.add_argument("--mech2", action="store_true", help="appendix D4 cells")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("[skip]", a.out)
        return
    from .train import env_info
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    rcfg = ck["config"]
    model = GPT(ModelConfig(**rcfg["model"]))
    model.load_state_dict(ck["model"])
    model = model.float().to(device)
    d = rcfg["data"]
    root = a.data_root or d["root"]
    main_root = os.path.join(root, d["main"])
    val = fixed_val_windows(Source(main_root, "val", d["seq_len"], seed=0), a.n_val)
    tr = Source(main_root, "train", d["seq_len"], seed=a.calib_seed)
    calib = [[tr.get(b * a.bs + i) for i in range(a.bs)] for b in range(a.n_calib)]
    t0 = time.time()
    if a.mech2:
        res = run_mech(model, calib, val, device, bs=a.bs, bits=a.bits, cells=MECH2_CELLS)
    else:
        res = (run_mech if a.mech else run)(model, calib, val, device, bs=a.bs, bits=a.bits)
    n_eot = lambda ws: int(sum((w[:-1] == EOS_ID).sum() for w in ws))      # among model inputs
    res["n_eot"] = {"val": n_eot(val), "calib": n_eot([w for b in calib for w in b])}
    row = {"name": rcfg["name"], "source_group": rcfg["group"], "ckpt": os.path.abspath(a.ckpt),
           "ckpt_step": ck["step"], "attn": rcfg["model"]["attn"], "gate_mode": rcfg["model"].get("gate_mode"),
           "seed": rcfg.get("seed"), "bits": a.bits, "n_val": a.n_val, "n_calib": a.n_calib, "bs": a.bs,
           "calib_seed": a.calib_seed, "mech": a.mech, "mech2": a.mech2, "device": device.type, **res, "elapsed_s": time.time() - t0,
           "env": env_info()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        f.write(json.dumps(row) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print("[done]", a.out, json.dumps({k: round(v["delta"], 4) for k, v in res["variants"].items()}))


if __name__ == "__main__":
    main()
