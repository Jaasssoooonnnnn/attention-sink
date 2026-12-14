"""Checkpoint evaluations (PROTOCOL.md §4): val loss, length extrapolation, KV eviction,
abstention ablation. All functions are deterministic given the val split."""
import math

import numpy as np
import torch

from .data import make_batch, long_windows


def _autocast(dev):
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def val_loss(model, windows, bs, device, **fw):
    """Mean next-token loss (fp32 accumulation) over fixed windows."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(windows), bs):
        x, y = make_batch(windows[i:i + bs], device)
        with _autocast(device):
            _, l = model(x, y, reduction="sum", **fw)
        tot += float(l)
        n += y.numel()
    model.train()
    return tot / max(n, 1)


@torch.no_grad()
def per_position_loss(model, windows, bs, device, attn_mask=None, ablate=None):
    """Mean loss at each position (fp32), averaged over windows. Returns np.array (T,)."""
    model.eval()
    acc, cnt = None, 0
    for i in range(0, len(windows), bs):
        x, y = make_batch(windows[i:i + bs], device)
        with _autocast(device):
            _, l = model(x, y, reduction="none", attn_mask=attn_mask, ablate=ablate)
        l = l.float().view(x.shape).sum(0)
        acc = l if acc is None else acc + l
        cnt += x.shape[0]
    model.train()
    return (acc / cnt).cpu().numpy()


def length_extrapolation(model, src, device, train_len, lengths=(1024, 2048, 4096, 8192), tokens_per_len=262144):
    """Train-short/test-long without RoPE scaling. Reports loss in position bins and relative
    degradation vs the in-distribution bin [0, train_len)."""
    res = {}
    for L in lengths:
        n = max(1, tokens_per_len // L)
        wins = long_windows(src, L, n)
        bs = max(1, 16384 // L)
        pp = per_position_loss(model, wins, bs, device)
        bins = {}
        edges = [0, train_len] + [e for e in (2048, 4096, 8192) if e > train_len and e <= L]
        edges = sorted(set(edges + [L]))
        for a, b in zip(edges[:-1], edges[1:]):
            bins[f"{a}-{b}"] = float(pp[a:b].mean())
        in_dist = float(pp[:min(train_len, L)].mean())
        res[str(L)] = {"mean": float(pp.mean()), "in_dist": in_dist, "bins": bins,
                       "beyond": float(pp[train_len:].mean()) if L > train_len else None,
                       "rel_degradation": (float(pp[train_len:].mean()) - in_dist) / in_dist if L > train_len else 0.0,
                       "n_seq": len(wins)}
    return res


def eviction_mask(T, n_sink, window, device):
    """StreamingLLM-style visibility within the training length: query t sees keys j < n_sink and
    t-window < j <= t. Positions keep their original RoPE index (no re-positioning)."""
    t = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    causal = j <= t
    return causal & ((j < n_sink) | (j > t - window))


def kv_eviction(model, val_windows, device, sinks=(0, 1, 4), windows=(32, 64, 128, 256), bs=8):
    """Loss under sink+window caches vs full attention, on positions >= max(sinks)+max(windows)
    so every query is actually evicting."""
    T = len(val_windows[0])
    windows = tuple(w for w in windows if max(sinks) + w < T)
    if not windows:
        return {}
    full = per_position_loss(model, val_windows, bs, device)
    start = max(sinks) + max(windows)
    base = float(full[start:].mean())
    res = {"full": base, "eval_from_pos": start, "grid": {}}
    for k in sinks:
        for w in windows:
            m = eviction_mask(T, k, w, device)
            pp = per_position_loss(model, val_windows, bs, device, attn_mask=m)
            res["grid"][f"k{k}_w{w}"] = {"loss": float(pp[start:].mean()), "delta": float(pp[start:].mean()) - base}
    return res


# primary (HYPOTHESES v1.1, H3): replace each arm's query-dependent abstention quantity by its head
# average, keeping the average output scale. Secondary: the full removals of v1.
# softpick: the last four also reach the all-zero rows, which meanize_rowmass leaves at zero
# (asink/model.py, SOFTPICK_ROWMASS_ABLATIONS); appended, so the first two are unchanged.
ABLATIONS = {"softmax": ["meanize_bos", "redirect_bos"], "vscale": ["meanize_bos", "redirect_bos"],
             "gated": ["meanize_gate", "gate_open", "meanize_bos", "redirect_bos"],
             "gated-frozen": ["meanize_gate", "gate_open"],
             "softpick": ["meanize_rowmass", "renorm_rows", "meanize_rowmass_all", "meanize_rowmass_all_unif",
                          "meanize_rowmass_nz", "fill_zero_rows"]}


def abstention_ablation(model, val_windows, device, bs=8, names=None):
    """Delta loss when each arm's abstention mechanism is ablated at inference (PROTOCOL §4.7).
    names: optional subset of ablations (default: all of ABLATIONS[arm])."""
    base = val_loss(model, val_windows, bs, device)
    res = {"base": base}
    arm = model.cfg.attn + ("-frozen" if model.cfg.attn == "gated" and model.cfg.gate_mode == "frozen" else "")
    for a in (names or ABLATIONS[arm]):
        res[a] = val_loss(model, val_windows, bs, device, ablate=a) - base
    return res
