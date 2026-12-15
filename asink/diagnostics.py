"""Training-time and checkpoint diagnostics. Definitions are in PROTOCOL.md §3; keep them in sync."""
import math

import numpy as np
import torch

from .data import EOS_ID

# GPT-2 ids of the delimiter classes tracked for secondary sinks
DELIMS = {"eos": EOS_ID, "newline": 198, "period": 13, "comma": 11}
T_EPS = 64          # Gu et al. window for the sink score
EPS_LIST = (0.2, 0.3)
TE_GS = 31          # gradient-sink reference set {1..31} (2603.17771 uses s=0, T_e=31)


def _q(x, p):
    return float(np.percentile(np.asarray(x, dtype=np.float64), p))


def _window_col_means(A, w):
    """A: (B,H,T,T). For every key p, mean of A[t,p] over t in [p, min(p+w,T)). Returns (B,H,T)."""
    B, H, T, _ = A.shape
    C = A.cumsum(dim=2)                               # C[..., t, p] = sum_{t'<=t} A[t',p]
    p = torch.arange(T, device=A.device)
    end = (p + w - 1).clamp(max=T - 1)
    top = C[:, :, end, p]                             # (B,H,T)
    prev = torch.where(p > 0, p - 1, torch.zeros_like(p))
    bot = C[:, :, prev, p] * (p > 0)
    return (top - bot) / (end - p + 1).float()


@torch.no_grad()
def _layer_attn_stats(A, x_ids, out):
    """A: (B,H,T,T) fp32 attention weights (softpick: raw, rows may sum < 1)."""
    B, H, T, _ = A.shape
    w = min(T_EPS, T)
    alpha1 = A[:, :, :w, 0].mean(dim=2)                      # Gu Sink_1 score, (B,H)
    fattn = A[:, :, 1:, 0].mean(dim=2)                       # full-context first-token mass, (B,H)
    rows = A.sum(-1)                                          # (B,H,T)
    nz = rows > 1e-6
    P = A / rows.clamp_min(1e-12).unsqueeze(-1)
    ent = -(P * torch.log(P.clamp_min(1e-12))).sum(-1)       # (B,H,T)
    ent = (ent * nz).sum(-1) / nz.sum(-1).clamp_min(1)
    colw = _window_col_means(A, w)                            # (B,H,T)
    half = max(2, T // 2)
    rest_max = colw[:, :, 1:half].amax(-1)                    # strongest non-first sink-like key
    out["alpha1"] = alpha1.mean(0)                            # (H,)
    out["fattn"] = fattn.mean(0)
    out["row_mass"] = rows[:, :, 1:].mean((0, 2))
    out["zero_row_frac"] = (~nz[:, :, 1:]).float().mean((0, 2))
    out["entropy"] = ent.mean(0)
    out["rest_max_alpha"] = rest_max.mean(0)
    for name, tid in DELIMS.items():
        m = (x_ids == tid)
        m[:, 0] = False
        if m.any():
            sel = colw.permute(0, 2, 1)[m]                    # (n_occ, H)
            out[f"delim_{name}_alpha"] = sel.mean(0)
            out[f"delim_{name}_n"] = int(m.sum())
    return out


def _ma_stats(h, x_ids):
    """h: (B,T,d) residual-stream output of a block."""
    a = h.float().abs()
    B, T, d = a.shape
    med = a.median().item()
    amax = a.max().item()
    tok_norm = h.float().norm(dim=-1)                         # (B,T)
    rest = a[:, 1:]
    flat_idx = int(a.view(-1).argmax())
    pos = (flat_idx // d) % T
    hf = h.float().view(-1)
    mu, sd = hf.mean(), hf.std()
    kurt = (((hf - mu) / sd) ** 4).mean().item()
    return {
        "absmax": amax,
        "median": med,
        "ratio": amax / max(med, 1e-12),
        "rest_absmax": rest.max().item(),
        "rest_ratio": rest.max().item() / max(med, 1e-12),
        "tok0_norm_ratio": (tok_norm[:, 0].mean() / tok_norm[:, 1:].mean()).item(),
        "argmax_pos": pos,
        "argmax_is_delim": bool(int(x_ids.view(-1)[(flat_idx // d)]) in DELIMS.values()) if pos > 0 else False,
        "kurtosis": kurt,
    }


@torch.no_grad()
def _rank_stats(h):
    """Matrix-based entropy of each sequence's representation matrix X in R^{T x d} (2510.06477 eq. 1):
    p_j = sigma_j^2 / ||X||_F^2, H = -sum_j p_j log p_j. Effective rank = exp(H), anisotropy = p_1.
    '' is the paper's definition (all positions, uncentered); '_rest' drops position 0 (BOS), where the
    massive activation sits; '_restc' also subtracts the mean over the remaining positions, which removes
    a direction shared by every token. sigma_j^2 are the eigenvalues of the d x d Gram matrix (fp64)."""
    X = h.double()
    R = X[:, 1:]
    out = {}
    for tag, M in (("", X), ("_rest", R), ("_restc", R - R.mean(1, keepdim=True))):
        lam = torch.linalg.eigvalsh(M.transpose(1, 2) @ M).clamp_min(0.0)   # (B, d), ascending
        p = lam / lam.sum(-1, keepdim=True).clamp_min(1e-300)
        ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)                   # (B,)
        out["mentropy" + tag] = ent.mean().item()
        out["erank" + tag] = ent.exp().mean().item()
        out["aniso" + tag] = p[:, -1].mean().item()
    return out


def diagnose(model, x, y, with_grad=True):
    """Run one explicit-attention forward (and backward for R_GS) on a fixed diag batch.

    Returns a dict of scalars, per-layer lists and per-head (L x H) lists. Does not touch .grad.
    """
    model.eval()
    L, H = model.cfg.n_layers, model.cfg.n_heads
    recs = [dict() for _ in range(L)]
    dev = x.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        if with_grad:
            with torch.enable_grad():
                _, loss = model(x, y, recs=recs)
                ins = [r["attn_in"] for r in recs]
                grads = torch.autograd.grad(loss, ins)
        else:
            with torch.no_grad():
                _, loss = model(x, y, recs=recs)
            grads = None

    per_layer = {}
    per_head = {}
    gs = []
    for l, r in enumerate(recs):
        st = {}
        _layer_attn_stats(r["A"], x, st)
        for k, v in st.items():
            if torch.is_tensor(v):
                per_head.setdefault(k, []).append(v.float().cpu().tolist())
            else:
                per_layer.setdefault(k, []).append(v)
        ma = _ma_stats(r["h_out"], x)
        for k, v in ma.items():
            per_layer.setdefault("ma_" + k, []).append(v)
        for k, v in _rank_stats(r["h_out"]).items():
            per_layer.setdefault(k, []).append(v)
        # value / key norms: token 0 vs tokens >= 4 (NOP diagnostic, 2606.08105 / 2609.22005)
        vn = r["v_norm"]
        per_head.setdefault("vnorm_ratio", []).append((vn[:, :, 0].mean(0) / vn[:, :, 4:].mean((0, 2))).cpu().tolist())
        ve = r["v_eff_norm"]
        per_head.setdefault("veff_norm_ratio", []).append((ve[:, :, 0].mean(0) / ve[:, :, 4:].mean((0, 2))).cpu().tolist())
        an, mn = r["attn_out_norm"], r["mlp_out_norm"]
        per_layer.setdefault("attn_out_tok0_ratio", []).append((an[:, 0].mean() / an[:, 1:16].mean()).item())
        per_layer.setdefault("mlp_out_tok0_ratio", []).append((mn[:, 0].mean() / mn[:, 1:16].mean()).item())
        per_layer.setdefault("mlp_out_tok0", []).append(mn[:, 0].mean().item())
        if "gate" in r:
            g = r["gate"]                                          # (B,T,H,Dh)
            gh = g.mean(-1)                                        # (B,T,H)
            per_head.setdefault("gate_mean", []).append(gh.mean((0, 1)).cpu().tolist())
            per_layer.setdefault("gate_frac_lt_0.1", []).append((g < 0.1).float().mean().item())
            per_layer.setdefault("gate_tok0", []).append(gh[:, 0].mean().item())
            a0 = r["A"][:, :, 1:, 0].permute(0, 2, 1)              # (B,T-1,H) attention to key 0
            gq = gh[:, 1:]
            hi, lo = a0 > 0.5, a0 < 0.1
            per_layer.setdefault("gate_when_bos_hi", []).append(gq[hi].mean().item() if hi.any() else float("nan"))
            per_layer.setdefault("gate_when_bos_lo", []).append(gq[lo].mean().item() if lo.any() else float("nan"))
            # per-head correlation between query's mass on key 0 and its gate
            a0c = a0 - a0.mean((0, 1), keepdim=True)
            gqc = gq - gq.mean((0, 1), keepdim=True)
            corr = (a0c * gqc).mean((0, 1)) / (a0c.std((0, 1)) * gqc.std((0, 1))).clamp_min(1e-9)
            per_head.setdefault("gate_bos_corr", []).append(corr.cpu().tolist())
        if grads is not None:
            gn = grads[l].float().norm(dim=-1)                     # (B,T)
            ref = gn[:, 1:TE_GS + 1].mean()
            gs.append((gn[:, 0].mean() / ref).item())
        r.clear()

    out = {"diag_loss": float(loss.item())}
    a1 = np.array(per_head["alpha1"])                              # (L,H)
    for e in EPS_LIST:
        out[f"sink_rate_{e}"] = float((a1 > e).mean())
        out[f"sink_rate_{e}_rest"] = float((np.array(per_head["rest_max_alpha"]) > e).mean())
        for name in DELIMS:
            k = f"delim_{name}_alpha"
            if k in per_head:
                out[f"sink_rate_{e}_{name}"] = float((np.array(per_head[k]) > e).mean())
    out["alpha1_mean"] = float(a1.mean())
    out["fattn_mean"] = float(np.mean(per_head["fattn"]))
    out["entropy_mean"] = float(np.mean(per_head["entropy"]))
    out["row_mass_mean"] = float(np.mean(per_head["row_mass"]))
    out["zero_row_frac_mean"] = float(np.mean(per_head["zero_row_frac"]))
    mid = slice(0, max(1, L - 1))  # exclude last block (softpick paper: last layer always large)
    out["ma_ratio_max"] = float(np.max(per_layer["ma_ratio"][mid]))
    out["ma_absmax_max"] = float(np.max(per_layer["ma_absmax"][mid]))
    out["ma_absmax_mean"] = float(np.mean(per_layer["ma_absmax"]))        # Qiu et al. 'M-Act'
    out["ma_rest_ratio_max"] = float(np.max(per_layer["ma_rest_ratio"][mid]))
    out["ma_tok0_norm_ratio_max"] = float(np.max(per_layer["ma_tok0_norm_ratio"][mid]))
    out["kurtosis_max"] = float(np.max(per_layer["ma_kurtosis"][mid]))
    for k in ("erank", "erank_rest", "erank_restc"):           # depth of the compression valley
        out[k + "_min"] = float(np.min(per_layer[k][mid]))
        out[k + "_mean"] = float(np.mean(per_layer[k][mid]))
    out["aniso_max"] = float(np.max(per_layer["aniso"][mid]))
    if gs:
        out["rgs_median"] = float(np.median(gs))
        out["rgs_q25"], out["rgs_q75"] = _q(gs, 25), _q(gs, 75)
        per_layer["rgs"] = gs
    if "gate_mean" in per_head:
        out["gate_mean"] = float(np.mean(per_head["gate_mean"]))
        out["gate_frac_lt_0.1"] = float(np.mean(per_layer["gate_frac_lt_0.1"]))
    out["per_layer"] = per_layer
    out["per_head"] = per_head
    model.train()
    return out


def layer_grad_norms(model):
    """Per-block gradient L2 norm (call after backward, before clipping)."""
    res = []
    for blk in model.blocks:
        s = 0.0
        for p in blk.parameters():
            if p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum())
        res.append(math.sqrt(s))
    return res


def group_grad_norms(model):
    """Gradient L2 norm by parameter group (call after backward, before clipping): the parameters outside
    the blocks (input embedding, final norm, output head) and the parts of block 0. Logging only."""
    def norm(params):
        s = 0.0
        for p in params:
            if p.grad is not None:
                s += float(p.grad.detach().float().pow(2).sum())
        return math.sqrt(s)

    b0 = model.blocks[0]
    at = b0.attn
    out = {"embed": norm(model.embed.parameters()), "ln_f": norm(model.ln_f.parameters()),
           "head": norm(model.head.parameters()),
           "b0_attn": norm(at.parameters()), "b0_mlp": norm(b0.mlp.parameters()),
           "b0_ln": norm(list(b0.ln1.parameters()) + list(b0.ln2.parameters())),
           "b0_qk": norm(list(at.q.parameters()) + list(at.k.parameters())),
           "b0_vo": norm(list(at.v.parameters()) + list(at.o.parameters()))}
    gate = [p for k, p in at.named_parameters() if k.startswith("gate")]
    if gate:
        out["b0_gate"] = norm(gate)
        out["gate_all"] = norm([p for blk in model.blocks for k, p in blk.attn.named_parameters()
                                if k.startswith("gate")])
    return out


def mean_nested(xs):
    """Average a list of (nested) diag dicts / lists elementwise, ignoring NaN."""
    if isinstance(xs[0], dict):
        return {k: mean_nested([x[k] for x in xs if k in x]) for k in xs[0]}
    if isinstance(xs[0], list):
        try:
            return np.nanmean(np.array(xs, dtype=np.float64), axis=0).tolist()
        except ValueError:
            return xs[0]
    if isinstance(xs[0], bool):
        return float(np.mean(xs))
    if isinstance(xs[0], (int, float)):
        return float(np.nanmean(np.array(xs, dtype=np.float64)))
    return xs[0]


def migration_diag(model, windows, device, chunk=8, with_grad=True):
    """PROTOCOL §4.7: diagnostics averaged over len(windows)/chunk fixed val batches."""
    from .data import make_batch
    diags = []
    for i in range(0, len(windows), chunk):
        x, y = make_batch(windows[i:i + chunk], device)
        diags.append(diagnose(model, x, y, with_grad=with_grad))
    return {"diag": mean_nested([{k: v for k, v in d.items() if k != "per_head"} for d in diags]),
            "diag_per_head": mean_nested([d["per_head"] for d in diags]), "n_seq": len(windows)}
