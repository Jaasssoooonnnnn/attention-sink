"""Llama-style decoder (pre-norm RMSNorm, RoPE, SwiGLU) with a switchable attention formula.

attn in {softmax, gated, softpick, vscale}; everything else is shared. See PROTOCOL.md §1.
"""
import contextlib
import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN_TYPES = ("softmax", "gated", "softpick", "vscale")


@dataclass
class ModelConfig:
    vocab_size: int = 50304        # GPT-2 50257 + BOS(50257) + padding
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1536               # SwiGLU hidden width before parameter matching
    attn: str = "softmax"
    gate_mode: str = "learned"     # gated only: learned | frozen (W_theta fixed at init) |
                                   # const (input-independent learnable gate sigma(b), b per head and dim;
                                   # 2505.06708 Table 4 row 6) |
                                   # head (one query-dependent scalar gate per head, sigma(w_h . x);
                                   # HYPOTHESES v1.9 §C2)
    out_gate: bool = False         # softpick only: put the gated arm's learned gate (2505.06708 G1) on the
                                   # head outputs as well (HYPOTHESES appendix H)
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.02
    softpick_eps: float = 1e-6
    vscale_sigma: float = 0.02     # C = d_model * d_head * sigma^2 * exp(theta), paper eq. in §5.1
    match_params: bool = True      # gated: shrink d_ff by round(d_model/3) to offset the d_model^2 gate
    qk_norm: bool = False          # per-head RMSNorm on q and k before RoPE (robustness grid only)
    force_explicit: bool = False   # use the explicit attention path even where SDPA applies (path control)
    explicit_fp32_scores: bool = False  # explicit path: compute QK^T and the probabilities with autocast off
                                        # (otherwise bf16 autocast rounds the logits)

    @property
    def d_head(self):
        return self.d_model // self.n_heads

    def effective_d_ff(self):
        if self.attn == "gated" and self.gate_mode == "head" and self.match_params:
            return self.d_ff - round(self.n_heads / 3)     # offsets the d_model x n_heads gate
        if self.attn == "gated" and self.gate_mode != "const" and self.match_params:
            return self.d_ff - round(self.d_model / 3)
        if self.out_gate and self.match_params:              # same d_model^2 gate as the gated arm
            return self.d_ff - round(self.d_model / 3)
        return self.d_ff


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def rope_cache(T, d_head, base, device):
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()  # (T, d_head/2)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); rotate-half convention
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    c, s = cos[None, None], sin[None, None]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).type_as(x)


def softpick_weights(scores, mask, eps):
    """Numerically safe softpick (2504.20966 eq. 2) over the last dim.

    scores: fp32 logits; mask: bool, True = key visible. Masked keys contribute to neither
    numerator nor denominator. m is clamped at 0, which leaves the function unchanged
    (e^{-m} cancels) but avoids overflow of e^{-m} when every visible logit is negative.
    """
    s = scores.masked_fill(~mask, float("-inf"))
    m = s.amax(-1, keepdim=True).clamp(min=0.0)
    e = torch.exp(s - m) - torch.exp(-m)
    e = e.masked_fill(~mask, 0.0)
    num = F.relu(e)
    den = e.abs().sum(-1, keepdim=True) + eps
    return num / den


# Softpick abstention ablations that also reach the all-zero rows (eval only; HYPOTHESES H3).
# The published meanize_rowmass rescales rows proportionally, so a zero row stays zero, and it gives
# every non-zero row the all-row mean, which lowers the head-mean row mass by the zero-row fraction.
# Here, per (sequence, head), queries t >= 1 are split into zero rows (mass <= ZERO_ROW_TOL, the same
# threshold as diagnostics.zero_row_frac) and non-zero rows; mbar is the mean row mass over t >= 1.
# Every mode keeps sum_{t>=1} row mass, i.e. the head-mean row mass, exactly unchanged; query 0 (one
# visible key) is left as is, as it is excluded from mbar. Non-zero rows keep their pattern (scaled).
#   meanize_rowmass_all       every query gets mbar; zero rows get the shift pattern (primary)
#   meanize_rowmass_all_unif  every query gets mbar; zero rows get the uniform pattern
#   meanize_rowmass_nz        non-zero rows share one mass chosen to keep the head mean; zero rows unchanged
#   fill_zero_rows            zero rows get mbar (shift pattern); non-zero rows are scaled by one common
#                             factor, so their relative mass variation is kept
# shift pattern: softpick of the row's own logits plus one per-query constant, chosen so that the row
# mass equals the target (softpick row mass increases monotonically with a common logit shift).
SOFTPICK_ROWMASS_ABLATIONS = ("meanize_rowmass_all", "meanize_rowmass_all_unif", "meanize_rowmass_nz",
                              "fill_zero_rows")
ZERO_ROW_TOL = 1e-6


def softpick_shift_fill(z, vis, target, eps, iters=30, s_max=50.0):
    """Rows of softpick weights with row mass `target`, obtained by shifting each row's logits.
    z: (N,T) fp32 logits; vis: (N,T) bool, >= 1 visible key per row; target: (N,) in [0, 1]."""
    z = z - z.masked_fill(~vis, float("-inf")).amax(-1, keepdim=True)   # visible max = 0 -> mass 0 at shift 0
    t = target[:, None]
    lo = torch.zeros_like(t)
    hi = torch.full_like(t, s_max)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        low = softpick_weights(z + mid, vis, eps).sum(-1, keepdim=True) < t
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    W = softpick_weights(z + hi, vis, eps)
    return W / W.sum(-1, keepdim=True).clamp_min(1e-30) * t     # exact target mass


def softpick_rowmass_ablation(A, scores, mask, eps, mode):
    """A: (B,H,T,T) softpick weights; scores: their logits; mask: (T,T) bool visibility. Returns fp32."""
    assert mode in SOFTPICK_ROWMASS_ABLATIONS, mode
    B, H, T, _ = A.shape
    A = A.float()
    m = A.sum(-1)                                                  # (B,H,T)
    q = torch.zeros(T, dtype=torch.bool, device=A.device)
    q[1:] = True                                                   # queries that are ablated
    zero = (m <= ZERO_ROW_TOL) & q
    nonz = (m > ZERO_ROW_TOL) & q
    tot = (m * q).sum(-1, keepdim=True)                            # (B,H,1), preserved by every mode
    mbar = tot / max(T - 1, 1)
    if mode == "meanize_rowmass_nz":
        tgt = (tot - (m * zero).sum(-1, keepdim=True)) / nonz.sum(-1, keepdim=True).clamp_min(1)
        scale = torch.where(nonz, tgt / m.clamp_min(1e-30), torch.ones_like(m))
        return A * scale[..., None]
    if mode == "fill_zero_rows":
        alpha = (tot - zero.sum(-1, keepdim=True) * mbar) / (m * nonz).sum(-1, keepdim=True).clamp_min(1e-30)
        scale = torch.where(nonz, alpha.expand_as(m), torch.ones_like(m))
    else:
        scale = torch.where(nonz, mbar / m.clamp_min(1e-30), torch.ones_like(m))
    out = A * scale[..., None]
    if zero.any():
        vis = mask[None, None].expand(B, H, T, T)[zero]            # (N,T)
        target = mbar.expand(B, H, T)[zero]                        # (N,)
        if mode == "meanize_rowmass_all_unif":
            fill = vis.float() / vis.float().sum(-1, keepdim=True) * target[:, None]
        else:
            fill = softpick_shift_fill(scores.float()[zero], vis, target, eps)
        out[zero] = fill
    return out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        d, H, Dh = cfg.d_model, cfg.n_heads, cfg.d_head
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if cfg.attn == "gated":
            # 2505.06708 G1: head-specific elementwise sigmoid gate on the SDPA output,
            # computed from the pre-normed hidden state of the query position.
            if cfg.gate_mode == "const":   # no input dependence: one logit per (head, dim), sigma(0) = 0.5
                self.gate_logit = nn.Parameter(torch.zeros(d))
            elif cfg.gate_mode == "head":  # one scalar per head and query: how much the head speaks
                self.gate = nn.Linear(d, H, bias=False)
            else:
                self.gate = nn.Linear(d, d, bias=False)
                if cfg.gate_mode == "frozen":
                    self.gate.weight.requires_grad_(False)
        elif cfg.out_gate:
            self.gate = nn.Linear(d, d, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(Dh, cfg.norm_eps)
            self.k_norm = RMSNorm(Dh, cfg.norm_eps)
        if cfg.attn == "vscale":
            self.vscale_theta = nn.Parameter(torch.zeros(H))
            self.vscale_c0 = cfg.d_model * Dh * cfg.vscale_sigma ** 2

    def vscale(self, v):
        # v: (B, H, T, Dh). v_hat = r/(r+C) v with r = ||v||^2 (2603.17771 §5.1)
        vf = v.float()
        r = vf.pow(2).sum(-1, keepdim=True)
        C = self.vscale_c0 * torch.exp(self.vscale_theta.float())[None, :, None, None]
        return (vf * (r / (r + C))).type_as(v)

    def forward(self, x, cos, sin, rec=None, attn_mask=None, ablate=None):
        """x: normed input (B,T,d). rec: dict to record internals (forces explicit path).
        attn_mask: optional bool (T,T) visibility mask (True = visible) replacing causal (used by
        KV-eviction eval; must itself be causal). ablate: optional abstention ablation name."""
        B, T, d = x.shape
        H, Dh = self.cfg.n_heads, self.cfg.d_head
        q = self.q(x).view(B, T, H, Dh).transpose(1, 2)
        k = self.k(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.v(x).view(B, T, H, Dh).transpose(1, 2)
        if self.cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        v_raw = v
        if self.cfg.attn == "vscale":
            v = self.vscale(v)

        explicit = rec is not None or self.cfg.attn == "softpick" or self.cfg.force_explicit or (ablate is not None and ablate not in ("gate_open", "meanize_gate"))
        if not explicit:
            if attn_mask is None:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            A = None
        else:
            mask = attn_mask if attn_mask is not None else torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            fp32 = contextlib.nullcontext()
            if self.cfg.explicit_fp32_scores:   # otherwise autocast recasts this matmul to bf16
                fp32 = torch.autocast(device_type=x.device.type, enabled=False)
            with fp32:
                scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(Dh)
                if self.cfg.attn == "softpick":
                    A = softpick_weights(scores, mask, self.cfg.softpick_eps)
                    if ablate == "renorm_rows":  # force sum-to-one: remove softpick's abstention
                        A = A / A.sum(-1, keepdim=True).clamp_min(1e-9)
                    elif ablate == "meanize_rowmass":  # keep head-average row mass, drop per-query variation
                        m = A.sum(-1, keepdim=True)                                  # (B,H,T,1)
                        mbar = m[:, :, 1:].mean(2, keepdim=True)
                        A = A / m.clamp_min(1e-9) * mbar
                    elif ablate in SOFTPICK_ROWMASS_ABLATIONS:  # also reaches all-zero rows (see above)
                        A = softpick_rowmass_ablation(A, scores, mask, self.cfg.softpick_eps, ablate)
                else:
                    A = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
                    if ablate == "redirect_bos":  # remove mass on key 0 and renormalize (2606.08105)
                        A0 = A.clone()
                        A0[..., 0] = 0.0
                        A0[..., 0, 0] = 1.0  # query 0 can only see itself
                        A = A0 / A0.sum(-1, keepdim=True).clamp_min(1e-9)
                    elif ablate == "meanize_bos":  # every query gets the head-average BOS mass
                        a0 = A[..., 0:1]                                             # (B,H,T,1)
                        abar = a0[:, :, 1:].mean(2, keepdim=True)
                        rest = A[..., 1:]
                        rest = rest / rest.sum(-1, keepdim=True).clamp_min(1e-9) * (1 - abar)
                        A = torch.cat([abar.expand_as(a0), rest], dim=-1)
                        A[:, :, 0, :] = 0.0
                        A[:, :, 0, 0] = 1.0
            y = (A.to(v.dtype) @ v)
        y = y.transpose(1, 2)  # (B,T,H,Dh)
        g = None
        if self.cfg.attn == "gated":
            if self.cfg.gate_mode == "const":
                g = torch.sigmoid(self.gate_logit.float()).view(1, 1, H, Dh).expand(B, T, H, Dh)
            elif self.cfg.gate_mode == "head":
                g = torch.sigmoid(self.gate(x).float()).view(B, T, H, 1).expand(B, T, H, Dh)
            else:
                g = torch.sigmoid(self.gate(x).float()).view(B, T, H, Dh)
            if ablate == "gate_open":  # remove the gate entirely (also changes output scale)
                g = torch.ones_like(g)
            elif ablate == "meanize_gate":  # keep head/dim-average gate, drop per-query variation
                g = g.mean(1, keepdim=True).expand_as(g)
            y = (y.float() * g).type_as(y)
        elif self.cfg.out_gate:
            g = torch.sigmoid(self.gate(x).float()).view(B, T, H, Dh)
            y = (y.float() * g).type_as(y)
        out = self.o(y.reshape(B, T, d))
        if rec is not None:
            rec["A"] = A.detach()                  # (B,H,T,T) fp32
            rec["v_norm"] = v_raw.detach().float().norm(dim=-1)   # (B,H,T) pre-vscale
            rec["k_norm"] = k.detach().float().norm(dim=-1)
            rec["v_eff_norm"] = v.detach().float().norm(dim=-1)   # post-vscale
            rec["y_head"] = y.detach().float()     # (B,T,H,Dh) after gate
            if g is not None:
                rec["gate"] = g.detach()           # (B,T,H,Dh)
        return out


class MLP(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, i)
        self.ln2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg.d_model, cfg.effective_d_ff())

    def forward(self, h, cos, sin, rec=None, attn_mask=None, ablate=None):
        xa = self.ln1(h)
        if rec is not None:
            if rec.get("_grad"):
                xa.retain_grad()
            rec["attn_in"] = xa                    # post-RMSNorm attention input (R_GS site)
            rec["h_in"] = h.detach()
        a = self.attn(xa, cos, sin, rec=rec, attn_mask=attn_mask, ablate=ablate)
        h = h + a
        m = self.mlp(self.ln2(h))
        h = h + m
        if rec is not None:
            rec["attn_out_norm"] = a.detach().float().norm(dim=-1)
            rec["mlp_out_norm"] = m.detach().float().norm(dim=-1)
            rec["h_out"] = h.detach()
        return h


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.attn in ATTN_TYPES, cfg.attn
        assert cfg.gate_mode in ("learned", "frozen", "const", "head"), cfg.gate_mode
        assert not cfg.out_gate or cfg.attn == "softpick", "out_gate is defined for softpick only"
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._rope = {}
        self.reset_parameters()

    def reset_parameters(self):
        std = self.cfg.init_std
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                s = resid_std if (name.endswith("attn.o.weight") or name.endswith("mlp.w2.weight")) else std
                nn.init.normal_(p, 0.0, s)

    def rope(self, T, device):
        key = (T, str(device))
        if key not in self._rope:
            self._rope[key] = rope_cache(T, self.cfg.d_head, self.cfg.rope_base, device)
        return self._rope[key]

    def forward(self, idx, targets=None, recs=None, attn_mask=None, ablate=None, reduction="mean"):
        B, T = idx.shape
        cos, sin = self.rope(T, idx.device)
        h = self.embed(idx)
        for i, blk in enumerate(self.blocks):
            h = blk(h, cos, sin, rec=None if recs is None else recs[i], attn_mask=attn_mask, ablate=ablate)
        h = self.ln_f(h)
        logits = self.head(h)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), reduction=reduction)
        return logits, loss

    def param_groups(self, weight_decay):
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() == 2 else no_decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    def count_params(self):
        tot = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = self.embed.weight.numel() + self.head.weight.numel()
        return {"total": tot, "trainable": trainable, "non_embedding": tot - emb,
                "non_embedding_trainable": trainable - emb}
