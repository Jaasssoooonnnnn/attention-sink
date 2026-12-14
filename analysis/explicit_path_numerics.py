"""Offline numerics: why is the explicit attention path less stable than SDPA at high LR?

No training. One causal attention head-group (T=1024, Dh=64, the M-model shape) on synthetic
bf16 q/k/v/dO whose logit scale is swept to cover the entropy collapse seen in the high-LR runs
(results/stability*/: mean attention entropy 0.27 -> 0.05 -> 0.01 nats at steps 200/300/500 for
LR 8e-3 + warmup 200, on both paths). Every path gets the same bf16 inputs; errors are measured
against an fp64 evaluation of the same math on those inputs.

Paths (CUDA autocast(bf16) semantics are emulated with explicit casts, since the CPU autocast
op lists differ: on CUDA `matmul` runs in bf16 and returns bf16, `softmax` runs in fp32):
  kernel      FlashAttention-style numerics: S = QK^T in fp32 (fp32 accumulate, never rounded),
              softmax fp32, P -> bf16 for P@V, backward dP = dO V^T in fp32, D = rowsum(dO*O).
  sdpa_cpu    F.scaled_dot_product_attention on bf16 CPU tensors (cross-check of `kernel`).
  explicit    asink/model.py explicit branch as it actually runs under autocast: the
              `q.float() @ k.float()` is re-cast to bf16 by autocast, so S is rounded to bf16
              BEFORE softmax; softmax fp32; A.to(bf16) @ v -> bf16; backward dP rounded to bf16.
  E1_fp32S    explicit with S truly in fp32 (QK^T outside autocast)       -- one change
  E2_fp32dP   explicit with P@V accumulated and differentiated in fp32    -- one change
              (forward output is identical up to the final bf16 rounding; only dP changes)
  E3_fp32P    explicit with P not rounded to bf16 before P@V (fp32 P@V)   -- one change
  E1+E2       both of the above.

Usage: python analysis/explicit_path_numerics.py [--out results/explicit_numerics/numerics.json]
"""
import argparse
import json
import math
import os
import platform

import torch
import torch.nn.functional as F

T, DH, H = 1024, 64, 4
SCALE = 1.0 / math.sqrt(DH)          # = 1/8, exact in bf16
BF = torch.bfloat16


def make_inputs(sigma, offset, seed):
    """bf16 q, k, v, dO of shape (H, T, DH). Logits s = q.k/8 have per-row std ~sigma and a
    shared additive offset ~`offset` (a common key direction, as keys in trained models share a
    large mean component; softmax is invariant to it, bf16 rounding of S is not)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(H, T, DH, generator=g, dtype=torch.float64) * sigma
    k = torch.randn(H, T, DH, generator=g, dtype=torch.float64)
    if offset:
        u = torch.randn(H, 1, DH, generator=g, dtype=torch.float64)
        u = u / u.norm(dim=-1, keepdim=True)
        a = math.sqrt(offset / SCALE)  # (a u).(a u) * SCALE = offset
        q = q + a * u
        k = k + a * u
    v = torch.randn(H, T, DH, generator=g, dtype=torch.float64)
    do = torch.randn(H, T, DH, generator=g, dtype=torch.float64)
    return [t.to(BF) for t in (q, k, v, do)]


MASK = torch.ones(T, T, dtype=torch.bool).tril()


def ref_path(q, k, v, do):
    q, k, v = (t.double().requires_grad_() for t in (q, k, v))
    s = (q @ k.transpose(-1, -2)) * SCALE
    p = torch.softmax(s.masked_fill(~MASK, float("-inf")), -1)
    o = p @ v
    o.backward(do.double())
    ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)
    smax = s.masked_fill(~MASK, float("-inf")).amax(-1)
    return o.detach(), q.grad, k.grad, v.grad, {
        "entropy_mean": ent[:, 1:].mean().item(),
        "abs_logit_max": s.detach().masked_fill(~MASK, 0).abs().amax().item(),
        "row_max_logit_mean": smax[:, 1:].mean().item(),
    }


def kernel_path(q, k, v, do):
    """Manual FlashAttention-2 numerics (fwd + bwd), fp32 internals, bf16 I/O."""
    qf, kf, vf, dof = (t.float() for t in (q, k, v, do))
    s = (qf @ kf.transpose(-1, -2)) * SCALE                       # fp32, never rounded
    p = torch.softmax(s.masked_fill(~MASK, float("-inf")), -1)    # fp32
    pb = p.to(BF).float()
    o = (pb @ vf).to(BF)
    dv = (pb.transpose(-1, -2) @ dof).to(BF)
    dp = dof @ vf.transpose(-1, -2)                               # fp32
    dd = (dof * o.float()).sum(-1, keepdim=True)                  # D = rowsum(dO * O)
    ds = p * (dp - dd) * SCALE
    dsb = ds.to(BF).float()
    dq = (dsb @ kf).to(BF)
    dk = (dsb.transpose(-1, -2) @ qf).to(BF)
    return o, dq, dk, dv


def sdpa_cpu_path(q, k, v, do):
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o.backward(do)
    return o.detach(), q.grad, k.grad, v.grad


def explicit_path(q, k, v, do, fp32_scores=False, fp32_dp=False, fp32_p=False):
    """asink/model.py explicit branch under CUDA autocast(bf16), with optional single fixes."""
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    if fp32_scores:
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(DH)   # truly fp32
    else:
        s = (q @ k.transpose(-1, -2)) / math.sqrt(DH)   # autocast: bf16 matmul -> bf16 output
    a = torch.softmax(s.float().masked_fill(~MASK, float("-inf")), dim=-1)  # autocast: fp32 softmax
    if fp32_p:
        o = (a @ v.float()).to(BF)
    elif fp32_dp:
        o = (a.to(BF).float() @ v.float()).to(BF)      # same forward, fp32 dP in backward
    else:
        o = a.to(BF) @ v                               # bf16 matmul: dP = dO V^T rounded to bf16
    o.backward(do)
    return o.detach(), q.grad, k.grad, v.grad


PATHS = {
    "kernel": kernel_path,
    "sdpa_cpu": sdpa_cpu_path,
    "explicit": explicit_path,
    "E1_fp32S": lambda *a: explicit_path(*a, fp32_scores=True),
    "E2_fp32dP": lambda *a: explicit_path(*a, fp32_dp=True),
    "E3_fp32P": lambda *a: explicit_path(*a, fp32_p=True),
    "E1+E2": lambda *a: explicit_path(*a, fp32_scores=True, fp32_dp=True),
}


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-300)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explicit_numerics/numerics.json")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    grid = [(s, 0.0) for s in (1, 2, 4, 8, 16, 32, 64, 128)] + [(s, c) for s in (4, 8, 16) for c in (32, 128)]
    rows = []
    for sigma, offset in grid:
        for seed in range(args.seeds):
            q, k, v, do = make_inputs(sigma, offset, seed)
            o_r, dq_r, dk_r, dv_r, st = ref_path(q, k, v, do)
            row = {"sigma": sigma, "offset": offset, "seed": seed, **st}
            for name, fn in PATHS.items():
                o, dq, dk, dv = fn(q, k, v, do)
                row[name] = {"O": rel(o, o_r), "dQ": rel(dq, dq_r), "dK": rel(dk, dk_r),
                             "dV": rel(dv, dv_r), "cos_dQ": cos(dq, dq_r), "cos_dK": cos(dk, dk_r)}
            rows.append(row)
            print(f"sigma={sigma:>3} off={offset:>5.0f} seed={seed} H={st['entropy_mean']:.3f} "
                  f"|s|max={st['abs_logit_max']:.0f}  " + "  ".join(
                      f"{n}:dQ={row[n]['dQ']:.3g}" for n in ("kernel", "explicit", "E1_fp32S", "E2_fp32dP", "E1+E2")),
                  flush=True)
    # aggregate over seeds
    agg = []
    for sigma, offset in grid:
        rs = [r for r in rows if r["sigma"] == sigma and r["offset"] == offset]
        a = {"sigma": sigma, "offset": offset,
             "entropy_mean": sum(r["entropy_mean"] for r in rs) / len(rs),
             "abs_logit_max": sum(r["abs_logit_max"] for r in rs) / len(rs)}
        for name in PATHS:
            a[name] = {m: sum(r[name][m] for r in rs) / len(rs) for m in rs[0][name]}
        agg.append(a)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"env": {"torch": torch.__version__, "platform": platform.platform(),
                           "T": T, "Dh": DH, "H": H, "seeds": args.seeds},
                   "rows": rows, "agg": agg}, f, indent=1)
    for metric in ("O", "dQ", "dK", "dV"):
        print(f"\nrel. L2 error of {metric} vs fp64, mean over {args.seeds} seeds")
        print(f"{'sigma':>5} {'off':>4} {'H(nats)':>8} {'|s|max':>6} | " + " ".join(f"{n:>9}" for n in PATHS))
        for a in agg:
            print(f"{a['sigma']:>5} {a['offset']:>4.0f} {a['entropy_mean']:>8.3f} {a['abs_logit_max']:>6.0f} | "
                  + " ".join(f"{a[n][metric]:>9.2e}" for n in PATHS))

if __name__ == "__main__":
    main()
