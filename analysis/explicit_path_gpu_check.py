"""GPU confirmation for analysis/explicit_path_numerics.py (no training; ~1 min on one GPU).

Runs the explicit attention code from asink/model.py (softmax and softpick, copied verbatim)
under CUDA autocast(bf16), eager and torch.compile, and compares O and dQ with an fp64
reference on the same bf16 inputs. Also runs the SDPA kernel and the candidate fix
(QK^T + probabilities computed with autocast disabled, i.e. truly in fp32).

  CUDA_VISIBLE_DEVICES=<n> python analysis/explicit_path_gpu_check.py
Output of the 2026-10-19 run (H20): results/explicit_numerics/gpu_check_h20.txt
"""
import math

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True   # as in asink/train.py
torch.backends.cudnn.allow_tf32 = True
DEV = "cuda"
B, H, T, DH = 2, 12, 1024, 64


def softpick_weights(scores, mask, eps):        # verbatim asink/model.py
    s = scores.masked_fill(~mask, float("-inf"))
    m = s.amax(-1, keepdim=True).clamp(min=0.0)
    e = torch.exp(s - m) - torch.exp(-m)
    e = e.masked_fill(~mask, 0.0)
    return F.relu(e) / (e.abs().sum(-1, keepdim=True) + eps)


def explicit(q, k, v, attn="softmax", fp32_scores=False):
    """asink/model.py explicit branch; fp32_scores=True is the candidate fix."""
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    with torch.autocast("cuda", enabled=not fp32_scores):   # enabled=True keeps the outer autocast
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(DH)
        if attn == "softpick":
            A = softpick_weights(scores, mask, 1e-6)
        else:
            A = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return A.to(v.dtype) @ v


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def ref(q, k, v, do, attn):
    qd, kd, vd = (t.double().requires_grad_() for t in (q, k, v))
    m = torch.ones(T, T, dtype=torch.bool, device=DEV).tril()
    s = (qd @ kd.transpose(-1, -2)) / math.sqrt(DH)
    A = softpick_weights(s, m, 1e-6) if attn == "softpick" else torch.softmax(s.masked_fill(~m, float("-inf")), -1)
    o = A @ vd
    o.backward(do.double())
    return o.detach(), qd.grad


def rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


def main():
    print("torch", torch.__version__, torch.cuda.get_device_name())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.ones(4, 4, device=DEV)
        print("dtype of x.float() @ x.float() under autocast(bf16):", (x.float() @ x.float()).dtype)
    for attn in ("softmax", "softpick"):
        paths = [("explicit", lambda a, b, c: explicit(a, b, c, attn)),
                 ("explicit_fp32S", lambda a, b, c: explicit(a, b, c, attn, fp32_scores=True))]
        if attn == "softmax":
            paths = [("sdpa", sdpa)] + paths
        for sigma in (4, 32, 128):   # logit std; H(nats) ~ 2.0 / 0.16 / 0.04 (see numerics.json)
            g = torch.Generator(device=DEV).manual_seed(0)
            q = (torch.randn(B, H, T, DH, device=DEV, generator=g) * sigma).bfloat16()
            k, v, do = (torch.randn(B, H, T, DH, device=DEV, generator=g).bfloat16() for _ in range(3))
            o_r, dq_r = ref(q, k, v, do, attn)
            line = f"{attn:>8} sigma={sigma:>3}"
            for name, fn in paths:
                for comp in (False, True):
                    f = torch.compile(fn) if comp else fn
                    qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = f(qq, kk, vv)
                    o.backward(do)
                    line += f" | {name}{'[compile]' if comp else ''} O={rel(o, o_r):.2e} dQ={rel(qq.grad, dq_r):.2e}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
