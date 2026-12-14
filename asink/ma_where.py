"""Where the massive activations outside the first token sit (HYPOTHESES appendix D3; descriptive, eval only).

  python -m asink.ma_where --ckpt <path/final.pt> --out results/ma_where/<name>.json

fp32 forward on the appendix-D calibration batches. For every layer's residual-stream output and every
position: max|h| over dimensions ("tokmax"), the dimension it is reached in, cosine similarity to the
first token's state, and the attention the position receives as a key (mean over later queries).
An outlier position is a position >= 1 whose tokmax exceeds OUT_FACTOR x the layer's median tokmax
over positions >= 1.
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from .data import Source, make_batch, EOS_ID
from .model import GPT, ModelConfig

OUT_FACTOR = 10.0
MIN_QUERIES = 64      # attention received is read only for keys with at least this many later queries
QS = (50, 90, 99, 99.9, 99.99, 100)


@torch.no_grad()
def collect(model, batches, device):
    """Returns (arr, ids, bos): arr[k] is (L, N, T) for k in tokmax/argdim/cos0/recv/recv_max;
    ids (N, T) model inputs; bos (L, d) first-token state after each block."""
    L = len(model.blocks)
    acc = {k: [[] for _ in range(L)] for k in ("tokmax", "argdim", "cos0", "recv", "recv_max")}
    ids, bos = [], None
    model.eval()
    for w in batches:
        x, _ = make_batch(w, device)
        recs = [{} for _ in range(L)]
        model(x, recs=recs)
        T = x.shape[1]
        nq = (T - 1 - torch.arange(T, device=device)).clamp(min=1).float()   # later queries per key
        for l, rec in enumerate(recs):
            h = rec["h_out"].float()
            tm, ad = h.abs().max(-1)
            acc["tokmax"][l].append(tm.cpu().numpy())
            acc["argdim"][l].append(ad.cpu().numpy().astype(np.int16))
            acc["cos0"][l].append(F.cosine_similarity(h, h[:, :1], dim=-1).cpu().numpy())
            A = rec["A"]
            r = (A.sum(2) - A.diagonal(dim1=2, dim2=3)) / nq                 # (B,H,T), self-attention excluded
            acc["recv"][l].append(r.mean(1).cpu().numpy())
            acc["recv_max"][l].append(r.amax(1).cpu().numpy())
        if bos is None:
            bos = np.stack([rec["h_out"][0, 0].float().cpu().numpy() for rec in recs])
        ids.append(x.cpu().numpy())
        del recs
    arr = {k: np.stack([np.concatenate(v[l]) for l in range(L)]) for k, v in acc.items()}
    return arr, np.concatenate(ids), bos


def summarize(arr, ids, bos, decode=lambda t: None, n_top_tokens=15, n_top_pos=30):
    L, N, T = arr["tokmax"].shape
    pos = np.broadcast_to(np.arange(T), (N, T))
    rest = pos >= 1
    valid = rest & (pos <= T - 1 - MIN_QUERIES)
    prev = np.concatenate([np.full((N, 1), -1), ids[:, :-1]], axis=1)
    is_eot, after_eot = (ids == EOS_ID) & rest, (prev == EOS_ID) & rest
    f, med = float, lambda x: float(np.median(x)) if x.size else None
    layers = []
    for l in range(L):
        tm, cos0 = arr["tokmax"][l], arr["cos0"][l]
        m = med(tm[rest])
        thr = OUT_FACTOR * m
        O = rest & (tm > thr)
        bd = np.argsort(-np.abs(bos[l]))[:5]
        row = {"layer": l, "bos_tokmax": f(tm[:, 0].mean()), "bos_top_dims": [[int(d), f(bos[l][d])] for d in bd],
               "median": m, "thr": thr, "quantiles": {str(q): f(np.percentile(tm[rest], q)) for q in QS},
               "n_rest": int(rest.sum()), "n_out": int(O.sum()), "frac_out": f(O.sum() / rest.sum()),
               "n_gt": {str(t): int((rest & (tm > t)).sum()) for t in (100, 200, 400)},
               "cos0_median_rest": med(cos0[rest])}
        if l + 1 < L:   # the next layer's attention reads this layer's output
            rv, rmx = arr["recv"][l + 1], arr["recv_max"][l + 1]
            row["recv_next"] = {"bos": f(rv[:, 0].mean()), "rest_median": med(rv[valid]), "rest_mean": f(rv[valid].mean()),
                                "out_median": med(rv[O & valid]), "out_mean": f(rv[O & valid].mean()) if (O & valid).any() else None,
                                "bos_headmax": f(rmx[:, 0].mean()), "rest_headmax_median": med(rmx[valid]),
                                "out_headmax_median": med(rmx[O & valid])}
        for name, msk in (("eot", is_eot), ("after_eot", after_eot)):
            e = {"n": int(msk.sum()), "tokmax_median": med(tm[msk]), "tokmax_max": f(tm[msk].max()) if msk.any() else None,
                 "frac_outlier": f((O & msk).sum() / max(msk.sum(), 1)), "cos0_median": med(cos0[msk])}
            if l + 1 < L:
                e["recv_next_median"] = med(arr["recv"][l + 1][msk & valid])
            row[name] = e
        if O.any():
            ad = arr["argdim"][l]
            row["out"] = {
                "frac_is_eot": f((O & is_eot).sum() / O.sum()), "frac_after_eot": f((O & after_eot).sum() / O.sum()),
                "pos_quantiles": {str(q): f(np.percentile(pos[O], q)) for q in (0, 10, 50, 90, 100)},
                "tokmax_median": med(tm[O]), "tokmax_max": f(tm[O].max()), "cos0_median": med(cos0[O]),
                "argdim_top": [[int(d), int(c)] for d, c in Counter(ad[O].tolist()).most_common(5)],
                "frac_argdim_in_bos_top3": f(np.isin(ad[O], bd[:3]).mean()),
                "n_sequences": int(O.any(1).sum()),
                "tokens": [{"id": int(t), "str": decode(int(t)), "n_out": int(c), "n_total": int(((ids == t) & rest).sum()),
                            "frac_of_token": f(c / ((ids == t) & rest).sum()), "tokmax_median_all": med(tm[(ids == t) & rest])}
                           for t, c in Counter(ids[O].tolist()).most_common(n_top_tokens)],
                "n_token_types": int(len(set(ids[O].tolist()))),
            }
            flat = np.argsort(-np.where(O, tm, -1).ravel())[:min(n_top_pos, int(O.sum()))]
            row["out"]["top"] = [{"seq": int(i // T), "pos": int(i % T), "id": int(ids.ravel()[i]),
                                  "str": decode(int(ids.ravel()[i])), "prev": decode(int(prev.ravel()[i])),
                                  "tokmax": f(tm.ravel()[i]), "dim": int(ad.ravel()[i]), "cos0": f(cos0.ravel()[i])}
                                 for i in flat]
        layers.append(row)
    return {"n_seq": N, "seq_len": T, "out_factor": OUT_FACTOR, "n_eot": int(is_eot.sum()), "layers": layers}


def gpt2_decoder():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
    except Exception as e:   # strings are a convenience; ids are always stored
        print("[ma_where] no tokenizer:", e)
        return lambda t: None

    def dec(t):
        if t < 0:
            return None
        if t >= enc.n_vocab:
            return "<BOS>"
        return enc.decode_single_token_bytes(t).decode("utf-8", errors="replace")
    return dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.environ.get("ASINK_DATA_ROOT"))
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--calib-seed", type=int, default=1234)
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
    tr = Source(os.path.join(a.data_root or d["root"], d["main"]), "train", d["seq_len"], seed=a.calib_seed)
    wins = [tr.get(i) for i in range(a.n_seq)]     # the same sequences as the appendix-D calibration batches
    batches = [wins[i:i + a.bs] for i in range(0, a.n_seq, a.bs)]
    t0 = time.time()
    arr, ids, bos = collect(model, batches, device)
    print(f"[ma_where] forward on {ids.shape[0]} x {ids.shape[1]} tokens in {time.time() - t0:.0f}s")
    res = summarize(arr, ids, bos, gpt2_decoder())
    row = {"name": rcfg["name"], "source_group": rcfg["group"], "ckpt": os.path.abspath(a.ckpt), "ckpt_step": ck["step"],
           "attn": rcfg["model"]["attn"], "gate_mode": rcfg["model"].get("gate_mode"), "seed": rcfg.get("seed"),
           "calib_seed": a.calib_seed, "device": device.type, **res, "elapsed_s": time.time() - t0, "env": env_info()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        fh.write(json.dumps(row) + "\n")
    os.replace(a.out + ".tmp", a.out)
    for r in res["layers"]:
        print(f"[ma_where] L{r['layer']:2d} bos {r['bos_tokmax']:7.1f} median {r['median']:6.2f} max {r['quantiles']['100']:7.1f} "
              f"n_out {r['n_out']:5d} eot_frac_out {r['eot']['frac_outlier']:.2f}")
    print("[done]", a.out)


if __name__ == "__main__":
    main()
