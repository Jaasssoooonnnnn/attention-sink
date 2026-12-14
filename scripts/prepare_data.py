"""Build the shared pre-tokenized corpus (GPT-2 BPE, uint16, EOS-separated documents).

Layout written under --out (default data):
  fineweb_edu/train_XXX.bin, fineweb_edu/val_000.bin, fineweb_edu/meta.json
  code_python/train_XXX.bin,  code_python/val_000.bin,  code_python/meta.json

No BOS is written; each research line adds its own sequence convention at load time.
Raw downloads go to --tmp and are deleted after each file is tokenized.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HF = "https://huggingface.co/datasets"
SOURCES = {
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "files": [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)],
        "format": "parquet",
        "field": "text",
        "val_file": 13,  # held-out file; only its first val_tokens are kept
    },
    "code_python": {
        "repo": "codeparrot/codeparrot-clean",
        "files": [f"file-{i:012d}.json.gz" for i in range(1, 5)],  # ~1.4B train tokens
        "format": "jsonl.gz",
        "field": "content",
        "val_file": 3,
    },
}
EOT = 50256

_enc = None


def _tok(texts):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    out = _enc.encode_ordinary_batch(texts)
    flat = []
    for ids in out:
        flat.extend(ids)
        flat.append(EOT)
    return np.asarray(flat, dtype=np.uint16)


def iter_docs(path, fmt, field, batch=2000):
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch, columns=[field]):
            yield rb.column(0).to_pylist()
    else:
        buf = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                buf.append(json.loads(line)[field])
                if len(buf) == batch:
                    yield buf
                    buf = []
        if buf:
            yield buf


def download(repo, fname, dst):
    url = f"{HF}/{repo}/resolve/main/{fname}"
    tmp = dst + ".part"
    for attempt in range(5):
        r = subprocess.run(["curl", "-sSL", "--fail", "-o", tmp, url])
        if r.returncode == 0:
            os.replace(tmp, dst)
            return
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(name, out_root, tmp_root, workers, val_tokens, max_files):
    spec = SOURCES[name]
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"files": {}}
    files = spec["files"][:max_files] if max_files else spec["files"]
    val_idx = spec["val_file"] if spec["val_file"] < len(files) else len(files) - 1
    with Pool(workers) as pool:
        for i, fname in enumerate(files):
            is_val = i == val_idx
            out_name = "val_000.bin" if is_val else f"train_{i:03d}.bin"
            out_path = os.path.join(out_dir, out_name)
            if out_name in meta["files"] and os.path.exists(out_path):
                print(f"[{name}] skip {out_name} (done)", flush=True)
                continue
            raw = os.path.join(tmp_root, os.path.basename(fname))
            t0 = time.time()
            if not os.path.exists(raw):
                download(spec["repo"], fname, raw)
            t1 = time.time()
            n = 0
            with open(out_path + ".part", "wb") as fo:
                for arr in pool.imap(_tok, iter_docs(raw, spec["format"], spec["field"]), chunksize=1):
                    if is_val and n + len(arr) > val_tokens:
                        arr = arr[: val_tokens - n]
                    fo.write(arr.tobytes())
                    n += len(arr)
                    if is_val and n >= val_tokens:
                        break
            os.replace(out_path + ".part", out_path)
            os.remove(raw)
            meta["files"][out_name] = {"source": fname, "n_tokens": int(n), "sha256": sha256(out_path)}
            meta.update(repo=spec["repo"], tokenizer="gpt2 (tiktoken)", dtype="uint16", eot=EOT,
                        bos_in_files=False, doc_separator="eot appended after every document")
            json.dump(meta, open(meta_path, "w"), indent=1)
            print(f"[{name}] {out_name}: {n/1e6:.1f}M tokens, dl {t1-t0:.0f}s, tok {time.time()-t1:.0f}s", flush=True)
    meta["n_train_tokens"] = sum(v["n_tokens"] for k, v in meta["files"].items() if k.startswith("train"))
    meta["n_val_tokens"] = sum(v["n_tokens"] for k, v in meta["files"].items() if k.startswith("val"))
    json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--tmp", default="data/_tmp")
    ap.add_argument("--sources", default="fineweb_edu,code_python")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--val_tokens", type=int, default=20_000_000)
    ap.add_argument("--max_files", type=int, default=0)
    a = ap.parse_args()
    for s in a.sources.split(","):
        build(s, a.out, a.tmp, a.workers, a.val_tokens, a.max_files)
    print("done", file=sys.stderr)
