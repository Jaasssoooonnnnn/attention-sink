"""Memmapped token sources with a fixed BOS convention and deterministic, resumable ordering.

Every sequence = [BOS] + (seq_len - 1) contiguous corpus tokens; targets are the next tokens.
The batch at step s is a pure function of (seed, s), so resuming needs only the step counter.
Documents inside a window are separated by EOS (50256), which acts as a mid-sequence delimiter.
"""
import glob
import json
import os

import numpy as np
import torch

BOS_ID = 50257
EOS_ID = 50256


class Source:
    def __init__(self, root, split, seq_len, seed):
        files = sorted(glob.glob(os.path.join(root, f"{split}_*.bin")))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin under {root}")
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.files = files
        self.span = seq_len  # corpus tokens per sequence: seq_len-1 inputs + 1 extra for the last target
        self.body = seq_len - 1
        # non-overlapping windows inside each file
        counts = [(len(m) - 1) // self.body for m in self.maps]
        self.offsets = np.cumsum([0] + counts)
        self.n = int(self.offsets[-1])
        self.seed = seed
        self._perm = None

    @property
    def perm(self):
        if self._perm is None:
            rng = np.random.default_rng(self.seed)
            self._perm = rng.permutation(self.n).astype(np.int64)
        return self._perm

    def window(self, j):
        f = int(np.searchsorted(self.offsets, j, side="right") - 1)
        start = (j - int(self.offsets[f])) * self.body
        return self.maps[f][start:start + self.body + 1]

    def get(self, ordinal, shuffle=True):
        j = int(self.perm[ordinal % self.n]) if shuffle else ordinal % self.n
        return self.window(j)

    def n_tokens(self):
        return int(sum(len(m) for m in self.maps))


def make_batch(windows, device):
    """windows: list of arrays of length body+1. Returns (x, y) with BOS prepended to x."""
    w = torch.from_numpy(np.stack([np.asarray(a, dtype=np.int64) for a in windows]))
    B, L = w.shape
    x = torch.empty(B, L, dtype=torch.long)
    x[:, 0] = BOS_ID
    x[:, 1:] = w[:, :-1]
    y = w  # target of BOS is the first corpus token
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


class TrainStream:
    """Deterministic mixture: at step s the first n_inj slots of the global batch come from the
    injected domain (if active), the rest from the main domain. Each domain keeps its own
    ordinal counter derived from s, so the main-domain order is identical across arms."""

    def __init__(self, main: Source, batch_size, inject: Source = None, inj_start=None, inj_ratio=0.0,
                 inj_stop=None):
        self.main, self.inject = main, inject
        self.B = batch_size
        self.inj_start, self.inj_ratio, self.inj_stop = inj_start, inj_ratio, inj_stop
        self.n_inj = int(round(batch_size * inj_ratio)) if inject is not None else 0

    def inj_active(self, step):
        return (self.inject is not None and self.n_inj > 0 and step >= self.inj_start
                and (self.inj_stop is None or step < self.inj_stop))

    def windows(self, step):
        # main-domain ordinal always advances by B per step, so the general-domain stream seen by an
        # injection branch is a subsequence of the parent's (same order, some slots replaced).
        if self.inj_active(step):
            k = self.n_inj
            base_inj = (step - self.inj_start) * k
            inj = [self.inject.get(base_inj + i) for i in range(k)]
            main = [self.main.get(step * self.B + i) for i in range(k, self.B)]
            return inj + main, k
        return [self.main.get(step * self.B + i) for i in range(self.B)], 0


def fixed_val_windows(src: Source, n_seq):
    """First n_seq windows of the val split in file order (no shuffle) — identical for every run."""
    return [src.get(i, shuffle=False) for i in range(n_seq)]


def long_windows(src: Source, length, n_seq):
    """Contiguous val windows giving model inputs of exactly `length` tokens (BOS + length-1)."""
    m = src.maps[0]
    out = []
    for i in range(n_seq):
        s = i * length
        if s + length > len(m):
            break
        out.append(m[s:s + length])
    return out


def load_meta(root):
    p = os.path.join(root, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}
