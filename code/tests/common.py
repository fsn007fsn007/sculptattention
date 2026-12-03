"""Shared helpers for the CPU tests (random tensors and token ids with planted repeated n-grams)."""
import numpy as np
import torch

BN = 128


def make_qkv(T, Hq=4, Hkv=2, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(Hkv, T, D, generator=g) * 0.6 + torch.randn(Hkv, 1, D, generator=g)
    for j in range(0, T - 3 * BN, 613):                      # a few outlier keys
        k[:, j] += torch.randn(Hkv, D, generator=g) * 3.0
    v = torch.randn(Hkv, T, D, generator=g)
    q = torch.randn(Hq, T, D, generator=g) * 0.7 + torch.randn(Hq, 1, D, generator=g) * 0.5
    return q, k, v, D ** -0.5


def planted_ids(n, seed=0, vocab=32000, reps=40, plen=14):
    """Random token ids; `reps` phrases are copied 1-2 times further ahead (1..2 earlier occurrences of their 6-grams)."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, vocab, n)
    for _ in range(reps):
        s0 = int(rng.integers(int(0.2 * n), int(0.4 * n))); src = ids[s0:s0 + plen].copy()
        for _c in range(int(rng.integers(1, 3))):
            d = int(rng.integers(max(int(0.5 * n) - 3000, plen), n - 3 * plen))
            ids[d:d + plen] = src
    return ids


def sparse_rows(T):
    """Rows handled by the sparse path of a single call (everything before the dense tail), a whole number of tiles."""
    return (T - 2048) // BN * BN
