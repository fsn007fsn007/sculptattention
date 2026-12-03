"""Geometric selection: hot keys per segment and the packed page order.

Every complete segment after the first (segment id >= 1) is packed once, from its own keys only (query-free, causal):
    [ h hot pages | c sample pages | G - h - c rest pages ]
    hot    = the 128 * h keys with the largest squared distance from the segment's mean key
    sample = a systematic sample of 128 * c of the other keys, in position order
    rest   = the remaining keys in position order, cut into pages
Every key of the segment sits in exactly one packed page. Per packed page three representatives (mean key, peak key, outlier key)
are kept; they are used by stochastic expansion to score pages.
"""
from __future__ import annotations

import torch

from .config import BN

CACHE: dict = {}      # layer id -> packed state of the current prompt


def reset_cache():
    CACHE.clear()


def euclid_scores(kseg):
    """kseg (Hkv, ns, N, D) float32 -> (Hkv, ns, N): squared distance of each key from its segment's mean key."""
    dk = kseg - kseg.mean(2, keepdim=True)
    return (dk * dk).sum(-1)


def fresh_entry(lid, cache, cfg, c0, **fields):
    """Cache entry for this layer. It is reset when a new prompt starts (c0 = 0), when the config changed, or when it holds more
    segments than can precede this call (stale from another prompt)."""
    sig = (cfg["G"], cfg["h"], cfg["c"], cfg["sal"])
    N = BN * cfg["G"]
    st = cache.get(lid)
    if st is None or c0 == 0 or st.get("cfg") != sig or st["n"] > max(0, (c0 * BN) // N - 1):
        st = dict(cfg=sig, n=0, s=0, **fields)
        cache[lid] = st
    return st


def pick(score, h, c, off):
    """score (Hkv, ns, N); off (Hkv, ns) long offsets in [0, s). -> hot (Hkv, ns, 128h) sorted, cold (Hkv, ns, 128c) sorted, s."""
    Hkv, ns, N = score.shape; nh = BN * h; dev = score.device
    hot = score.topk(nh, dim=-1).indices.sort(-1).values
    s = (N - nh) // (BN * c)
    assert s * BN * c == N - nh, "(G - h) / c must be an integer"
    key = torch.arange(N, device=dev, dtype=torch.float32).expand(Hkv, ns, N).clone()
    key = torch.nan_to_num(key, nan=0.0, posinf=1e30, neginf=-1e30)                  # only hot keys may sit at +inf
    key.scatter_(-1, hot, float("inf"))                                              # hot keys last
    order = key.argsort(dim=-1, stable=True)[..., :N - nh]                           # cold keys in position order
    cols = off[..., None] + s * torch.arange(BN * c, device=dev)
    cold = order.gather(-1, cols).sort(-1).values
    return hot, cold, s


def _offsets(lid, sig, Hkv, s, dev):
    kap = torch.arange(Hkv, device=dev)[:, None]
    return ((lid * 131 + sig[None] * 17 + kap * 7) % max(s, 1)).long()


def page_summaries(kb):
    """kb (Hkv, nb, BN, D) -> (Hkv, nb, 3, D): mean key, peak key (max k . mean), outlier key (max |k - mean|^2) of every page."""
    if kb.shape[1] > 128:
        return tuple(torch.cat(t, 1) for t in zip(*[page_summaries(kb[:, a:a + 128]) for a in range(0, kb.shape[1], 128)]))
    x = kb.float()
    mu = x.mean(2)
    pk = torch.gather(x, 2, (x * mu[:, :, None]).sum(-1).argmax(2)[:, :, None, None].expand(-1, -1, 1, x.shape[-1]))[:, :, 0]
    ot = torch.gather(x, 2, ((x - mu[:, :, None]) ** 2).sum(-1).argmax(2)[:, :, None, None].expand(-1, -1, 1, x.shape[-1]))[:, :, 0]
    return (torch.stack([mu, pk, ot], 2).to(kb.dtype),)


def pack(k, c0, lid, cfg):
    """Extend CACHE[lid] with every complete segment (id >= 1) of k not packed yet.
    perm (Hkv, n*N): global key index in packed order; reps (Hkv, n*G, 3, D): per packed page summaries.
    k (Hkv, S2, D) holds all keys of the prompt up to the end of the current call; the call's query rows start at page c0."""
    G, h, c = cfg["G"], cfg["h"], cfg["c"]; N = BN * G
    Hkv, S2, D = k.shape; dev = k.device
    st = fresh_entry(lid, CACHE, cfg, c0, perm=None, reps=None)
    n_tot = S2 // N - 1
    if n_tot <= st["n"]:
        return st
    a = (st["n"] + 1) * N; b = (n_tot + 1) * N; ns = n_tot - st["n"]
    sig = torch.arange(st["n"] + 1, n_tot + 1, device=dev)
    kseg = k[:, a:b].reshape(Hkv, ns, N, D).float()
    score = euclid_scores(kseg)
    s = (G - h) // c
    hot, cold, s = pick(score, h, c, _offsets(lid, sig, Hkv, s, dev))
    taken = torch.zeros(Hkv, ns, N, dtype=torch.bool, device=dev)
    taken.scatter_(-1, hot, True)
    taken.scatter_(-1, cold, True)
    key = taken.long() * N + torch.arange(N, device=dev)
    rest = key.argsort(dim=-1)[..., :N - BN * (h + c)]                               # not taken, in position order
    loc = torch.cat([hot, cold, rest], -1)                                           # (Hkv, ns, N) local index
    kp = torch.gather(k[:, a:b].reshape(Hkv, ns, N, D), 2, loc[..., None].expand(-1, -1, -1, D)).reshape(Hkv, ns * G, BN, D)
    reps = page_summaries(kp)[0]                                                     # (Hkv, ns*G, 3, D)
    perm = (loc + (a + torch.arange(ns, device=dev) * N)[None, :, None]).reshape(Hkv, ns * N)
    st["perm"] = perm if st["perm"] is None else torch.cat([st["perm"], perm], 1)
    st["reps"] = reps if st["reps"] is None else torch.cat([st["reps"], reps], 1)
    st["n"] = n_tot; st["s"] = s
    return st
