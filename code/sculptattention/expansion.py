"""Stochastic expansion: a seeded random share of the units reads extra pages chosen by query-page score.

A unit is one KV head x one 128-row query tile. In every layer call a random fraction f of the units (those with at least one
packed segment before their local window) is marked; the choice is seeded with lid * 100003 + c0. A marked unit reads, in addition
to header, hot pages and local window, its top min(round(x * (t + 1)), used * (G - h)) pages (t = tile page index), ranked by
the query-page score. The score uses three representatives per packed page (mean / peak / outlier key) and three per unit
(mean / peak / outlier query over its 128 rows x all query heads of the group); pages that involve a peak or an outlier
representative form two channels that are merged round-robin.
"""
from __future__ import annotations

import math

import torch

PEAK_PAIRS = ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1))
OUT_PAIRS = ((0, 2), (2, 0), (2, 2), (2, 1), (1, 2))


def qgroup(q, Hkv):
    """q (Hq, T, D) -> (Hkv, QB, G6*BN, D): all rows of all query heads of a KV group per query tile."""
    Hq, T, D = q.shape; G = Hq // Hkv; QB = T // 128
    return q.view(Hkv, G, QB, 128, D).permute(0, 2, 1, 3, 4).reshape(Hkv, QB, G * 128, D)


def query_summaries(xs):
    """xs (n, R, D) query vectors of n units -> (n, 3, D) float32: mean, peak (max x . mean), outlier (max |x - mean|^2)."""
    out = []
    for a in range(0, xs.shape[0], 32):
        x = xs[a:a + 32].float(); mu = x.mean(1)
        pk = torch.gather(x, 1, (x * mu[:, None]).sum(-1).argmax(1)[:, None, None].expand(-1, 1, x.shape[-1]))[:, 0]
        ot = torch.gather(x, 1, ((x - mu[:, None]) ** 2).sum(-1).argmax(1)[:, None, None].expand(-1, 1, x.shape[-1]))[:, 0]
        out.append(torch.stack([mu, pk, ot], 1))
    return torch.cat(out, 0) if out else xs.new_zeros(0, 3, xs.shape[-1]).float()


def quantile_mask(score, used, f):
    """Top f of the units with used > 0, per KV head group (row of score). score (Hkv, QB), used (QB,)."""
    ok = (used > 0)[None].expand_as(score)
    if f >= 1.0:
        return ok.clone()
    need = torch.zeros_like(ok)
    if f <= 0.0:
        return need
    for kap in range(score.shape[0]):
        v = score[kap][ok[kap]]
        if v.numel() == 0:
            continue
        kth = max(1, int(math.ceil(f * v.numel())))
        thr = v.topk(kth).values[-1]
        need[kap] = ok[kap] & (score[kap] >= thr)
    return need


def expansion_units(Hkv, QB, used, lid, c0, cfg, dev):
    """Boolean (Hkv, QB): units that receive expansion pages. sig 'R' = seeded random fraction f; sig 'ALL' = every unit."""
    umax = int(used.max())
    if umax == 0:
        return torch.zeros(Hkv, QB, dtype=torch.bool, device=dev)
    if cfg["sig"] == "ALL":
        return quantile_mask(torch.zeros(Hkv, QB, device=dev), used, 1.0)
    g = torch.Generator().manual_seed(int(lid) * 100003 + int(c0))
    return quantile_mask(torch.rand(Hkv, QB, generator=g).to(dev), used, cfg["f"])


def choose_pages(q, st, p, cfg, Hkv, units, x_u, chunk=128):
    """Scores only `units` (Hkv, QB) bool. -> sel (Hkv, QB, kx) packed page ids by priority (rows of unscored units unused)."""
    G, h = cfg["G"], cfg["h"]; dev = q.device
    used = p["used"]; QB = used.numel(); umax = int(used.max()); P2 = G * umax
    kx = int(x_u.max()) if x_u.numel() else 0
    kk = max(kx, 1)
    sel = torch.zeros(Hkv, QB, kk, dtype=torch.long, device=dev)
    if umax == 0 or kx == 0:
        return sel[..., :kx]
    xs = qgroup(q, Hkv); kr = st["reps"][:, :P2]; D = kr.shape[-1]
    pg = torch.arange(P2, device=dev); slots = torch.arange(min(kk, P2), device=dev); big = 1 << 40
    for kap in range(Hkv):
        idx = units[kap].nonzero()[:, 0]
        for a in range(0, idx.numel(), chunk):
            ti = idx[a:a + chunk]; n = ti.numel()
            r3 = query_summaries(xs[kap, ti])                                        # (n, 3, D)
            s = (r3.reshape(n * 3, D) @ kr[kap].reshape(P2 * 3, D).float().T).view(n, 3, P2, 3)
            cand = ((pg % G) >= h)[None] & ((pg[None] // G) < used[ti, None])         # (n, P2): non-hot pages of usable segments
            chs = [torch.stack([s[:, qi, :, ki] for qi, ki in pairs], 0).amax(0).masked_fill(~cand, float("-inf"))
                   for pairs in (PEAK_PAIRS, OUT_PAIRS)]
            pr = torch.full((n, P2), big, dtype=torch.long, device=dev)
            for i, ch in enumerate(chs):
                ix = ch.topk(slots.numel(), dim=-1).indices
                pr.scatter_reduce_(-1, ix, (2 * slots + i).expand_as(ix).contiguous(), reduce="amin")
            e = (-pr.float()).masked_fill(~cand, float("-inf"))
            sel[kap, ti] = e.topk(kx, dim=-1).indices
    return sel[..., :kx]
