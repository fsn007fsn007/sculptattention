"""Structural linking: far pages chosen from repeats of token-id n-grams (query-free, causal at tile level).

For query tile t, every NG-gram ending inside the tile is looked up among the earlier positions of the same prompt
(occurrence start >= header, occurrence end < start of the tile's local window). An n-gram with 1..RMAX earlier occurrences
contributes the pages that hold those occurrences (per KV head, through the inverse of the packed order). Hot pages are
dropped (they are read anyway); rarer n-grams come first, then more recent occurrences. At most
XL = min(max(8, ceil(XLINK * (t + 1))), used * (G - h)) distinct pages per unit are kept.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import BN

_TABLES: dict = {}


class LinkTab:
    """Sorted (n-gram id, end position) composite array of one prompt for one NG; per-tile lookups are cached."""

    def __init__(self, ids, NG, RMAX):
        ids = np.asarray(ids, dtype=np.int64); n = ids.size
        self.n, self.NG, self.RMAX, self.M = n, NG, RMAX, n + 1
        hsh = np.zeros(max(0, n - NG + 1), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for j in range(NG):                                  # polynomial hash of ids[e-NG+1..e], position-dependent weights
                x = ids[j:n - NG + 1 + j].astype(np.uint64)      # j-th token of the n-gram ending at e = NG-1+i
                x = (x + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
                x ^= x >> np.uint64(29)
                hsh = hsh * np.uint64(0x100000001B3) + x
                hsh ^= hsh >> np.uint64(31)
        self.gid = np.full(n, -1, dtype=np.int64)               # gid[e] = dense n-gram id of the NG-gram ENDING at e
        if hsh.size:
            _, inv = np.unique(hsh, return_inverse=True)
            self.gid[NG - 1:] = inv
        valid = np.nonzero(self.gid >= 0)[0]
        self.comp = np.sort(self.gid[valid] * self.M + valid)
        self.cache = {}

    def tile(self, t, Lp, G):
        """Ordered (priority) distinct occurrence END positions for query tile t whose local window starts at page Lp."""
        key = (t, Lp, G)
        r = self.cache.get(key)
        if r is not None:
            return r
        lo_end = G * BN + self.NG - 1                            # occurrence start >= G*128 (header segment excluded)
        limit = Lp * BN                                          # occurrence end < Lp*128 (inside packed far segments)
        es = np.arange(max(t * BN, self.NG - 1), min((t + 1) * BN, self.n))
        r = np.zeros(0, dtype=np.int64)
        if es.size and limit > lo_end:
            g = self.gid[es]
            a = np.searchsorted(self.comp, g * self.M + lo_end, "left"); b = np.searchsorted(self.comp, g * self.M + limit, "left")
            cnt = b - a
            ok = (cnt >= 1) & (cnt <= self.RMAX)
            if ok.any():
                a, cnt = a[ok], cnt[ok]
                tot = int(cnt.sum())
                idx = np.repeat(a, cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
                pos = self.comp[idx] % self.M; c = np.repeat(cnt, cnt)
                order = np.lexsort((-pos, c))                    # rarer first (count), then more recent
                pos = pos[order]
                _, first = np.unique(pos, return_index=True)
                r = pos[np.sort(first)]
        self.cache[key] = r
        return r


def link_tables(prompt_ids, NG, RMAX):
    """Host n-gram hashing once per prompt; cached by (object id, length, cheap checksum, NG, RMAX)."""
    ids = np.asarray(prompt_ids)
    key = (id(prompt_ids), ids.size, int(ids[::max(1, ids.size // 257)].astype(np.int64).sum()), NG, RMAX)
    tab = _TABLES.get(key)
    if tab is None:
        if len(_TABLES) > 4:
            _TABLES.clear()
        tab = _TABLES[key] = LinkTab(ids, NG, RMAX)
    return tab


def choose_link(st, p, cfg, Hkv, c0, QB, prompt_ids):
    """-> sel (Hkv, QB, kx) packed page ids by priority, x_u (Hkv, QB) number of valid pages (<= XL)."""
    G, h = cfg["G"], cfg["h"]; N = BN * G; dev = st["perm"].device
    NG, RMAX, XLINK = cfg.get("NG", 6), cfg.get("RMAX", 16), cfg.get("XLINK", 0.03)
    used = p["used"]; umax = int(used.max())
    if umax == 0:
        return torch.zeros(Hkv, QB, 0, dtype=torch.long, device=dev), torch.zeros(Hkv, QB, dtype=torch.long, device=dev)
    tab = link_tables(prompt_ids, NG, RMAX)
    used_h = used.cpu().tolist(); Lp_h = p["Lp"].cpu().tolist()
    lists = [tab.tile(c0 + i, Lp_h[i], G) if used_h[i] > 0 else np.zeros(0, dtype=np.int64) for i in range(QB)]
    C = max(1, max(len(x) for x in lists))
    pos = np.full((QB, C), -1, dtype=np.int64)
    for i, x in enumerate(lists):
        pos[i, :len(x)] = x
    posg = torch.from_numpy(pos).to(dev)
    perm = st["perm"][:, :umax * N]
    inv = torch.full((Hkv, (umax + 1) * N), -1, dtype=torch.long, device=dev)         # global key index -> packed slot
    inv.scatter_(1, perm, torch.arange(umax * N, device=dev).expand(Hkv, -1))
    slot = inv[:, posg.clamp(min=0).reshape(-1)].reshape(Hkv, QB, C)
    pid = torch.div(slot, BN, rounding_mode="floor")
    isp = (posg >= 0)[None]
    assert not bool((isp & (slot < 0)).any()), "link occurrence outside the packed segments"
    valid = isp & (pid % G >= h)                                                      # drop hot pages (read anyway)
    rank = torch.arange(C, device=dev)
    big = 1 << 60
    key = torch.where(valid, pid * C + rank, torch.full_like(pid, big))
    srt, ix = key.sort(dim=-1)
    sp = torch.where(srt < big, torch.div(srt, C, rounding_mode="floor"), torch.full_like(srt, -1))
    first = torch.ones_like(sp, dtype=torch.bool); first[..., 1:] = sp[..., 1:] != sp[..., :-1]
    keep = torch.zeros_like(valid); keep.scatter_(-1, ix, first & (srt < big))        # first (best-priority) occurrence of each page
    demand = keep.sum(-1)                                                            # (Hkv, QB) distinct non-hot pages, uncapped
    order = (~keep).long() * C + rank
    sel = torch.gather(pid, 2, order.argsort(dim=-1))
    t = (c0 + torch.arange(QB, device=dev)).float() + 1.0
    xl = torch.minimum(torch.clamp(torch.ceil(XLINK * t).long(), min=8), used * (G - h))   # (QB,)
    x_u = torch.minimum(demand, xl[None])
    kx = int(x_u.max())
    sel = sel[..., :kx].contiguous()
    return sel, x_u


def union_sel(sel_a, x_a, sel_b, x_b):
    """Per unit: union of the first x_a pages of sel_a and the first x_b of sel_b (deduplicated). -> sel, x_u."""
    Hkv, QB = x_a.shape
    big = 1 << 50
    ka, kb = sel_a.shape[-1], sel_b.shape[-1]
    a = torch.where(torch.arange(ka, device=x_a.device)[None, None] < x_a[..., None], sel_a, torch.full_like(sel_a, big)) if ka else sel_a
    b = torch.where(torch.arange(kb, device=x_b.device)[None, None] < x_b[..., None], sel_b, torch.full_like(sel_b, big)) if kb else sel_b
    c = torch.cat([a, b], -1)
    if c.shape[-1] == 0:
        return c, torch.zeros_like(x_a)
    s = c.sort(-1).values
    dup = torch.zeros_like(s, dtype=torch.bool); dup[..., 1:] = s[..., 1:] == s[..., :-1]
    s = torch.where(dup, torch.full_like(s, big), s).sort(-1).values
    x_u = (s < big).sum(-1)
    kx = int(x_u.max()) if x_u.numel() else 0
    s = s[..., :kx]
    return torch.where(s < big, s, torch.zeros_like(s)).contiguous(), x_u
