"""Index-based float32 references, independent of the page tables, for tests and inspection."""
from __future__ import annotations

import torch

from . import attention, geometry
from .config import BN


def unit_key_positions(kap, i, c0, lid, cfg, last=None):
    """Global key positions read by unit (KV head kap, tile i of the last sculpt_attend call, tile page c0 + i), in read order:
    header, hot keys, chosen pages, local window (including the diagonal page). Uses geometry.CACHE[lid] and attention.LAST."""
    last = attention.LAST if last is None else last
    G, h, W = cfg["G"], cfg["h"], cfg["W"]; N = BN * G
    st = geometry.CACHE[lid]; sel, x_u = last["sel"], last["x_u"]
    dev = st["perm"].device
    t = c0 + i
    Lp = max(0, t - W) // G * G; m = Lp // G; used = max(0, m - 1)
    ex = [torch.arange(Lp * BN, (t + 1) * BN, device=dev)]
    if m >= 1:
        ex.append(torch.arange(0, G * BN, device=dev))
    chosen = sel[kap, i, :int(x_u[kap, i])].tolist() if sel.shape[-1] else []
    for sg in range(used):
        ex.append(st["perm"][kap, sg * N:sg * N + BN * h])
    for pid in chosen:
        ex.append(st["perm"][kap, pid * BN:(pid + 1) * BN])
    idx = torch.cat(ex)
    assert idx.unique().numel() == idx.numel(), "a key is read twice"
    return idx


def index_reference(q, k, v, scaling, c0, lid, cfg):
    """fp32 evaluation straight from key positions of the last sculpt_attend call (same selection, no page tables)."""
    Hq, Ts, D = q.shape; Hkv = k.shape[0]; G6 = Hq // Hkv; QB = Ts // BN
    out = torch.empty(Hq, Ts, v.shape[-1], device=q.device)
    ar = torch.arange(BN, device=q.device)
    for kap in range(Hkv):
        for i in range(QB):
            idx = unit_key_positions(kap, i, c0, lid, cfg)
            K = k[kap, idx].float(); V = v[kap, idx].float()
            qq = q[kap * G6:(kap + 1) * G6, i * BN:(i + 1) * BN].float()
            L = torch.matmul(qq, K.T) * scaling
            diag0 = (c0 + i) * BN
            L = L.masked_fill((idx[None, :] > (diag0 + ar)[:, None])[None], float("-inf"))   # causal inside the diagonal page
            out[kap * G6:(kap + 1) * G6, i * BN:(i + 1) * BN] = torch.matmul(torch.softmax(L, -1), V)
    return out


def dense_reference(q, k, v, scaling, c0, block=1024):
    """fp32 causal attention of the rows that start at page c0 (k holds all keys up to the end of those rows), in blocks of rows."""
    Hq, Ts, D = q.shape; Hkv = k.shape[0]; G6 = Hq // Hkv
    out = torch.empty(Hq, Ts, v.shape[-1], device=q.device)
    for a in range(0, Ts, block):
        b = min(Ts, a + block)
        rows = c0 * BN + torch.arange(a, b, device=q.device)
        fut = torch.arange(k.shape[1], device=q.device)[None] > rows[:, None]
        for kap in range(Hkv):
            L = torch.matmul(q[kap * G6:(kap + 1) * G6, a:b].float(), k[kap].float().T) * scaling
            out[kap * G6:(kap + 1) * G6, a:b] = torch.matmul(torch.softmax(L.masked_fill(fut[None], float("-inf")), -1), v[kap].float())
    return out


def rel_err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())
