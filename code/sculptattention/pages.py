"""Page tables: which pages each unit (KV head x query tile) reads, and the buffer they index.

Buffer per KV head (PA pages): [ header G pages | original pages Lmin .. c0+QB-1 (R pages) | packed far pages (G * umax) ].
Page list per unit: [ header | hot pages | chosen pages (expansion + linking) | local window ], padded with page 0.
"""
from __future__ import annotations

import torch

from .config import BN


def plan(c0, QB, cfg, dev):
    """Per query tile (page t = c0 + i): local start page Lp, packed segments used (1..used), page counts."""
    G, h, W = cfg["G"], cfg["h"], cfg["W"]
    t = c0 + torch.arange(QB, device=dev)
    Lp = torch.div(torch.clamp(t - W, min=0), G, rounding_mode="floor") * G
    m = torch.div(Lp, G, rounding_mode="floor")
    used = torch.clamp(m - 1, min=0)
    nH = torch.where(m >= 1, torch.full_like(m, G), torch.zeros_like(m))
    return dict(t=t, Lp=Lp, used=used, nH=nH, nT=h * used, nL=t - Lp + 1)


def assemble_buffer(x, perm, G, c0, QB, Lmin, umax):
    """x (Hkv, S2, D) keys or values -> (Hkv * PA, BN, 1, D) page buffer (see module docstring)."""
    Hkv = x.shape[0]; N = BN * G; R = c0 + QB - Lmin; P2 = G * umax; PA = G + R + P2
    parts = [x[:, :G * BN].reshape(Hkv, G, BN, -1), x[:, Lmin * BN:(c0 + QB) * BN].reshape(Hkv, R, BN, -1)]
    if umax:
        idx = perm[:, :umax * N]
        parts.append(torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1])).reshape(Hkv, P2, BN, -1))
    return torch.cat(parts, 1).reshape(Hkv * PA, BN, 1, x.shape[-1])


def page_table(p, x_u, sel, cfg, Hkv, QB, R, Lmin, PA, dev):
    """-> ptA (Hkv * QB, kmax) int32 page table into the buffer, nA (Hkv, QB) pages per unit."""
    G, h = cfg["G"], cfg["h"]
    nH, nT, nL = p["nH"], p["nT"], p["nL"]
    kx = sel.shape[-1]
    nA = nH[None] + nT[None] + x_u + nL[None]; kmax = int(nA.max())
    pos = torch.arange(kmax, device=dev)[None, None]
    a1, a2 = nH[None, :, None], (nH + nT)[None, :, None]; a3 = a2 + x_u[..., None]
    hot_id = G + R + G * torch.div(pos - a1, h, rounding_mode="floor") + (pos - a1) % h
    loc_id = G + (p["Lp"][None, :, None] - Lmin) + (pos - a3)
    idA = torch.where(pos < a1, pos.expand(Hkv, QB, -1), torch.where(pos < a2, hot_id.expand(Hkv, -1, -1), loc_id))
    if kx:
        j = (pos - a2).clamp(0, kx - 1).expand(Hkv, QB, -1)
        idA = torch.where((pos >= a2) & (pos < a3), G + R + torch.gather(sel, 2, j), idA)
    idA = torch.where(pos < nA[..., None], idA, torch.zeros_like(idA))
    ptA = (idA + (torch.arange(Hkv, device=dev) * PA)[:, None, None]).reshape(Hkv * QB, kmax).to(torch.int32)
    return ptA, nA
