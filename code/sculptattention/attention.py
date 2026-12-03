"""SculptAttention prefill attention: one paged FlashAttention-3 call per chunk, plus a pure-torch CPU reference path.

sculpt_attend(q, k, v, scaling, c0, lid, cfg, prompt_ids) computes the sparse attention of the query rows that start at page c0.
prefill(q, k, v, scaling, lid, cfg, prompt_ids) handles a whole prompt: chunks of `chunk` rows, sparse on all rows before the
exact tail (TAIL rows) when the chunk has >= MIN_ROWS rows, dense for everything else.

FlashAttention-3 (module flash_attn_interface) is optional. Without it, or on CPU tensors, the same page tables are evaluated
by `attend_reference`, a torch implementation of paged attention in float32.
"""
from __future__ import annotations

import torch

from . import expansion, geometry, linking, pages
from .config import BN, MIN_ROWS, TAIL, check_config

try:                                    # optional
    import flash_attn_interface as _fai
except Exception:                       # noqa: BLE001
    _fai = None

FORCE_REF = False                       # tests: use the torch reference even on CUDA
STATS = {"calls": 0, "pages_read": 0, "pages_causal": 0, "units": 0, "needy": 0, "link_pages": 0}
LAST: dict = {}                         # selection of the most recent sculpt_attend call (for tests and inspection)


def reset():
    """Clear all per-prompt state. Call before every new prompt."""
    geometry.reset_cache(); LAST.clear()
    for k in STATS:
        STATS[k] = 0


# ------------------------------------------------------------------ paged attention
def attend_reference(qr, bK, bV, pt, n, scaling, causal):
    """Torch reference of paged attention. qr (B, R, G6, D); bK/bV (pages, BN, 1, D); pt (B, kmax); n (B,) pages.
    -> out (B, R, G6, Dv) in qr's dtype, lse (B, G6, R) float32. Causal: the last R key rows are the query rows."""
    B, R, G6, D = qr.shape
    out = torch.empty(B, R, G6, bV.shape[-1], device=qr.device); lse = torch.empty(B, G6, R, device=qr.device)
    for b in range(B):
        nb = int(n[b]); idx = pt[b, :nb].long()
        K = bK[idx, :, 0].reshape(nb * BN, D).float(); V = bV[idx, :, 0].reshape(nb * BN, -1).float()
        L = torch.einsum("rgd,kd->grk", qr[b].float(), K) * scaling
        if causal:
            lim = nb * BN - R + torch.arange(R, device=qr.device)
            L = L.masked_fill((torch.arange(nb * BN, device=qr.device)[None] > lim[:, None])[None], float("-inf"))
        lse[b] = torch.logsumexp(L, -1)
        out[b] = torch.einsum("grk,kd->rgd", torch.softmax(L, -1), V)
    return out.to(qr.dtype), lse


def attend(qr, bK, bV, pt, n, scaling, causal):
    if qr.is_cuda and not FORCE_REF and _fai is not None:
        r = _fai.flash_attn_with_kvcache(qr, bK, bV, cache_seqlens=(n * BN).to(torch.int32), page_table=pt, softmax_scale=scaling,
                                         causal=causal, num_splits=1, return_softmax_lse=True)
        return r[0], r[1].float()
    return attend_reference(qr, bK, bV, pt, n, scaling, causal)


# ------------------------------------------------------------------ the sparse layer call
def sculpt_attend(q, k, v, scaling, c0, lid, cfg, prompt_ids):
    """q (Hq, Ts, D) rows from page c0; k/v (Hkv, S2, D), S2 = c0 * 128 + Ts, Ts a multiple of 128. -> (Hq, Ts, Dv).
    RoPE is applied to k before this call, so packed keys keep their original positions."""
    check_config(cfg)
    G, h = cfg["G"], cfg["h"]; N = BN * G
    Hq, Ts, D = q.shape; Hkv, S2, _ = k.shape; G6 = Hq // Hkv; QB = Ts // BN; dev = q.device; Dv = v.shape[-1]
    st = geometry.pack(k, c0, lid, cfg)
    p = pages.plan(c0, QB, cfg, dev)
    used = p["used"]; umax = int(used.max())
    Lmin = int(p["Lp"][0]); R = c0 + QB - Lmin; P2 = G * umax; PA = G + R + P2
    kA = pages.assemble_buffer(k, st["perm"], G, c0, QB, Lmin, umax)
    vA = pages.assemble_buffer(v, st["perm"], G, c0, QB, Lmin, umax)
    # ---- stochastic expansion: query-chosen pages for a seeded random share of the units
    cap = torch.minimum(torch.round(cfg["x"] * (p["t"] + 1).float()).long(), used * (G - h))
    need = expansion.expansion_units(Hkv, QB, used, lid, c0, cfg, dev)
    x_a = torch.where(need, cap[None].expand(Hkv, -1), torch.zeros(Hkv, QB, dtype=torch.long, device=dev))
    if int(x_a.max()) > 0:
        sel_a = expansion.choose_pages(q, st, p, cfg, Hkv, need & (x_a > 0), x_a)
    else:
        sel_a = torch.zeros(Hkv, QB, 0, dtype=torch.long, device=dev)
    # ---- structural linking on every unit, united with the expansion pages
    if cfg.get("link", True) and umax:
        sel_l, x_l = linking.choose_link(st, p, cfg, Hkv, c0, QB, prompt_ids)
        sel, x_u = linking.union_sel(sel_a, x_a, sel_l, x_l)
        STATS["link_pages"] += int(x_l.sum())
    else:
        sel, x_u = sel_a, x_a
    # ---- one paged call: [header | hot | chosen (per unit) | local]
    ptA, nA = pages.page_table(p, x_u, sel, cfg, Hkv, QB, R, Lmin, PA, dev)
    qr = q.reshape(Hkv, G6, QB, BN, D).permute(0, 2, 3, 1, 4).reshape(Hkv * QB, BN, G6, D)
    oA, _ = attend(qr, kA, vA, ptA, nA.reshape(-1), scaling, True)
    LAST.update(sel=sel, x_u=x_u, need=need, used=used, c0=c0, lid=lid, p=p, nA=nA, ptA=ptA, cfg=dict(cfg))
    STATS["calls"] += 1; STATS["units"] += int((used > 0).sum()) * Hkv; STATS["needy"] += int(need.sum())
    STATS["pages_read"] += int(nA.sum()); STATS["pages_causal"] += Hkv * int((p["t"] + 1).sum())
    return oA.reshape(Hkv, QB, BN, G6, Dv).permute(0, 3, 1, 2, 4).reshape(Hq, Ts, Dv).to(q.dtype)


# ------------------------------------------------------------------ dense attention and whole-prompt prefill
def dense_attention(q, k, v, scaling):
    """Causal attention, the q rows are the LAST rows of k. q (Hq, T, D), k/v (Hkv, S, D) -> (Hq, T, Dv).
    FlashAttention-3 on CUDA when available, otherwise torch scaled_dot_product_attention in blocks of query rows."""
    if q.is_cuda and not FORCE_REF and _fai is not None:
        o = _fai.flash_attn_func(q.transpose(0, 1)[None].contiguous(), k.transpose(0, 1)[None].contiguous(),
                                 v.transpose(0, 1)[None].contiguous(), softmax_scale=scaling, causal=True)
        o = o[0] if isinstance(o, tuple) else o
        return o[0].transpose(0, 1)
    Hq, T, _ = q.shape; Hkv, S, _ = k.shape; G6 = Hq // Hkv
    kk = k.repeat_interleave(G6, 0)[None]; vv = v.repeat_interleave(G6, 0)[None]
    outs = []
    for a in range(0, T, 2048):
        b = min(T, a + 2048)
        rows = (S - T) + torch.arange(a, b, device=q.device)
        mask = torch.arange(S, device=q.device)[None] <= rows[:, None]
        outs.append(torch.nn.functional.scaled_dot_product_attention(q[None, :, a:b], kk, vv, attn_mask=mask, scale=scaling)[0])
    return torch.cat(outs, 1)


def prefill(q, k, v, scaling, lid, cfg, prompt_ids, chunk=32768):
    """Whole-prompt prefill of one layer: chunks of `chunk` rows; sparse on rows before the exact tail (TAIL rows) when a chunk has
    >= MIN_ROWS rows; everything else dense. q (Hq, T, D), k/v (Hkv, T, D), T = prompt length. cfg None = dense."""
    Hq, T, D = q.shape
    outs = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        qh, kh, vh = q[:, a:b], k[:, :b], v[:, :b]
        Tc = b - a; ctx = a
        ok = cfg is not None and Tc >= MIN_ROWS and ctx % BN == 0
        Ts = max(0, min(Tc, T - TAIL - ctx)) // BN * BN if ok else 0
        if Ts == 0:
            outs.append(dense_attention(qh, kh, vh, scaling)); continue
        o = sculpt_attend(qh[:, :Ts].contiguous(), kh[:, :ctx + Ts].contiguous(), vh[:, :ctx + Ts].contiguous(), scaling, ctx // BN, lid, cfg,
                          prompt_ids)
        if Ts < Tc:
            o = torch.cat([o, dense_attention(qh[:, Ts:].contiguous(), kh, vh, scaling)], 1)
        outs.append(o)
    return torch.cat(outs, 1)
