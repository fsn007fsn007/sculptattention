"""Independent NumPy reimplementation of the prefill key-selection rule (no torch, no import of the production code).
Entry point: ref_dispatch().  Everything is per (KV head, 128-row tile) 'unit', written as plain loops for readability.
Randomness of the expansion mask: the production code uses torch.rand(Hkv, QB, generator=manual_seed(s)); the identical stream is produced here
with NumPy's MT19937 (same seeding; one 32-bit word -> 24-bit mantissa), see mask_draw()."""
import math
import numpy as np

BN, TAIL, MIN_ROWS = 128, 2048, 4096
PEAK = ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1))      # (query rep, page rep) pairs of the peak channel
OUTL = ((0, 2), (2, 0), (2, 2), (2, 1), (1, 2))      # ... of the outlier channel
F32 = np.float32


def triad(x):
    """(n, D) -> (3, D): mean, peak (max x.mean), outlier (max |x-mean|^2)."""
    mu = x.mean(0)
    return np.stack([mu, x[np.argmax((x * mu).sum(1))], x[np.argmax(((x - mu) ** 2).sum(1))]])


def pack_segment(kseg, seg, kap, lid, cfg):
    """One complete segment (N, D) -> packed order (N,) of local indices: [h hot pages | c sample pages | rest pages in position order]."""
    G, h, c = cfg["G"], cfg["h"], cfg["c"]
    N = kseg.shape[0]
    dk = kseg - kseg.mean(0)
    hot = np.sort(np.argsort(-(dk * dk).sum(1), kind="stable")[:BN * h])         # largest distance from the mean key
    taken = np.zeros(N, bool); taken[hot] = True
    cold = np.nonzero(~taken)[0]                                                # position order
    s = (N - BN * h) // (BN * c)
    off = (lid * 131 + seg * 17 + kap * 7) % s                                   # systematic sample (stride s) of the non-hot keys
    samp = cold[off + s * np.arange(BN * c)]
    taken[samp] = True
    return np.concatenate([hot, samp, np.nonzero(~taken)[0]])


def build_ngram_table(ids, NG):
    """gram -> ascending end positions."""
    tab = {}
    for e in range(NG - 1, len(ids)):
        tab.setdefault(tuple(ids[e - NG + 1:e + 1]), []).append(e)
    return tab


def mask_draw(lid, c0, Hkv, QB, used, f):
    """Expanded units: per KV head the top ceil(f*n) of n eligible (used>0) tiles by a seeded uniform draw (ties included)."""
    rs = np.random.RandomState((lid * 100003 + c0) % 2 ** 32)
    u = ((rs.randint(0, 2 ** 32, size=Hkv * QB, dtype=np.uint64) & np.uint64(2 ** 24 - 1)).astype(np.float64) * 2.0 ** -24).astype(F32).reshape(Hkv, QB)
    ok = np.broadcast_to(used > 0, u.shape)
    need = np.zeros(u.shape, bool)
    for kap in range(Hkv):
        n = int(ok[kap].sum())
        if n == 0:
            continue
        if f >= 1.0:
            need[kap] = ok[kap]; continue
        if f <= 0.0:
            continue
        thr = np.sort(u[kap][ok[kap]])[::-1][max(1, math.ceil(f * n)) - 1]
        need[kap] = ok[kap] & (u[kap] >= thr)
    return need


def rank_pages(qrows, reps, cand_pids, x):
    """Expansion: x pages among cand_pids, two channels interleaved. qrows (R, D); reps (P, 3, D)."""
    rq = triad(qrows.astype(F32))
    s = np.einsum("qd,pkd->qpk", rq, reps[cand_pids])                            # (3, ncand, 3)
    chans = [np.max([s[qi, :, ki] for qi, ki in pairs], 0) for pairs in (PEAK, OUTL)]
    orders = [np.argsort(-ch, kind="stable") for ch in chans]
    out, seen = [], set()
    for j in range(len(cand_pids)):
        for o in orders:                                                         # slot 2j (peak), 2j+1 (outlier); a page keeps its first slot
            p = int(cand_pids[o[j]])
            if p not in seen:
                seen.add(p); out.append(p)
        if len(out) >= x:
            break
    return out[:x]


def link_pages(tab, ids, NG, RMAX, t, Lp, G, inv, h, limit_x):
    """Structural link pages of tile t for one head. inv maps a global key position to its packed page id."""
    lo_end, limit = G * BN + NG - 1, Lp * BN
    cands = []
    for e in range(max(t * BN, NG - 1), min((t + 1) * BN, len(ids))):
        occ = [p for p in tab[tuple(ids[e - NG + 1:e + 1])] if lo_end <= p < limit]
        if 1 <= len(occ) <= RMAX:
            cands += [(len(occ), -p, p) for p in occ]
    cands.sort(key=lambda z: (z[0], z[1]))                                       # rarer first, then more recent (stable)
    pages, seen = [], set()
    for _, _, p in cands:
        pid = inv[p] // BN
        if pid % G >= h and pid not in seen:                                     # hot pages are already read
            seen.add(pid); pages.append(pid)
    return pages, min(len(pages), limit_x)


def dense_attn(q, k, v, scaling, row0):
    """q (Hq, T, D); k, v (Hkv, S, D); row r of q sits at absolute position row0 + r. float64."""
    Hq, T, _ = q.shape; Hkv = k.shape[0]; out = np.zeros((Hq, T, v.shape[-1]))
    for hq in range(Hq):
        kk, vv = k[hq // (Hq // Hkv)].astype(np.float64), v[hq // (Hq // Hkv)].astype(np.float64)
        L = q[hq].astype(np.float64) @ kk.T * scaling
        L[np.arange(kk.shape[0])[None] > (row0 + np.arange(T))[:, None]] = -np.inf
        w = np.exp(L - L.max(1, keepdims=True)); out[hq] = (w / w.sum(1, keepdims=True)) @ vv
    return out


def ref_dispatch(q, k, v, scaling, lid, cfg, n_prompt, ids, state):
    """q (Hq, T, D) rows of the current chunk, k/v (Hkv, S, D) the whole prefix incl. the chunk (all numpy float32).
    state: dict per layer, persists across chunks of one prompt. Returns out (Hq, T, Dv) and info (sets for every unit)."""
    G, h, c, W = cfg["G"], cfg["h"], cfg["c"], cfg["W"]; N = BN * G
    Hq, T, D = q.shape; Hkv, S, _ = k.shape; G6 = Hq // Hkv; ctx = S - T
    Ts = max(0, min(T, n_prompt - TAIL - ctx)) // BN * BN if (T >= MIN_ROWS and ctx % BN == 0) else 0
    if Ts == 0:
        return dense_attn(q, k, v, scaling, ctx), None
    c0, QB, S2 = ctx // BN, Ts // BN, ctx + Ts
    st = state.get(lid)
    if st is None or c0 == 0 or st["n"] > max(0, c0 * BN // N - 1):                # cache of packed segments
        st = state[lid] = dict(n=0, perm=[np.zeros(0, np.int64)] * Hkv, reps=[np.zeros((0, 3, D), F32)] * Hkv)
    for seg in range(st["n"] + 1, S2 // N):                                       # pack every new complete segment 1..S2//N-1
        for kap in range(Hkv):
            loc = pack_segment(k[kap, seg * N:(seg + 1) * N], seg, kap, lid, cfg)
            kp = k[kap, seg * N:(seg + 1) * N][loc].reshape(G, BN, D)
            st["perm"][kap] = np.concatenate([st["perm"][kap], seg * N + loc])
            st["reps"][kap] = np.concatenate([st["reps"][kap], np.stack([triad(p) for p in kp])])
    st["n"] = max(st["n"], S2 // N - 1)
    t_all = c0 + np.arange(QB)
    Lp = np.maximum(t_all - W, 0) // G * G; used = np.maximum(Lp // G - 1, 0)
    need = mask_draw(lid, c0, Hkv, QB, used, cfg["f"])
    qh = q[:, :Ts].astype(F32)
    tab = build_ngram_table(ids, cfg["NG"])
    info = dict(need=need, perm=st["perm"], exp={}, link={}, sets={}, pages={}, link_total=0, demand_total=0, added_total=0)
    out = np.zeros((Hq, T, v.shape[-1]))
    for kap in range(Hkv):
        inv = np.empty(len(st["perm"][kap]) + N, np.int64); inv[st["perm"][kap]] = np.arange(len(st["perm"][kap]))
        for i in range(QB):
            t, u = int(t_all[i]), int(used[i])
            cap = min(int(np.round(F32(cfg["x"]) * F32(t + 1))), u * (G - h)) if need[kap, i] else 0
            cand = [p for p in range(G * u) if p % G >= h]
            exp = rank_pages(qh[kap * G6:(kap + 1) * G6, i * BN:(i + 1) * BN].reshape(-1, D), st["reps"][kap], np.array(cand), cap) if cap and cand else []
            lk, nlk, dem = [], 0, 0
            if u > 0:
                xl = min(max(8, int(math.ceil(F32(cfg["XLINK"]) * F32(t + 1)))), u * (G - h))
                allp, nlk = link_pages(tab, ids, cfg["NG"], cfg["RMAX"], t, int(Lp[i]), G, inv, h, xl)
                dem = len(allp); lk = allp[:nlk]
            pages = sorted(set(exp) | set(lk))
            info["link_total"] += nlk; info["demand_total"] += dem; info["added_total"] += len(pages) - len(exp)
            info["exp"][kap, i], info["link"][kap, i], info["pages"][kap, i] = exp, lk, pages
            keys = [np.arange(Lp[i] * BN, (t + 1) * BN)]
            if Lp[i] // G >= 1:
                keys.append(np.arange(0, G * BN))                                # header
            for sg in range(u):
                keys.append(st["perm"][kap][sg * N:sg * N + BN * h])             # hot keys of packed segment sg
            for pid in pages:
                keys.append(st["perm"][kap][pid * BN:(pid + 1) * BN])
            ks = np.unique(np.concatenate(keys)); info["sets"][kap, i] = ks
            Kd, Vd = k[kap][ks].astype(np.float64), v[kap][ks].astype(np.float64)
            for g in range(G6):
                qq = qh[kap * G6 + g, i * BN:(i + 1) * BN].astype(np.float64)
                L = qq @ Kd.T * scaling
                L[ks[None] > (t * BN + np.arange(BN))[:, None]] = -np.inf
                w = np.exp(L - L.max(1, keepdims=True))
                out[kap * G6 + g, i * BN:(i + 1) * BN] = (w / w.sum(1, keepdims=True)) @ Vd
    if Ts < T:                                                                   # exact tail: dense for the remaining rows
        out[:, Ts:] = dense_attn(q[:, Ts:], k, v, scaling, ctx + Ts)
    return out, info
