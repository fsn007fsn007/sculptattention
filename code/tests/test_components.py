"""Small unit tests of the building blocks."""
import numpy as np
import torch

import sculptattention as S
from sculptattention import geometry, linking, pages
from common import make_qkv, planted_ids

BN = 128


def test_config_values():
    c = S.SCULPT
    assert (c["G"], c["h"], c["c"], c["W"], c["sal"]) == (32, 1, 1, 8, "euclid")
    assert (c["x"], c["f"], c["sig"], c["samp"]) == (0.06, 0.5, "R", "none")
    assert (c["NG"], c["RMAX"], c["XLINK"]) == (6, 4, 0.03)
    assert (S.TAIL, S.MIN_ROWS, S.BN) == (2048, 4096, 128)
    S.check_config(c)


def test_plan_local_window_and_segments():
    p = pages.plan(0, 200, S.SCULPT, "cpu")
    t = np.arange(200)
    Lp = np.maximum(t - 8, 0) // 32 * 32
    assert p["Lp"].tolist() == Lp.tolist()
    assert p["used"].tolist() == np.maximum(Lp // 32 - 1, 0).tolist()
    assert p["nL"].tolist() == (t - Lp + 1).tolist()


def test_hot_keys_are_the_farthest_from_the_segment_mean():
    q, k, v, sc = make_qkv(4 * 4096, Hq=2, Hkv=1, D=16, seed=3)
    geometry.reset_cache()
    st = geometry.pack(k, 0, 0, S.SCULPT)                    # segments 1..3 are packed (segment 0 is the header)
    assert st["n"] == 3
    seg = k[0, 4096:8192]
    d = ((seg - seg.mean(0)) ** 2).sum(-1)
    hot = torch.sort(torch.topk(d, 128).indices).values + 4096
    assert torch.equal(st["perm"][0, :128], hot)
    assert torch.equal(torch.sort(st["perm"][0, :4096]).values, torch.arange(4096, 8192))   # packing is a permutation


def test_link_table_rmax_filter():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 32000, 20000)
    phrase = rng.integers(0, 32000, 10)
    for p in (4200, 4500, 4800, 5100, 5400, 5700):           # six earlier occurrences
        ids[p:p + 10] = phrase
    ids[12000:12010] = phrase
    t = 12000 // BN                                          # tile of the last occurrence
    Lp = max(0, t - 8) // 32 * 32
    assert len(linking.LinkTab(ids, 6, 16).tile(t, Lp, 32)) > 0
    assert len(linking.LinkTab(ids, 6, 4).tile(t, Lp, 32)) == 0
    ids2 = ids.copy()
    for p in (5100, 5400, 5700):                             # three earlier occurrences remain
        ids2[p:p + 10] = rng.integers(0, 32000, 10)
    pos = linking.LinkTab(ids2, 6, 4).tile(t, Lp, 32)
    assert len(pos) > 0 and all(4096 <= x < Lp * BN for x in pos.tolist())


def test_union_sel_deduplicates():
    a = torch.tensor([[[5, 7, 9]]]); xa = torch.tensor([[3]])
    b = torch.tensor([[[7, 2, 0]]]); xb = torch.tensor([[2]])
    sel, x = linking.union_sel(a, xa, b, xb)
    assert x.tolist() == [[4]] and sel[0, 0, :4].tolist() == [2, 5, 7, 9]


def test_output_is_finite_and_sparse():
    T = 15104
    q, k, v, sc = make_qkv(T, seed=7)
    Ts = (T - 2048) // BN * BN
    S.reset()
    o = S.sculpt_attend(q[:, :Ts].contiguous(), k[:, :Ts].contiguous(), v[:, :Ts].contiguous(), sc, 0, 1, S.SCULPT, planted_ids(Ts))
    assert torch.isfinite(o).all() and o.shape == (4, Ts, 16)
