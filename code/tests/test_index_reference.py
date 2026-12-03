"""(b) The sparse output equals an index-based float32 reference over the same selected key set."""
import torch

import sculptattention as S
from sculptattention import attention, reference as R
from common import make_qkv, planted_ids, sparse_rows


def _run(T, Hq, Hkv, D, seed, lid):
    q, k, v, sc = make_qkv(T, Hq, Hkv, D, seed)
    Ts = sparse_rows(T)
    q, k, v = q[:, :Ts].contiguous(), k[:, :Ts].contiguous(), v[:, :Ts].contiguous()
    S.reset()
    out = S.sculpt_attend(q, k, v, sc, 0, lid, S.SCULPT, planted_ids(Ts, seed))
    return q, k, v, sc, out


def test_sparse_equals_index_reference_gqa():
    q, k, v, sc, out = _run(15104, 4, 2, 16, 1, 3)
    assert R.rel_err(out, R.index_reference(q, k, v, sc, 0, 3, S.SCULPT)) < 1e-5
    st = attention.STATS
    assert st["needy"] > 0, "the stochastic expansion was never exercised"
    assert st["link_pages"] > 0, "structural linking was never exercised"
    assert st["pages_read"] < st["pages_causal"]


def test_sparse_equals_index_reference_mha():
    q, k, v, sc, out = _run(13312, 3, 3, 16, 4, 7)
    assert R.rel_err(out, R.index_reference(q, k, v, sc, 0, 7, S.SCULPT)) < 1e-5


def test_second_call_with_carried_cache_equals_index_reference():
    """Rows that start at page c0 > 0, with the packed segments carried over from the first call."""
    T = 17333
    q, k, v, sc = make_qkv(T, 4, 2, 16, 5)
    ids = planted_ids(T, 5)
    S.reset()
    S.sculpt_attend(q[:, :8192].contiguous(), k[:, :8192].contiguous(), v[:, :8192].contiguous(), sc, 0, 6, S.SCULPT, ids)
    Ts = (T - 2048 - 8192) // 128 * 128
    c0 = 8192 // 128
    qs = q[:, 8192:8192 + Ts].contiguous(); ks = k[:, :8192 + Ts].contiguous(); vs = v[:, :8192 + Ts].contiguous()
    o2 = S.sculpt_attend(qs, ks, vs, sc, c0, 6, S.SCULPT, ids)
    assert attention.LAST["c0"] == c0
    assert R.rel_err(o2, R.index_reference(qs, ks, vs, sc, c0, 6, S.SCULPT)) < 1e-5
    assert torch.isfinite(o2).all()
