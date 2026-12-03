"""(a) With every page selected, the sparse path equals dense causal attention."""
import torch

import sculptattention as S
from sculptattention import attention, reference as R
from common import make_qkv, planted_ids, sparse_rows


def test_all_pages_single_call_equals_dense():
    T = 15104
    q, k, v, sc = make_qkv(T, seed=1)
    Ts = sparse_rows(T)
    q, k, v = q[:, :Ts].contiguous(), k[:, :Ts].contiguous(), v[:, :Ts].contiguous()
    S.reset()
    out = S.sculpt_attend(q, k, v, sc, 0, 3, S.ALL_PAGES, planted_ids(Ts))
    ref = R.dense_reference(q, k, v, sc, 0)
    assert R.rel_err(out, ref) < 1e-5
    assert attention.STATS["pages_read"] == attention.STATS["pages_causal"]      # every causal page was read


def test_all_pages_chunked_prefill_equals_dense():
    T = 17333                                              # not a multiple of 128; two sparse chunks, dense remainder
    q, k, v, sc = make_qkv(T, seed=2)
    S.reset()
    out = S.prefill(q, k, v, sc, 5, S.ALL_PAGES, planted_ids(T), chunk=8192)
    assert R.rel_err(out, R.dense_reference(q, k, v, sc, 0)) < 1e-5


def test_prompt_below_4096_rows_is_dense():
    q, k, v, sc = make_qkv(3000, seed=3)
    S.reset()
    a = S.prefill(q, k, v, sc, 0, S.SCULPT, planted_ids(3000))
    assert torch.equal(a, S.dense_attention(q, k, v, sc))
    assert R.rel_err(a, R.dense_reference(q, k, v, sc, 0)) < 1e-5
