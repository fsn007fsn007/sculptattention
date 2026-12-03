"""The transformers attention function, called directly with a stub module (transformers itself is not needed)."""
import types

import torch

import sculptattention as S
from sculptattention import hf_patch, reference as R
from common import make_qkv, planted_ids


def _call(q, k, v, sc, mod):
    out, w = hf_patch.attention_forward(mod, q[None], k[None], v[None], None, scaling=sc)
    assert w is None
    return out[0].transpose(0, 1)                        # (Hq, T, Dv)


def test_dense_outside_context_and_sparse_inside():
    T = 15104
    q, k, v, sc = make_qkv(T, seed=11)
    mod = types.SimpleNamespace(layer_idx=2, scaling=sc)
    dense = _call(q, k, v, sc, mod)                       # no context: dense
    assert R.rel_err(dense, R.dense_reference(q, k, v, sc, 0)) < 1e-5
    with hf_patch.sculpt(prompt_ids=planted_ids(T, 11)):
        sparse = _call(q, k, v, sc, mod)
    assert sparse.shape == dense.shape and torch.isfinite(sparse).all()
    assert not torch.equal(sparse, dense)                 # the sparse path really ran
    assert R.rel_err(sparse[:, -2048:], dense[:, -2048:]) < 1e-5     # the last 2,048 rows are dense
    with hf_patch.sculpt(None):
        again = _call(q, k, v, sc, mod)
    assert torch.equal(again, dense)


def test_decode_step_is_dense():
    q, k, v, sc = make_qkv(5000, seed=12)
    mod = types.SimpleNamespace(layer_idx=0, scaling=sc)
    with hf_patch.sculpt(prompt_ids=planted_ids(5000, 12)):
        one = _call(q[:, -1:], k, v, sc, mod)             # one query row, key length 5000: dense
    G6 = q.shape[0] // k.shape[0]
    ref = torch.stack([torch.softmax(q[h, -1].float() @ k[h // G6].float().T * sc, -1) @ v[h // G6].float() for h in range(q.shape[0])])
    assert one.shape == (4, 1, 16)
    assert R.rel_err(one[:, 0], ref) < 1e-5
