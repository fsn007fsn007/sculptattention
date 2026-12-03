"""(c) Causality of the selections.

Checked here:
  1. Changing rows after a tile (same prompt length) does not change that tile's selection.
  2. A longer prompt with the same prefix gives the same selection for every shared tile, for header, hot keys, local window
     and structural linking.
  3. Known limitation: the stochastic expansion marks a seeded random share of the units of a *call*; the draw and its quantile
     threshold depend on the number of tiles in the call. A longer prompt therefore changes which units are marked. Units that
     are marked in both runs get the same pages. The xfail test at the end documents the full-prefix equality that does not hold.
"""
import numpy as np
import pytest

import sculptattention as S
from sculptattention import attention, reference as R
from common import make_qkv, planted_ids

BN = 128
LID = 3


def _selection(q, k, v, ids, T, cfg, sc):
    Ts = (T - 2048) // BN * BN
    S.reset()
    S.sculpt_attend(q[:, :Ts].contiguous(), k[:, :Ts].contiguous(), v[:, :Ts].contiguous(), sc, 0, LID, cfg, ids[:Ts].copy())
    last = dict(attention.LAST)
    QB = Ts // BN; Hkv = k.shape[0]
    sets = {(kap, i): frozenset(R.unit_key_positions(kap, i, 0, LID, cfg, last).tolist()) for kap in range(Hkv) for i in range(QB)}
    return QB, last, sets


def _prefix_pair(T1=15104, T2=20224, seed=1):
    q, k, v, sc = make_qkv(T2, 4, 2, 16, seed)
    return q, k, v, planted_ids(T2, seed), sc, T1, T2


def test_future_rows_do_not_change_earlier_selections():
    T = 20224
    q, k, v, ids, sc, _, _ = _prefix_pair(seed=2)
    cut = 9000                                              # rows >= cut are replaced by unrelated content
    q2, k2, v2, _ = make_qkv(T, 4, 2, 16, 99)
    ids2 = ids.copy(); ids2[cut:] = np.random.default_rng(5).integers(0, 32000, T - cut)
    qa, ka, va = q.clone(), k.clone(), v.clone()
    qa[:, cut:], ka[:, cut:], va[:, cut:] = q2[:, cut:], k2[:, cut:], v2[:, cut:]
    _, _, s1 = _selection(q, k, v, ids, T, S.SCULPT, sc)
    _, _, s2 = _selection(qa, ka, va, ids2, T, S.SCULPT, sc)
    checked = [u for u in s1 if u[1] <= cut // BN - 1]      # tiles that end before row `cut`
    assert len(checked) > 0
    assert all(s1[u] == s2[u] for u in checked)


def test_prefix_selection_without_random_expansion_is_prefix_stable():
    q, k, v, ids, sc, T1, T2 = _prefix_pair()
    cfg = dict(S.SCULPT, f=0.0)                              # header + hot keys + local window + linking
    _, _, sa = _selection(q, k, v, ids, T1, cfg, sc)
    assert attention.STATS["link_pages"] > 0
    _, _, sb = _selection(q, k, v, ids, T2, cfg, sc)
    assert all(sa[u] == sb[u] for u in sa)


def test_prefix_selection_header_hot_local_only_is_prefix_stable():
    q, k, v, ids, sc, T1, T2 = _prefix_pair()
    cfg = dict(S.SCULPT, f=0.0, link=False)
    _, _, sa = _selection(q, k, v, ids, T1, cfg, sc)
    _, _, sb = _selection(q, k, v, ids, T2, cfg, sc)
    assert all(sa[u] == sb[u] for u in sa)


def test_expansion_units_marked_in_both_runs_get_same_pages():
    q, k, v, ids, sc, T1, T2 = _prefix_pair()
    QA, la, sa = _selection(q, k, v, ids, T1, S.SCULPT, sc)
    _, lb, sb = _selection(q, k, v, ids, T2, S.SCULPT, sc)
    both = la["need"] & lb["need"][:, :QA]
    differing = [u for u in sa if sa[u] != sb[u]]
    assert all(not bool(both[u[0], u[1]]) for u in differing)


@pytest.mark.xfail(strict=False, reason="the random expansion mask depends on the number of tiles in the call (documented limitation)")
def test_prefix_selection_with_random_expansion_is_prefix_stable():
    q, k, v, ids, sc, T1, T2 = _prefix_pair()
    _, _, sa = _selection(q, k, v, ids, T1, S.SCULPT, sc)
    _, _, sb = _selection(q, k, v, ids, T2, S.SCULPT, sc)
    assert all(sa[u] == sb[u] for u in sa)
