"""Paired bootstrap 95 % CIs and non-inferiority checks for every comparison in the paper.

Inputs: per-case result tables of the public repository (data/*.csv) and, for the Qwen development
variants, the per-case values of the paper's difference table (all other cases are equal in every variant).
Method: resample cases with replacement (10,000 draws, seed 20261203); statistic = summed paired
difference (A - B); 95 % percentile interval. MDE = 2.8 x bootstrap SD (power statement only).
Non-inferiority margin: 5 % of the reference arm's total score, chosen after the data were seen.
"""
import csv
import json
import os
import sys

import numpy as np

DATA = sys.argv[1]
OUT = sys.argv[2]
B = 10000
rng = np.random.default_rng(20261203)


def boot(d):
    d = np.asarray(d, float)
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    s = d[idx].sum(1)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(d.sum()), float(lo), float(hi), float(2.8 * s.std(ddof=1))


def rows(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


M = "sculptattention_v0.1_score"
res = []


def add(label, a, b, ref_total, ni=True):
    diff = [x - y for x, y in zip(a, b)]
    s, lo, hi, mde = boot(diff)
    r = dict(comparison=label, n=len(diff), A_total=round(sum(a), 3), B_total=round(sum(b), 3), diff=round(s, 3),
             ci95=[round(lo, 3), round(hi, 3)], mde=round(mde, 2), better=sum(x > 0 for x in diff), worse=sum(x < 0 for x in diff))
    if ni:
        m = 0.05 * ref_total
        r["ni_margin"] = round(m, 3)
        r["non_inferior"] = bool(lo > -m)
    res.append(r)


# Qwen 64 development suite
q = rows("qwen_ruler_64cases.csv")
dn = [float(r["dense_score"]) for r in q]
me = [float(r[M]) for r in q]
add("Qwen 64: method - dense", me, dn, sum(dn))
# development variants: 10 differing cases (paper Table 3), 54 equal cases contribute 0
#            dense base  geo   l16   method
T3 = [(1, 0, 1, 1, 1), (1, 1, 1, 0, 1), (1, .75, 1, 1, 1), (1, .75, 1, 1, 1), (1, .75, 1, 1, 1), (1, 1, .75, 1, 1),
      (.75, 1, .5, 1, 1), (1, .75, .75, 1, 1), (1, 1, 0, 0, 0), (1, 0, 1, 1, 1)]
pad = [0.0] * 54
for j, lab in ((1, "earlier baseline"), (2, "geometric + expansion"), (3, "linking R_max=16")):
    d = [t[4] - t[j] for t in T3] + pad
    s, lo, hi, mde = boot(d)
    res.append(dict(comparison=f"Qwen 64: method - {lab}", n=64, diff=round(s, 3), ci95=[round(lo, 3), round(hi, 3)],
                    mde=round(mde, 2), better=sum(x > 0 for x in d), worse=sum(x < 0 for x in d)))

# Qwen RULER 312 and 524K with BFLA
for f, tag in (("qwen_ruler_312_bfla.csv", "Qwen RULER 32K-128K (312)"), ("qwen_ruler_524k_bfla.csv", "Qwen 524K (16)")):
    t = rows(f)
    dn = [float(r["dense_score"]) for r in t]
    me = [float(r[M]) for r in t]
    bf = [float(r["bfla_score"]) for r in t]
    add(f"{tag}: method - dense", me, dn, sum(dn))
    add(f"{tag}: BFLA - dense", bf, dn, sum(dn))
    add(f"{tag}: method - BFLA", me, bf, sum(bf))

# Llama 20
t = rows("llama31_8b_ruler_20cases.csv")
dn = [float(r["dense_score"]) for r in t]
me = [float(r[M]) for r in t]
add("Llama 20: method - dense", me, dn, sum(dn))

# Inkling 30, per benchmark and pooled
t = rows("inkling2mini_long_context_30cases.csv")
for bench in sorted({r["benchmark"] for r in t}) + ["all"]:
    s = [r for r in t if bench == "all" or r["benchmark"] == bench]
    dn = [float(r["dense_score"]) for r in s]
    me = [float(r[M]) for r in s]
    add(f"Inkling {bench}: method - dense", me, dn, sum(dn))

json.dump(res, open(OUT, "w"), indent=1)
for r in res:
    print(json.dumps(r))
