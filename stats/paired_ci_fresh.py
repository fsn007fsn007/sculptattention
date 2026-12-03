"""Paired bootstrap for the two fresh case sets (80 Qwen cases at 524K, 100 Llama cases at 128K) and the Llama ablation.

    python stats/paired_ci_fresh.py data stats/paired_ci_fresh.json

Method (same as stats/paired_ci.py, but every comparison starts its own generator): seed 20261203, 10,000 resamples of cases with
replacement in blocks of 500, statistic = summed paired difference (arm minus reference), percentile 95 % interval,
MDE = 2.8 x sample SD of the bootstrap sums. Non-inferiority margin = 5 % of the reference arm's total score.
"""
import csv, json, os, sys
import numpy as np

DATA, OUT = sys.argv[1], sys.argv[2]
SEED, NBOOT, MULT = 20261203, 10000, 2.8


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    rng = np.random.default_rng(SEED)
    sums = np.empty(NBOOT)
    for s in range(0, NBOOT, 500):
        idx = rng.integers(0, n, size=(min(500, NBOOT - s), n))
        sums[s:s + idx.shape[0]] = d[idx].sum(axis=1)
    sd = float(sums.std(ddof=1)); lo, hi = np.percentile(sums, [2.5, 97.5])
    return dict(n=n, sum_arm=round(float(np.sum(a)), 4), sum_ref=round(float(np.sum(b)), 4), diff=round(float(d.sum()), 4),
                ci95=[round(float(lo), 3), round(float(hi), 3)], mde=round(MULT * sd, 3), wins=int((d > 1e-9).sum()),
                losses=int((d < -1e-9).sum()), ties=int((abs(d) <= 1e-9).sum()), margin_5pct_of_ref=round(0.05 * float(np.sum(b)), 4),
                non_inferior=(bool(lo > -0.05 * float(np.sum(b))) if n >= 30 else "not assessed (n < 30)"))


def col(rows, name):
    return [float(r[name]) for r in rows]


def rd(name):
    return list(csv.DictReader(open(os.path.join(DATA, name), newline="", encoding="utf-8")))


M = "sculptattention_v0.1_score"
res = {}
q = rd("qwen_ruler_524k_fresh_80cases.csv")
res["qwen80: method vs dense"] = paired(col(q, M), col(q, "dense_score"))
res["qwen80: method vs bfla"] = paired(col(q, M), col(q, "bfla_score"))
res["qwen80: bfla vs dense"] = paired(col(q, "bfla_score"), col(q, "dense_score"))
l = rd("llama_ruler_128k_fresh_100cases.csv")
res["llama100: method vs dense"] = paired(col(l, M), col(l, "dense_score"))
a = rd("llama_ablation_16of20cases.csv")
for arm in ("geometric_only", "geometric_plus_expansion", "geometric_plus_linking", "random_keys_full_method"):
    res[f"llama ablation (16 of 20 cases): {arm} vs full method"] = paired(col(a, arm + "_score"), col(a, M))
json.dump(res, open(OUT, "w"), indent=1)
for k, v in res.items():
    print(k, json.dumps(v))
