"""Recompute every row of the quality-comparison table from saved per-case scores.

Per comparison (arm A minus reference B, summed paired score difference, per-case scores in [0,1]):
  * ci_case   : paired case-level bootstrap 95 % CI (the method of the earlier release, reproduced as a check)
  * ci_cluster: two-stage cluster bootstrap 95 % CI. Stage 1 resamples clusters (task types) with replacement,
                stage 2 resamples the cases inside each drawn cluster with replacement. For Inkling the
                benchmarks are strata (3 only), so cases are resampled inside each benchmark instead.
                Where cluster labels are unavailable (development variants) the case-level CI is used and flagged.
  * sign test : exact two-sided binomial test (p = 0.5) on the discordant pairs (A != B); for 0/1 scores this
                is exact McNemar.
  * Holm      : step-down adjustment over all comparisons in the family (family = every row below).
  * margin    : 5 % of the reference arm's total score; "meets margin" = lower cluster-CI bound > -margin.
Seed 20261203, 10,000 resamples. CPU only (numpy, scipy).
Usage: python stats/cluster_ci.py data data stats  (needs scipy)
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import binomtest

DATA, FRESH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
B = 10000
SEED = 20261203
MARGIN_REL = 0.05
M = "sculptattention_v0.1_score"


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def boot_case(d, rng):
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    return d[idx].sum(1)


def boot_cluster(d, labels, rng):
    labs = sorted(set(labels))
    groups = [d[[i for i, l in enumerate(labels) if l == g]] for g in labs]
    K = len(groups)
    out = np.zeros(B)
    for b in range(B):
        ks = rng.integers(0, K, size=K)
        tot = 0.0
        for k in ks:
            g = groups[k]
            tot += g[rng.integers(0, len(g), size=len(g))].sum()
        out[b] = tot
    return out


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def holm(p):
    m = len(p)
    order = np.argsort(p)
    adj = np.zeros(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


results = []
rng = np.random.default_rng(SEED)


def add(label, a, b, ref_total, labels=None, strata=None, margin=True, note=""):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    n = len(d)
    lo_c, hi_c = ci(boot_case(d, rng))
    if labels is not None and len(set(labels)) >= 4:
        lo, hi = ci(boot_cluster(d, labels, rng)); scheme = f"cluster ({len(set(labels))} task types)"
    elif strata is not None:
        # stratified: resample within each stratum
        s = np.zeros(B)
        for g in sorted(set(strata)):
            dg = d[[i for i, l in enumerate(strata) if l == g]]
            s += boot_case(dg, rng)
        lo, hi = ci(s); scheme = f"stratified by benchmark ({len(set(strata))})"
    else:
        lo, hi = lo_c, hi_c; scheme = "case-level (no cluster labels)"
    wins = int((d > 1e-9).sum()); losses = int((d < -1e-9).sum())
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    r = dict(comparison=label, n=n, diff=float(d.sum()), ci_case=[lo_c, hi_c], ci_cluster=[lo, hi], scheme=scheme,
             wins=wins, losses=losses, discordant=wins + losses, p_sign=float(p), note=note)
    if margin:
        m = MARGIN_REL * ref_total
        r.update(ref_total=float(ref_total), margin=float(m), meets_margin=bool(lo > -m),
                 meets_margin_case_ci=bool(lo_c > -m), smallest_rel_margin_met=float(max(0.0, -lo) / ref_total) if ref_total else None,
                 small_n=bool(n < 30))
    results.append(r)


# --- Qwen 64 development suite
q = rows(os.path.join(DATA, "qwen_ruler_64cases.csv"))
dn = [float(r["dense_score"]) for r in q]; me = [float(r[M]) for r in q]
add("Qwen 64: method - dense", me, dn, sum(dn), labels=[r["task"] for r in q])
T3 = [(1, 0, 1, 1, 1), (1, 1, 1, 0, 1), (1, .75, 1, 1, 1), (1, .75, 1, 1, 1), (1, .75, 1, 1, 1), (1, 1, .75, 1, 1),
      (.75, 1, .5, 1, 1), (1, .75, .75, 1, 1), (1, 1, 0, 0, 0), (1, 0, 1, 1, 1)]
for j, lab in ((1, "earlier baseline"), (2, "geometric + expansion"), (3, "linking R_max=16")):
    a = [t[4] for t in T3] + [0.0] * 54; b = [t[j] for t in T3] + [0.0] * 54
    add(f"Qwen 64: method - {lab}", a, b, 0, margin=False, note="development variant; per-case values of the 10 differing cases, 54 equal cases contribute 0; cluster labels not stored")

# --- Qwen 312 and 524K(16), with BFLA
for f, tag in (("qwen_ruler_312_bfla.csv", "Qwen 32K-128K (312)"), ("qwen_ruler_524k_bfla.csv", "Qwen 524K (16)")):
    t = rows(os.path.join(DATA, f))
    dn = [float(r["dense_score"]) for r in t]; me = [float(r[M]) for r in t]; bf = [float(r["bfla_score"]) for r in t]
    lab = [r["task"] for r in t]
    add(f"{tag}: method - dense", me, dn, sum(dn), labels=lab)
    add(f"{tag}: BFLA - dense", bf, dn, sum(dn), labels=lab)
    add(f"{tag}: method - BFLA", me, bf, sum(bf), labels=lab)

# --- Llama 20
t = rows(os.path.join(DATA, "llama31_8b_ruler_20cases.csv"))
dn = [float(r["dense_score"]) for r in t]; me = [float(r[M]) for r in t]
add("Llama 20: method - dense", me, dn, sum(dn), labels=[r["task"] for r in t])

# --- fresh sets
t = rows(os.path.join(FRESH, "qwen_ruler_524k_fresh_80cases.csv"))
P0 = [float(r["dense_score"]) for r in t]; BF = [float(r["bfla_score"]) for r in t]; AH = [float(r[M]) for r in t]
lab = [r["task"] for r in t]
add("Qwen 524K fresh (80): method - dense", AH, P0, sum(P0), labels=lab)
add("Qwen 524K fresh (80): method - BFLA", AH, BF, sum(BF), labels=lab)
add("Qwen 524K fresh (80): BFLA - dense", BF, P0, sum(P0), labels=lab)
t = rows(os.path.join(FRESH, "llama_ruler_128k_fresh_100cases.csv"))
P0 = [float(r["dense_score"]) for r in t]; SC = [float(r[M]) for r in t]
add("Llama 128K fresh (100): method - dense", SC, P0, sum(P0), labels=[r["task"] for r in t])

# --- Inkling
t = rows(os.path.join(DATA, "inkling2mini_long_context_30cases.csv"))
dn = [float(r["dense_score"]) for r in t]; me = [float(r[M]) for r in t]; bn = [r["benchmark"] for r in t]
add("Inkling all (30): method - dense", me, dn, sum(dn), strata=bn)
for bench in sorted(set(bn)):
    s = [i for i in range(len(t)) if bn[i] == bench]
    add(f"Inkling {bench} (10): method - dense", [me[i] for i in s], [dn[i] for i in s], sum(dn[i] for i in s))

# --- Holm over the whole family
adj = holm(np.array([r["p_sign"] for r in results]))
for r, a in zip(results, adj):
    r["p_holm"] = float(a); r["holm_sig_05"] = bool(a < 0.05)
# Holm within the registered-primary family (one comparison per model)
PRIMARY = ["Qwen 32K-128K (312): method - dense", "Llama 128K fresh (100): method - dense", "Inkling all (30): method - dense"]
for r in results:
    r["primary"] = r["comparison"] in PRIMARY
json.dump(results, open(os.path.join(OUT, "cluster_ci.json"), "w"), indent=1)

with open(os.path.join(OUT, "cluster_ci.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["comparison", "n", "diff", "ci_case_lo", "ci_case_hi", "ci_cluster_lo", "ci_cluster_hi", "cluster_scheme", "wins", "losses",
                "p_sign_exact", "p_holm", "holm_sig_0.05", "margin_5pct_of_ref", "meets_margin_cluster", "meets_margin_case_ci",
                "smallest_rel_margin_met", "n_lt_30"])
    for r in results:
        w.writerow([r["comparison"], r["n"], f"{r['diff']:.3f}", f"{r['ci_case'][0]:.3f}", f"{r['ci_case'][1]:.3f}", f"{r['ci_cluster'][0]:.3f}",
                    f"{r['ci_cluster'][1]:.3f}", r["scheme"], r["wins"], r["losses"], f"{r['p_sign']:.4f}", f"{r['p_holm']:.4f}", r["holm_sig_05"],
                    f"{r['margin']:.3f}" if "margin" in r else "", r.get("meets_margin", ""), r.get("meets_margin_case_ci", ""),
                    f"{r['smallest_rel_margin_met']:.4f}" if "margin" in r else "", r.get("small_n", "")])
for r in results:
    print(f"{r['comparison'][:44]:44s} n={r['n']:3d} d={r['diff']:+7.2f} cl=[{r['ci_cluster'][0]:+.2f},{r['ci_cluster'][1]:+.2f}] "
          f"case=[{r['ci_case'][0]:+.2f},{r['ci_case'][1]:+.2f}] w/l={r['wins']}/{r['losses']} p={r['p_sign']:.4f} holm={r['p_holm']:.4f} "
          f"m={r.get('margin', float('nan')):.2f} meets={r.get('meets_margin')} rel={r.get('smallest_rel_margin_met', float('nan'))}")
