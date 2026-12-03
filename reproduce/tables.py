"""One command per paper table, computed from the per-case files in data/ (CPU only, a few seconds).

    python reproduce/tables.py <table>        tables: see `python reproduce/tables.py --list`

Every table is recomputed from the CSV files; nothing is copied from the paper text. Sums are sums of per-case scores in [0, 1].
Speedup = dense prefill seconds / method prefill seconds on the same prompt. See docs/REPRODUCIBILITY.md for what each file holds.
"""
import csv, json, os, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
M = "sculptattention_v0.1"


def rd(name):
    return list(csv.DictReader(open(os.path.join(D, name), newline="", encoding="utf-8")))


def f(rows, k):
    return np.array([float(r[k]) for r in rows if r[k] != ""])


def sp(rows, arm=M):
    return np.array([float(r["dense_prefill_s"]) / float(r[arm + "_prefill_s"]) for r in rows])


def show(title, header, lines):
    print("\n" + title); print(" | ".join(header))
    for l in lines:
        print(" | ".join(str(x) if not isinstance(x, float) else f"{x:.3f}" for x in l))


def components():
    sys.path.insert(0, os.path.join(ROOT, "code"))
    from sculptattention.config import SCULPT, BN, TAIL, MIN_ROWS
    print("Table: constants of the five key sets (code/sculptattention/config.py)"); print(json.dumps(SCULPT)); print("page", BN, "tail", TAIL, "min_rows", MIN_ROWS)


def qwen64():
    r = rd("qwen_ruler_64cases.csv"); a = [x for x in r if x["length"] == "131072"]; b = [x for x in r if x["length"] == "524288"]
    s = sp(b)
    show("Qwen 64 cases (final row of the development table)", ["arm", "128K (48)", "524K (16)", "All (64)"],
         [["dense", f(a, "dense_score").sum(), f(b, "dense_score").sum(), f(r, "dense_score").sum()], [M, f(a, M + "_score").sum(), f(b, M + "_score").sum(), f(r, M + "_score").sum()]])
    print(f"524K speedup: mean of per-case ratios {s.mean():.3f}, min {s.min():.3f}, max {s.max():.3f}; density {f(b, M + '_density').mean():.4f}")
    print("Intermediate variants: only their per-case values on the differing cases are kept (see qwen_diff); the other 54 cases are equal in every variant.")


def qwen_diff():
    r = rd("qwen64_variant_scores.csv")
    show("Cases on which any variant differs", list(r[0].keys()), [list(x.values()) for x in r])


def bfla_ruler():
    r = rd("qwen_ruler_312_bfla.csv"); out = []
    for L in sorted({x["length"] for x in r}, key=int):
        g = [x for x in r if x["length"] == L]
        out.append([L, len(g), f(g, "dense_score").sum(), f(g, "bfla_score").sum(), f(g, M + "_score").sum(), sp(g, "bfla").mean(), sp(g).mean(), sp(g[1:]).mean()])
    show("Qwen RULER 32K-128K, 13 tasks x 8 docs per length", ["length", "n", "dense", "bfla", "method", "bfla speedup (all)", "method speedup (all)", "method speedup (first prompt dropped)"], out)
    print("Paper speedups drop the first prompt of each machine (warm-up); the CSV is in file order, so the last column is an approximation of that rule.")


def bfla_524k():
    r = rd("qwen_ruler_524k_bfla.csv")
    show("Qwen at 524K, 16 cases", ["arm", "sum score", "mean prefill s", "mean speedup"],
         [["dense", f(r, "dense_score").sum(), f(r, "dense_prefill_s").mean(), 1.0], ["bfla", f(r, "bfla_score").sum(), f(r, "bfla_prefill_s").mean(), sp(r, "bfla").mean()],
          [M, f(r, M + "_score").sum(), f(r, M + "_prefill_s").mean(), sp(r).mean()]])
    d = [x for x in r if abs(float(x["bfla_score"]) - float(x[M + "_score"])) > 1e-9]
    show("Cases where bfla and method differ", ["task", "doc", "dense", "bfla", "method"], [[x["task"], x["doc_id"], x["dense_score"], x["bfla_score"], x[M + "_score"]] for x in d])


def inkling_q():
    r = rd("inkling2mini_long_context_30cases.csv"); out = []
    for b in sorted({x["benchmark"] for x in r}):
        g = [x for x in r if x["benchmark"] == b]
        out.append([b, len(g), f(g, "dense_score").sum(), f(g, M + "_score").sum()])
    show("Inkling-2-Mini quality (sum of scores)", ["benchmark", "n", "dense", "method"], out)


def inkling_s():
    r = sorted(rd("inkling2mini_long_context_30cases.csv"), key=lambda x: int(x["prompt_tokens"]))
    show("Inkling-2-Mini prefill speedup by prompt length", ["benchmark", "case", "tokens", "speedup"], [[x["benchmark"], x["case_id"], x["prompt_tokens"], float(x[M + "_speedup"])] for x in r])


def llama20():
    r = rd("llama31_8b_ruler_20cases.csv"); s = sp(r)
    print(f"Llama 20 cases: dense {f(r,'dense_score').sum():.3f}, method {f(r,M+'_score').sum():.3f}; speedup mean {s.mean():.3f} median {np.median(s):.3f} range {s.min():.3f}-{s.max():.3f}; density {f(r,M+'_density').mean():.3f}")
    show("per case", ["task", "doc", "tokens", "dense", "method", "speedup"], [[x["task"], x["doc_id"], x["prompt_tokens"], x["dense_score"], x[M + "_score"], float(x[M + "_speedup"])] for x in r])


def _fresh(name, label):
    r = rd(name); s = sp(r)
    print(f"{label}: n={len(r)} dense {f(r,'dense_score').sum():.2f} method {f(r,M+'_score').sum():.2f}; speedup per case mean {s.mean():.3f} median {np.median(s):.3f} min {s.min():.3f} max {s.max():.3f}; density mean {f(r,M+'_density').mean():.4f}")
    return r


def qwen80():
    r = _fresh("qwen_ruler_524k_fresh_80cases.csv", "Qwen 524K fresh"); print("bfla sum", f(r, "bfla_score").sum(), "bfla speedup mean", round(sp(r, "bfla").mean(), 3))
    sys.argv = ["", D, "-"]; subprocess.run([sys.executable, os.path.join(ROOT, "stats", "paired_ci_fresh.py"), D, os.devnull], check=True)


def llama100():
    _fresh("llama_ruler_128k_fresh_100cases.csv", "Llama 128K fresh")
    subprocess.run([sys.executable, os.path.join(ROOT, "stats", "paired_ci_fresh.py"), D, os.devnull], check=True)


def ablation():
    r = rd("llama_ablation_16of20cases.csv"); arms = ["geometric_only", "geometric_plus_expansion", "geometric_plus_linking", "random_keys_full_method", M]
    out = []
    for a in arms:
        full = f(r, M + "_score"); x = f(r, a + "_score")
        out.append([a, x.sum(), int((x > full + 1e-9).sum()), int((x < full - 1e-9).sum()), f(r, a + "_density").mean()])
    show("Llama ablation on the 16 of 20 cases with per-case rows", ["arm", "sum", "better than full", "worse than full", "mean density"], out)
    print("dense (same 16 cases):", f(r, "dense_score").sum()); print("The 4 remaining cases are aggregate-only:", open(os.path.join(D, "llama_ablation_4cases_aggregate_only.csv")).read())


def mass():
    r = rd("attention_mass_6prompts.csv")
    show("Share of true attention mass held by 128 keys per segment", ["layer group", "key set", "mean", "ci95 over rows", "ci95 over prompts"],
         [[x["layer_group"], x["key_set"], float(x["mean_share"]), f'[{x["ci95_rows_lo"]}, {x["ci95_rows_hi"]}]', f'[{x["ci95_prompts_lo"]}, {x["ci95_prompts_hi"]}]'] for x in r])


def stats():
    subprocess.run([sys.executable, os.path.join(ROOT, "stats", "paired_ci.py"), D, os.devnull], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "stats", "paired_ci_fresh.py"), D, os.devnull], check=True)


def cluster_stats():
    """Two-stage cluster bootstrap intervals, exact sign tests, Holm adjustment and margin verdicts of the paper's statistics table (needs scipy)."""
    out = os.path.join(ROOT, "stats")
    subprocess.run([sys.executable, os.path.join(out, "cluster_ci.py"), D, D, out], check=True)


def speed_summary():
    for n, k in (("qwen_ruler_312_bfla.csv", "Qwen RULER 32K-128K"), ("qwen_ruler_524k_bfla.csv", "Qwen 524K (16)"), ("qwen_ruler_524k_fresh_80cases.csv", "Qwen 524K (80 fresh)"),
                 ("llama31_8b_ruler_20cases.csv", "Llama 20"), ("llama_ruler_128k_fresh_100cases.csv", "Llama 100 fresh")):
        r = rd(n); s = sp(r); print(f"{k}: mean speedup {s.mean():.3f}, median {np.median(s):.3f}, range {s.min():.3f}-{s.max():.3f}")
    r = rd("inkling2mini_long_context_30cases.csv"); s = np.array([float(x[M + "_speedup"]) for x in r]); print(f"Inkling 30: range {s.min():.2f}-{s.max():.2f}")


def spec():
    r = rd("spec_pilot_qwen.csv")
    show("Speculative-decoding pilot, Qwen3.8-27B (1 case per context, 1 run per arm)", ["context", "arm", "score", "prefill s", "total s", "tokens/verify", "identical to parent"],
         [[x["case"], x["arm"], x["score"][:5], x["prefill_s"], x["total_s"], x["tokens_per_verify"], x["tokens_identical_to_parent_arm"]] for x in r])


def inkling_spec():
    r = rd("spec_pilot_inkling.csv")
    show("Inkling-2-Mini serving-engine pilot (3 cases, 1 run per arm)", ["case", "arm", "TTFT s", "total s", "output tokens", "score"], [[x["case_id"], x["arm"], x["ttft_s"], x["total_s"], x["output_tokens"], x["score"]] for x in r])


def _boot(d, seed=20261203, nboot=10000):
    """Percentile 95 % CI of the SUMMED paired difference (resample cases), MDE = 2.8 x bootstrap SD. Same procedure as the paper's component tables."""
    d = np.asarray(d, dtype=float); n = len(d); rng = np.random.default_rng(seed); out = np.empty(nboot)
    for s in range(0, nboot, 500):
        m = min(500, nboot - s); out[s:s + m] = d[rng.integers(0, n, size=(m, n))].sum(axis=1)
    return np.percentile(out, 2.5), np.percentile(out, 97.5), 2.8 * out.std(ddof=1)


def _sign_p(w, l):
    """Exact two-sided binomial sign test on the cases that differ."""
    from math import comb
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def ablation_components():
    r = rd("component_ablation_qwen_llama.csv"); arms = ["geometric_only", "geometric_plus_expansion", "geometric_plus_linking", "random_hot_keys_full_method"]
    for model in ("Qwen3.8-27B", "Llama-3.1-8B-Instruct"):
        g = [x for x in r if x["model"] == model]; full = f(g, M); out = []
        for a in arms:
            x = f(g, a); lo, hi, mde = _boot(x - full)
            out.append([a, x.sum(), x.sum() - full.sum(), f"[{lo:+.2f}, {hi:+.2f}]", f"{int((x > full + 1e-9).sum())}/{int((x < full - 1e-9).sum())}/{int((abs(x - full) <= 1e-9).sum())}"])
        out += [[M, full.sum(), "", "", ""], ["dense", f(g, "dense").sum(), "", "", ""]]
        show(f"Component ablation (equal read density), {model}, {len(g)} cases", ["arm", "sum", "arm minus full", "95% CI", "W/L/T vs full"], out)
    print("Mean read densities per arm: data/component_ablation_mean_density.csv. Bootstrap: 10,000 resamples, seed 20261203, percentile CI of the summed difference.")


def geo_vs_random():
    r = rd("geometric_vs_random_multivalue_524k.csv"); out = []
    for lab, rows in (("primary (new cases)", [x for x in r if x["case_set"] == "primary_new_cases"]), ("earlier cases", [x for x in r if x["case_set"] == "earlier_cases"]), ("pooled", r)):
        d = f(rows, "random_score") - f(rows, "full_score"); lo, hi, mde = _boot(d); w = int((d > 1e-9).sum()); l = int((d < -1e-9).sum())
        out.append([lab, len(rows), d.sum(), f"[{lo:+.2f}, {hi:+.2f}]", f"{w}/{l}/{len(rows) - w - l}", _sign_p(w, l), mde,
                    f'{int(f(rows, "full_values_recovered").sum())}/{int(f(rows, "random_values_recovered").sum())}',
                    f'{int(f(rows, "full_stopped_early").sum())}/{int(f(rows, "random_stopped_early").sum())}'])
    show("Random minus full rule, RULER multi-value, 524K, Qwen3.8-27B", ["case set", "n", "random - full (sum)", "95% CI", "W/L/T (random)", "sign p", "MDE", "values recovered full/random", "stopped early full/random"], out)


TABLES = {k: v for k, v in globals().items() if callable(v) and k in (
    "components cluster_stats ablation_components geo_vs_random qwen64 qwen_diff bfla_ruler bfla_524k inkling_q inkling_s llama20 qwen80 llama100 ablation mass stats speed_summary spec inkling_spec").split()}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("--list", "-h"):
        print("tables:", " ".join(TABLES)); sys.exit(0)
    for t in sys.argv[1:]:
        TABLES[t]()
