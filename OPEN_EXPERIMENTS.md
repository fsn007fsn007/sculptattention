# Open experiments for SculptAttention (v0.1 preprint)

SculptAttention v0.1 is a preprint and has not been peer reviewed. The author is an independent researcher with limited compute, so the
experiments below could not be run. Researchers and practitioners with access to GPUs are invited to reproduce, validate, challenge and extend
the reported findings. All contributions will be acknowledged, and substantial scientific contributions will be considered for co-authorship in
future versions, where appropriate.

Compute figures are rough estimates in GPU-hours on one H200-class GPU for the full-size run; most items can be piloted in 1-2 GPU-hours first.
Please run a pilot before a full run and report null and negative results too.

## General reporting rules (all experiments)

- Fix the case list, model revision, decoding settings and analysis script before running; publish them with the results.
- Greedy decoding unless the experiment says otherwise. Run all arms of a case on the same machine.
- Report paired differences with a 95 % paired bootstrap interval (resample cases; resample documents or task types where cases share a generator) and an
  exact two-sided sign test on the cases that differ. Do not drop cases; list every loss.
- Non-inferiority claims use a margin of 5 % of the dense total score, stated before the run. Say which claims are the primary ones.
- How to report back: open an issue in the repository (title "Result: <experiment name>") with the case list, per-case scores for every arm, the
  code revision of your run, GPU type and library versions, and a short summary. Pull requests that add scripts are welcome.

## 1. Powered non-inferiority run, Llama-3.1-8B-Instruct, 128K

- Goal: decide whether SculptAttention v0.1 is non-inferior to dense attention on a model where all layers are sparse. The 100-case set in the paper is under-powered.
- Setup: Llama-3.1-8B-Instruct, 128K context, RULER task types, freshly generated, text-disjoint from every set in the paper.
- Cases: 520 to 840 per arm (registered power calculation with design effect). Arms: dense, SculptAttention v0.1. Compute: about 10 GPU-hours.
- Confirms the paper: lower end of the interval of (method minus dense) above minus 5 % of the dense total. Challenges it: lower end below the margin with the point estimate more than 3 points down.

## 2. Powered run, Qwen3.8-27B, 524K

- Goal: the same question at the length where the speedup is largest.
- Setup: Qwen3.8-27B, 524K tokens, fresh RULER cases. Cases: 520 to 840 per arm (registered power calculation with design effect). Arms: dense, SculptAttention v0.1, one kernel-level sparse baseline. Compute: about 30 GPU-hours.
- Confirms: non-inferior to dense at 5 %, speedup of about 1.8 times or more at 524K reproduced. Challenges: a loss beyond the margin or a speedup clearly below 1.8 times.

## 3. Fully causal selection rule

- Goal: design and test a selection rule in which the key set of each tile uses only earlier tokens, so that prefix caching and causal (teacher-forced) perplexity become valid. The method as released lets the key set of a row depend on up to 127 later rows of its tile and on the prompt length. No such variant is built or tested yet; this is an open design and evaluation task.
- Setup: once a candidate rule exists, check that perturbing tokens after a row changes no earlier output, then repeat the fresh sets of items 1 and 2 on real models. Add held-out long documents (books, code, logs), 8K to 128K positions, for per-position KL to dense, top-1 and top-5 agreement, perplexity and a prefix-cache reuse test.
- Arms: dense, the current method, the causal candidate. Compute: unknown until a rule exists; a pilot of a few GPU-hours is suggested first.
- Confirms: quality and speed within noise of the current method, small and stable KL to dense, perplexity ratio close to 1. Challenges: a quality loss on multi-value or link-dependent tasks, or KL growing with position.

## 4. Powered component tests

- Goal: the paper shows only partial component value on small samples (random versus geometric hot keys on multi-value 524K; expansion without links on Qwen).
- Setup: equal measured read density for every arm, calibrated on CPU.
- Cases: 100 Llama 128K cases and 80 Qwen 524K cases. Arms: full rule; random hot keys; no expansion (budget to geometric keys); no links (budget to expansion); geometric keys only; plus
  alternatives to the 50 % expansion draw (all units at half the budget; guided selection). Compute: about 15 GPU-hours.
- Confirms: random hot keys and the no-link arm below the full rule with intervals excluding zero. Challenges: ties, which would show the components do not matter on these tasks.

## 5. More multi-value cases at 524K

- Goal: make the geometric-versus-random result decisive. The paper reports a loss of 2.5 of 20 for random keys, sign test p = 0.065.
- Setup: Qwen3.8-27B, 524K, RULER multi-value, about 40 new cases. Arms: full rule, random hot keys at equal density. Compute: about 2 GPU-hours.
- Confirms: pooled interval excludes zero and the sign test p is below 0.05. Challenges: pooled difference near zero.

## 6. Other baselines in one harness

- Goal: only one competing method was compared in the paper.
- Setup: MInference, FlexPrefill, XAttention, SampleAttention; some need a port for head size 256. Cases: the 20 Llama and 80 Qwen 524K cases of the paper first. Compute: about 30 GPU-hours.
- Confirms: SculptAttention is close to or above these at similar speed. Challenges: a baseline that is clearly better at equal speed.

## 7. Quality-time curves

- Goal: a single operating point hides the trade-off. Vary the read density of this method and the budget or threshold of each baseline at 3-4 points; plot score against prefill time with intervals.
  Cases: 100 Llama 128K, 80 Qwen 524K. Compute: about 25 GPU-hours.
- Confirms: the method is on or near the frontier. Challenges: dominated at every operating point.

## 8. Seeds of the expansion draw

- Goal: the draw is the only random part. Run 5 seeds on the 20 Llama cases (pilot) and then 100 cases; report mean, standard deviation and the number of cases whose outcome flips with the seed. Compute: about 12 GPU-hours.
- Confirms: seed-to-seed standard deviation much smaller than the differences reported. Challenges: flips on many cases.

## 9. Adversarial cases

- Goal: test the stated failure conditions. Generators: a distractor that repeats a key with a wrong value 3-16 times; near-identical identifiers (edit distance 1-3); a needle placed in a block built to have near-mean keys.
- Cases: 3 types of 30 to 100 cases at 128K on Llama. Arms: dense, full rule, no-link. Compute: about 8 GPU-hours.
- Confirms: failures only where the paper predicts them. Challenges: failures elsewhere, or no failures where the paper predicts them.

## 10. Memory and per-component time

- Goal: memory figures in the paper are formulas; selection cost is only partly broken down.
- Setup: peak allocated memory, packing and page-table buffers, and per-component timers (hot keys, packing, n-gram table, page scoring, page tables, attention call, rest of model) on Llama 128K and Qwen 524K, dense against sparse.
  Compute: about 1 GPU-hour.
- Confirms: measured memory close to the formula and selection a small share of prefill. Challenges: memory growth or selection cost above what the paper states.

## 11. Throughput and latency under concurrency

- Goal: single-sequence speedups may not carry over to serving.
- Setup: a serving stack with the method as a prefill hook, Poisson arrivals, concurrency 1-16, prompts 32K-512K; report throughput, time to first token (P50, P95, P99) and memory. Compute: about 9 GPU-hours.
- Confirms: the speedup holds under load. Challenges: the benefit disappears at higher concurrency.

## 12. More models and other GPUs

- Goal: generality is shown on three models and one GPU type.
- Setup: one or two all-global-attention models of 12-14B parameters, 20 then 100 cases at 128K, dense against sparse; one or two other GPU types for the speed check. Compute: about 6-10 GPU-hours.

## 13. Realistic domains

- Goal: the evidence is on synthetic and benchmark prompts.
- Setup: code repository question answering, long-document QA, table lookup, log anomalies, multi-turn recall, multilingual QA; 6 documents per domain at first, 100 to 128K tokens, dense against sparse, graded by exact match or a fixed open judge. Compute: about 9 GPU-hours.
- Confirms: no loss beyond the margin in any domain. Challenges: a domain with a clear loss, especially long code or tables.

## 14. Independent reproduction

- Goal: the strongest check of the whole report. Reproduce the main tables from the released case lists and code on your own hardware and report every difference. Compute: about 13 GPU-hours.
