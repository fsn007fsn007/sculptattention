# Data: per-case result tables

These tables hold, for every evaluated case, the scores and prefill times of dense attention and of SculptAttention v0.1 (and of an
external baseline, `bfla`, where it was run). They contain **no prompts and no benchmark source text**. Model answers are included
only as short strings (at most 200 characters; longer answers are left empty).

Arm labels: `dense` (stock attention), `sculptattention_v0.1` (the method in this repository), `bfla` (an external sparse-prefill
baseline, default configuration, run on the same machine and prompts).

Common columns: `task`, `length` (nominal context bucket in tokens), `doc_id` (document index inside the task/length group),
`prompt_sha16` (first 16 hex characters of the SHA-256 of the prompt text, UTF-8), `<arm>_score`, `<arm>_prefill_s` (wall-clock
seconds of the prefill, one sample per case), `<arm>_speedup` (dense prefill seconds / arm prefill seconds on the same prompt),
`<arm>_density` (share of causal key pages read, mean over the sparse layers; empty if not recorded), `<arm>_answer`.

| File | Cases | Model | Benchmark | Notes |
|---|---|---|---|---|
| `qwen_ruler_64cases.csv` | 64 | Qwen3.8-27B (hybrid linear / full attention; the 16 full-attention layers are sparse) | RULER, 8 tasks: 6 docs at 128K and 2 docs at 524K per task | greedy decoding, answer cap 128 tokens |
| `qwen_ruler_312_bfla.csv` | 312 | same | RULER, 13 tasks x 32K / 64K / 128K x 8 docs | adds `bfla`; where a case was run more than once the last run in file order is kept |
| `qwen_ruler_524k_bfla.csv` | 16 | same | RULER at 524K (8 tasks x 2 docs) | adds `bfla`; YaRN set to 524,288 |
| `llama31_8b_ruler_20cases.csv` | 20 | Llama-3.1-8B-Instruct | RULER, 64K-128K (token counts with the Llama tokenizer in `prompt_tokens`) | `length_bucket` is the nominal RULER length; `answer_budget_tokens` is the per-task generation cap |
| `inkling2mini_long_context_30cases.csv` | 30 | Inkling-2-Mini | LongBench v2, MRCR v2 8-needle, AA-LCR v1.1 (10 each) | one sample per case at temperature 1.0; `*_prefill_s` is time to first token on a warm model; `*_total_s` and `*_output_tokens` include sampled reasoning and are noisy |
| `summary.json` | - | all | - | aggregates recomputed from the tables, plus paired statistics (summed paired difference, bootstrap MDE = 2.8 x SD, better / worse counts; `read_all_check_max_rel_err` is the largest relative error between the sparse path with every page selected and dense attention, measured before scoring) |

Scores: RULER tasks use the benchmark's string-match scoring (fraction of reference strings found, so multi-answer tasks can score
0.25 steps). MRCR is the benchmark's sequence-similarity ratio in [0, 1]. LongBench v2 and AA-LCR are 0 / 1 per case (AA-LCR judged
by an open model instead of the official judge). The Inkling scores in the CSV are the values in the graded results file; the graded
file is marked partial, so treat these 30 rows as the final word only for the cases it lists.

## How the cases were selected

The case lists are fixed; they were not drawn to favour the method, but several were used during development, so none of them is a
clean held-out set.

* **Qwen 64 cases:** a fixed list of RULER documents: for each of 8 task types (single needle 3, multi-key 2 and 3, multi-query,
  multi-value, variable tracking, two question-answering tasks) documents 6-11 at 128K and documents 2-3 at 524K. Earlier
  development runs of related variants used the same list, and the RMAX=4 setting was chosen after looking at results on a
  subset of these cases.
* **Qwen 312 cases:** documents 0-7 of every RULER task type (13) at 32K, 64K and 128K.
* **Qwen 524K, 16 cases:** documents 2-3 of 8 task types at 524K (the same 524K documents as in the 64-case list).
* **Llama 20 cases:** 6 cases chosen because related variants or dense attention had differed on them in earlier runs (hard cases),
  and 14 fixed fillers not chosen by outcome (cases from earlier Llama tests, or document 6 of the 128K group per task, or the first
  document of the task). Cases that do not fit in 131,072 tokens with the answer budget were excluded, so there are no 524K
  cases. The set is therefore enriched for difficult cases and is not representative.
* **Inkling 30 cases:** 10 per benchmark, chosen once by a seeded stratified draw (LongBench v2 by difficulty, length class and
  domain, excluding items above 1M tokens; MRCR by length bin and needle ordinal; AA-LCR by category and length tertile).

## Rebuilding the prompts without redistributing text

* **RULER** (NVIDIA RULER): generate the data with the official generator (`scripts/data/prepare.py` of the RULER repository) for the
  tasks `niah_single_*`, `niah_multikey_*`, `niah_multiquery`, `niah_multivalue`, `vt`, `cwe`, `fwe`, `qa_1` (SQuAD) and `qa_2`
  (HotpotQA), with the tokenizer of the model and the nominal sequence length. Compute the SHA-256 of each generated prompt and compare
  the first 16 hex characters with `prompt_sha16`. A prompt is the same prompt only if the hash matches; the generator commit, patch,
  seed (42 for the earlier sets, 20261203 for the fresh sets) and tokenizer revision are given in `../cases/README.md`. For the earlier sets
  (64, 312, 16, 20 cases) only the 16-hex-character hash is published; the fresh sets have full SHA-256 values in `../cases/case_ids.csv`.
  Where hashes differ, results are not directly comparable.
* **LongBench v2:** the official dataset `zai-org/LongBench-v2` on the Hugging Face hub; `case_id` is `LB2-` plus the dataset's
  `_id`. Prompt template: the official zero-shot template of the LongBench repository (no chain of thought).
* **MRCR v2 (8 needles):** the official dataset `openai/mrcr` (8-needle files); `MRCR8-0-N` is the row number N of that subset as
  used in our run list. Check against `prompt_tokens` (counted with the Inkling tokenizer and chat template).
* **AA-LCR v1.1:** the official dataset `ArtificialAnalysis/AA-LCR`; `AALCR-N` is question number N in our run list. Check against
  `prompt_tokens`.

For the Llama and Qwen tables the model-specific token counts depend on the tokenizer and chat template; `prompt_tokens` is given
where it was recorded.

## Files added in release v0.1 (fresh sets and appendices)

`qwen_ruler_524k_fresh_80cases.csv`, `llama_ruler_128k_fresh_100cases.csv`, `llama_ablation_16of20cases.csv`,
`llama_ablation_4cases_aggregate_only.csv`, `qwen64_variant_scores.csv`, `attention_mass_6prompts.csv`, `attention_mass_prompts.csv`,
`spec_pilot_qwen.csv`, `spec_pilot_inkling.csv`: see `../docs/REPRODUCIBILITY.md`, section 4. Arm column prefixes follow the same rule
as above. For the fresh sets `doc_id` is 1000 + the index of the generator row (as in `../cases/case_ids.csv`).

## Component-ablation and hot-key files

| File | Cases | Content |
|---|---|---|
| `component_ablation_qwen_llama.csv` | 14 Qwen3.8-27B + 7 Llama-3.1-8B-Instruct | per-case scores of dense attention, geometric keys only, geometric + expansion, geometric + linking, random hot keys with the full rule, and the full rule, at equal read density; selected "sensitive" cases (a selected sample, not a random one); `prompt_sha256` = SHA-256 of the prompt text |
| `component_ablation_mean_density.csv` | - | mean read density per arm and model |
| `geometric_vs_random_multivalue_524k.csv` | 20 new + 8 earlier | RULER multi-value at 524K on Qwen3.8-27B: score, values recovered, values listed and whether the list stopped early (listed < targets), for the full rule and the full rule with random hot keys. `case_set` is `primary_new_cases` (generator seed 20261204, document ids 2000-2019, text-disjoint from every earlier set) or `earlier_cases` |

Scores are fractions of the reference strings found (steps of 0.25 for four values). Commands: `python reproduce/tables.py ablation_components`
and `python reproduce/tables.py geo_vs_random`; both use the paper's bootstrap (10,000 resamples, seed 20261203, percentile CI of the summed
paired difference, MDE = 2.8 x bootstrap SD) and an exact two-sided sign test.
