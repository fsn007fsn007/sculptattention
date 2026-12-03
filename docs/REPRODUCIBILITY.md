# Reproducibility details

This file states, in one place, the details a reader needs to repeat the experiments: how the selections are seeded, how the
three query and three page representatives are built, the two score channels, chunk size, and what each data file holds. Code
references are to `code/sculptattention/`.

## 1. Seed formula (stochastic expansion)

Stochastic expansion marks a random half of the units of each key-value head. A unit is one KV head x one 128-row query tile.

```
seed  = layer_index * 100003 + c0
g     = torch.Generator()  (CPU)  .manual_seed(seed)
draw  = torch.rand(Hkv, QB, generator=g)          # one uniform number per (KV head, query tile)
```

* `layer_index` is the model's decoder-layer index (0-based over all layers, so for Qwen3.8-27B the sparse layers are 3, 7, ..., 63).
* `c0` is the index, in 128-row pages, of the first query row of the current prefill chunk. With the chunk size 32,768 the values
  are 0, 256, 512, ... (`c0 = chunk_start_row / 128`). It is not a row offset.
* `QB` is the number of 128-row query tiles in the chunk's sparse region.
* Per KV head, among the units that have at least one packed segment before their local window ("usable" units), the units whose
  draw is in the top `ceil(f * n_usable)` (f = 0.5) are marked. The marking is therefore a quantile of the draws of that call, not an
  independent coin per unit; it depends on the number of usable units, i.e. on the prompt length and chunk. This is a property of
  v0.1 and is stated as a limitation in the paper (a longer prompt with the same prefix marks a different set of units).
* The draw uses the CPU generator and is moved to the GPU afterwards, so it is identical on every machine for the same
  (layer, chunk, tile count).
* Source: `expansion.py::expansion_units`, `expansion.py::quantile_mask`.

Other seeds in the release:

| Where | Seed |
|---|---|
| RULER case generation, the earlier sets (64-case suite, 312 prompts, 524K 16 cases, Llama 20 cases) | 42 |
| RULER case generation, the fresh sets (80 cases at 524K, 100 cases at 128K, the attention-mass prompts) | 20261203 |
| Bootstrap statistics (all tables) | 20261203 |

## 2. Representatives and the two score channels

An expanded unit ranks the earlier *packed* pages (pages of the hot-key segments, header excluded) by a cheap score and keeps the best
`round(x * (t + 1))` of them (x = 0.06, t = the tile's page index), at most all usable pages.

**Three representatives per page** (`geometry.py::page_summaries`; computed once per packed page, in float32, stored in the key dtype):

1. mean key of the 128 keys of the page;
2. peak key: the key with the largest dot product with the page's mean key;
3. outlier key: the key with the largest squared distance from the page's mean key.

**Three representatives per unit** (`expansion.py::query_summaries`; computed over all 128 rows x all query heads of the KV group,
float32):

1. mean query;
2. peak query: the row with the largest dot product with the mean query;
3. outlier query: the row with the largest squared distance from the mean query.

**Score matrix.** The 3 x 3 dot products between the unit's representatives and each page's representatives form a table
`s[q, p]`. Two channels take the maximum over fixed index pairs `(query rep, page rep)` (0 = mean, 1 = peak, 2 = outlier):

* peak channel: pairs (0,1), (1,0), (1,1), (1,2), (2,1);
* outlier channel: pairs (0,2), (2,0), (2,2), (2,1), (1,2).

Pages are not scored by one number. Each channel's top pages are taken in rank order and the two rankings are **interleaved**:
priority `2 * rank + channel` (peak channel = 0, outlier channel = 1), the best (lowest) priority of a page over both channels
wins, and the pages with the lowest priorities are kept. Source: `expansion.py::choose_pages`, constants `PEAK_PAIRS`, `OUT_PAIRS`.

## 3. Other fixed constants

| Item | Value | Source |
|---|---|---|
| Page size, segment | 128 keys, 32 pages | `config.py` |
| Hot keys per segment | 128, the largest squared Euclidean distance from the segment's mean key, packed as one page | `geometry.py::euclid_scores` |
| Header | first segment (32 pages) in full | `pages.py` |
| Local window | pages from `floor((t - 8) / 32) * 32` to the diagonal | `pages.py::plan` |
| Structural linking | 6-grams of token ids with 1..4 earlier occurrences; at most `max(8, ceil(0.03 (t+1)))` pages per unit | `linking.py` |
| Dense regions | prompts or chunks under 4,096 rows; the last 2,048 prompt rows; all decoding | `config.py`, `attention.py::prefill` |
| Prefill chunk | 32,768 rows | `attention.py::prefill` default, `chunk=` |
| Attention call | one paged FlashAttention-3 call per chunk (GPU); pure-torch reference on CPU | `attention.py` |
| Correctness gates | (1) all pages selected equals dense, relative error <= 1e-3 per layer on a real model; (2) sparse output equals a float32 index-based reference over the same key set | `tests/`, `scripts/` |

## 4. What each data file holds

All files hold scores, timings and short answers (<= 200 characters; longer answers are left empty). They hold **no prompts and no
benchmark text**; prompts are rebuilt from the official sources (`cases/README.md`) and checked by SHA-256.

| File | Cases | Paper table / statement |
|---|---|---|
| `data/qwen_ruler_64cases.csv` | 64 | Qwen 64-case development suite; the final-variant row of its table; the difference table needs `data/qwen64_variant_scores.csv` |
| `data/qwen64_variant_scores.csv` | 10 | per-case scores of the intermediate variants on the cases where any variant differs (the other 54 cases are equal in every variant) |
| `data/qwen_ruler_312_bfla.csv` | 312 | Qwen RULER 32K-128K, dense / BFLA / method |
| `data/qwen_ruler_524k_bfla.csv` | 16 | Qwen at 524K, dense / BFLA / method |
| `data/llama31_8b_ruler_20cases.csv` | 20 | Llama-3.1-8B 20-case set |
| `data/inkling2mini_long_context_30cases.csv` | 30 | Inkling quality and speed tables |
| `data/qwen_ruler_524k_fresh_80cases.csv` | 80 | fresh Qwen 524K set, three arms; per-case prefill seconds, read density, answers |
| `data/llama_ruler_128k_fresh_100cases.csv` | 100 | fresh Llama 128K set, two arms |
| `data/llama_ablation_16of20cases.csv` | 16 of 20 | component ablation (see GAPS.md: the per-case rows of 4 cases are lost; their per-arm sums are in `llama_ablation_4cases_aggregate_only.csv`) |
| `data/attention_mass_6prompts.csv`, `attention_mass_prompts.csv` | 6 prompts x 512 sampled rows | attention-mass table |
| `data/spec_pilot_qwen.csv` | 3 contexts x 4 arms | appendix A table |
| `data/spec_pilot_inkling.csv` | 3 cases x 4 arms | appendix B table (values as reported; the per-token logs of the engine are not part of this release) |
| `data/summary.json` | - | aggregates and paired statistics of the earlier sets |
| `stats/paired_ci.json`, `stats/paired_ci.txt`, `stats/cluster_ci.json`, `stats/cluster_ci.csv`, `stats/paired_ci_fresh.json` | - | outputs of the two statistics scripts |
| `cases/case_ids.csv` | 206 | case id, task, length, prompt SHA-256 for the fresh sets |

Arm names: `dense` = stock attention; `sculptattention_v0.1` = the method; `bfla` = the external baseline in its default
configuration. In the ablation file: `geometric_only` (hot keys + header + window), `geometric_plus_expansion`,
`geometric_plus_linking`, `random_keys_full_method` (the full method with random keys in place of the geometric hot keys, at equal
measured read density) and `sculptattention_v0.1` (the full method).

## 5. One command per table

Run from the release root. Every command is CPU only, reads `data/`, and prints the table recomputed from the per-case rows.

| Paper table | Command |
|---|---|
| Five key sets and constants | `python reproduce/tables.py components` |
| Qwen 64-case suite | `python reproduce/tables.py qwen64` |
| Qwen cases where variants differ | `python reproduce/tables.py qwen_diff` |
| Qwen RULER 32K-128K with BFLA | `python reproduce/tables.py bfla_ruler` |
| Qwen at 524K with BFLA | `python reproduce/tables.py bfla_524k` |
| Inkling quality | `python reproduce/tables.py inkling_q` |
| Inkling speed by length | `python reproduce/tables.py inkling_s` |
| Llama 20 cases | `python reproduce/tables.py llama20` |
| Fresh Qwen 80 cases | `python reproduce/tables.py qwen80` |
| Fresh Llama 100 cases | `python reproduce/tables.py llama100` |
| Llama 20-case ablation | `python reproduce/tables.py ablation` |
| Component ablation at equal density, Qwen 14 / Llama 7 cases | `python reproduce/tables.py ablation_components` |
| Geometric versus random hot keys, multi-value 524K | `python reproduce/tables.py geo_vs_random` |
| Attention mass | `python reproduce/tables.py mass` |
| Paired statistics (all comparisons) | `python reproduce/tables.py stats` |
| Cluster intervals, Holm-adjusted sign tests, margin verdicts (statistics table) | `python reproduce/tables.py cluster_stats` (needs scipy) |
| Speedup summary | `python reproduce/tables.py speed_summary` |
| Appendix A | `python reproduce/tables.py spec` |
| Appendix B | `python reproduce/tables.py inkling_spec` |

To re-run a table from model outputs instead of from the saved rows you need a GPU, the stack of `SETUP.md`, and the prompts
rebuilt by `cases/build_ruler_prompts.py`. The reference path in this release (`code/scripts/run_ruler_case.py`, one prompt, one
model, dense vs sparse) is a port of the research harness that produced the tables; it passes the correctness gates but has not
been re-run end to end against a real checkpoint (README). Timings depend on the GPU, driver and library builds listed in `SETUP.md`.
