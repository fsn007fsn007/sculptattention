# SculptAttention

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24794082.svg)](https://doi.org/10.5281/zenodo.24794082)

Training-free sparse attention for the **prefill** of long prompts. One rule is used for every sparse layer, nothing is trained or tuned per
model, and decoding stays dense.

> **Preprint, version 0.1.0. Not peer reviewed.** All results are preliminary. The samples are small, several
> comparisons are inconclusive, and numbers, interpretations and conclusions may change in later versions. Please cite it as a preprint.

Paper (PDF): [full](paper/SculptAttention.pdf) | [Part I, main paper](paper/SculptAttention_Main.pdf) | [Part II, extended](paper/SculptAttention_Extended.pdf)

Author: Fahad Alasmari, independent researcher. The author is not a native English speaker; AI language tools were used to improve the
wording and clarity of the text. The author is responsible for all content, experiments and claims.

## What the method is

For each key-value head and each 128-row query tile, a prefill step reads the union of five kinds of key pages and skips the rest:

1. **header**: the first 4,096 keys, dense;
2. **geometric hot keys**: a few keys per 4,096-key segment chosen by their distance from the segment's mean key, without looking at the query;
3. **local window**: the most recent pages, dense;
4. **stochastic expansion**: query-scored earlier pages for a random half of the units;
5. **structural linking**: pages that hold earlier occurrences of repeated token 6-grams.

The last 2,048 rows of a prompt are computed densely. Each ingredient has a precedent; the contribution is their joint use for training-free
prefill with one constant set, with whole-model measurements on three models (Qwen3.8-27B, Inkling-2-Mini, Llama-3.1-8B-Instruct).
The paper states what is and is not shown, including that non-inferiority on Llama-3.1-8B-Instruct at 128K is **not** shown.

## Repository layout

| Path | What it is |
|---|---|
| `paper/` | the manuscript: `SculptAttention.pdf` (full, Part I + Part II), `SculptAttention_Main.pdf` (Part I only), `SculptAttention_Extended.pdf` (Part II), LaTeX sources in `paper/src/` |
| `OPEN_EXPERIMENTS.md` | experiments that remain to be run, with set-ups, compute estimates and reporting rules. **Contributions are invited.** |
| `CONTRIBUTING.md` | how to report a reproduction or a new experiment; acknowledgement and co-authorship policy |
| `code/` | reference implementation (PyTorch, optional paged FlashAttention-3 path), CPU tests, Hugging Face integration for Llama-style models |
| `code/reference/` | independent NumPy reimplementation of the selection rule |
| `cases/` | case identifiers, prompt hashes, selection rules, generator pins, a script that rebuilds RULER prompts |
| `data/` | per-case results (scores, prefill times, read density, short answers) behind every table |
| `stats/` | paired bootstrap scripts and their outputs |
| `reproduce/tables.py` | recomputes each table of the paper from `data/` |
| `docs/` | `REPRODUCIBILITY.md` (seeds, constants, score channels, one command per table), `BENCHMARK_LICENCES.md` |
| `env/`, `SETUP.md` | pinned package lists and install steps per experiment |
| `GAPS.md` | what this release does not contain or could not verify |
| `MANIFEST.sha256` | SHA-256 of every file |

## Quick start (CPU only)

```bash
pip install numpy torch pytest && pip install -e code/
pytest code/tests                      # correctness checks of the method on CPU
python reproduce/tables.py --list
sha256sum -c MANIFEST.sha256           # verify the files
```

## Reproducing each table

Every table is recomputed from the CSV files in `data/` by one command (CPU, seconds). Details: `docs/REPRODUCIBILITY.md`.

| Paper content | Command |
|---|---|
| Five key sets and constants | `python reproduce/tables.py components` |
| Qwen 64-case development suite, variants | `python reproduce/tables.py qwen64`, `qwen_diff` |
| Qwen RULER 32K-128K and 524K with BFLA | `python reproduce/tables.py bfla_ruler`, `bfla_524k` |
| Inkling quality and speed | `python reproduce/tables.py inkling_q`, `inkling_s` |
| Llama 20 cases | `python reproduce/tables.py llama20` |
| Fresh Qwen 524K 80 cases | `python reproduce/tables.py qwen80` |
| Fresh Llama 128K 100 cases | `python reproduce/tables.py llama100` |
| Llama 20-case ablation (16 per-case rows, 4 aggregate-only) | `python reproduce/tables.py ablation` |
| component ablation at equal density, Qwen 14 and Llama 7 cases | `python reproduce/tables.py ablation_components` |
| geometric versus random hot keys, multi-value 524K | `python reproduce/tables.py geo_vs_random` |
| Attention mass | `python reproduce/tables.py mass` |
| Paired statistics | `python reproduce/tables.py stats` |
| Cluster intervals, Holm-adjusted sign tests, margin verdicts (statistics table) | `python reproduce/tables.py cluster_stats` (needs scipy) |
| Speedup summary | `python reproduce/tables.py speed_summary` |
| Appendices A and B (speculative-decoding pilots) | `python reproduce/tables.py spec`, `inkling_spec` |

## What is and is not included

Included: the reference implementation and tests; per-case results of every evaluated case; statistics scripts.
Not included: benchmark prompts or source texts (licences; `docs/BENCHMARK_LICENCES.md`), the serving-engine and hybrid-model adapters that
produced the Qwen and Inkling numbers, and model weights. The code in `code/` is a clean reference implementation tested against dense
attention and a float32 index-based reference; it was not re-run end to end on a real checkpoint for this release. See `GAPS.md`.

## Integrations

- **ExecuTorch CUDA backend (Muse-Glimmer-1.5-30B INT4, with and without dflash-2):** [`fsn007fsn007/sculptattention-executorch`](https://github.com/fsn007fsn007/sculptattention-executorch) — Triton op, ExecuTorch patch, prebuilt exports and measured time-to-first-token speed-ups against the published export (1.43x at 128K and 1.93x at 260K on an RTX 4090, 2.43x at 512K and 3.51x at 1M on an H100); quality at the default setting is not lossless on multi-needle retrieval, see its Limitations.
- **llama.cpp CUDA backend (Muse-Glimmer-1.5-30B GGUF, IQ2_M):** [`fsn007fsn007/sculptattention-llama.cpp`](https://github.com/fsn007fsn007/sculptattention-llama.cpp) — patch against upstream llama.cpp, opt-in with `LLAMA_SCULPT=1`; measured prefill speed-ups against dense on an RTX 4090 of 1.19x at 128K and 1.40x at 256K, outputs identical to dense on 5 needle prompts up to 98K.

## Open experiments and contributions

The author has limited compute. `OPEN_EXPERIMENTS.md` lists what remains to be done (powered non-inferiority runs, longer contexts, other
models, baselines, a fully causal selection rule, adversarial cases, independent reproduction). Reproductions that fail, null results and
negative results are as welcome as confirmations. See `CONTRIBUTING.md`.

## Licences

Code: Apache-2.0 (`LICENSE`, `NOTICE`). Paper: CC BY 4.0. Data tables hold scores, timings and short answers only; benchmark sources keep
their own licences. Llama 3.1 is used under the Llama 3.1 Community License; no Llama materials are distributed.

## Citation

The preprint is archived on Zenodo: [doi:10.5281/zenodo.24794082](https://doi.org/10.5281/zenodo.24794082) (version 0.1.0).
To cite all versions, use the concept DOI [10.5281/zenodo.24794081](https://doi.org/10.5281/zenodo.24794081). See also `CITATION.cff`.

> Alasmari, F. (2026). SculptAttention: Training-Free Sparse Attention via Geometric Selection, Stochastic Expansion, and Structural Linking.
> Preprint, version 0.1.0, not peer reviewed. Zenodo. https://doi.org/10.5281/zenodo.24794082

```bibtex
@misc{alasmari2026sculptattention,
  author    = {Alasmari, Fahad},
  title     = {{SculptAttention}: Training-Free Sparse Attention via Geometric Selection, Stochastic Expansion, and Structural Linking},
  year      = {2026},
  month     = dec,
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24794082},
  url       = {https://doi.org/10.5281/zenodo.24794082},
  note      = {Preprint, not peer reviewed}
}
```
