# SculptAttention

Copyright 2026 Fahad Alasmari

SculptAttention is a training-free sparse attention method for the **prefill** of long prompts. One rule is used for every sparse
layer, there is nothing to train or tune per model, and decoding stays dense. For each KV head and each 128-row query tile it reads a
union of five kinds of pages (header, geometric selection, local window, stochastic expansion, structural linking) and skips the rest.
This repository holds the reference implementation (PyTorch, with an optional FlashAttention-3 paged call), CPU tests, a
Hugging Face transformers integration for Llama-style models, and the per-case result tables behind the numbers below.

Author: Fahad Alasmari, Independent Researcher.

## Status: v0.1.0 (research code, small samples)

* Method version v0.1, release v0.1.0. This is research code. The evaluation sets are small (16 to 312 prompts per model); most
  differences to dense attention are inside the paired minimum detectable effect (MDE) and should be read as "no detectable
  difference", not as a proven gain or loss. See [Limitations](#limitations).
* The CPU reference path needs no GPU and no FlashAttention. The fast path (one paged FlashAttention-3 call per chunk) needs a
  CUDA GPU with `flash_attn_interface`.
* Not yet released: the serving-engine / hybrid-model (linear + full attention) adapters that produced the Qwen and Inkling numbers
  below. The Hugging Face integration here is a port of the harness used for the Llama numbers and has not been re-run against a
  real checkpoint in this release.

## Install

```bash
pip install -e .                 # torch, numpy
pip install -e ".[transformers]" # for the Hugging Face integration and scripts/run_ruler_case.py
pip install -e ".[test]"         # pytest
# optional: FlashAttention-3 (module flash_attn_interface) for the fast GPU path
```

## Quick CPU test

```bash
pytest
```

The tests run on CPU in under a minute: all pages selected equals dense attention; the sparse output equals an index-based float32
reference over the same selected keys; causality of the selections (see Limitations for the one case that does not hold); building
blocks (hot keys, n-gram linking, page tables).

## Run on one prompt with a Hugging Face model

```bash
python scripts/run_ruler_case.py --model meta-llama/Llama-3.1-8B-Instruct --prompt prompt.txt --refs "answer one,answer two"
```

It prints the answer, the prefill time and the score (fraction of reference strings found) for dense attention and for
SculptAttention. From Python:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sculptattention.hf_patch import register, sculpt

register()
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sculptattention")
ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
with sculpt(prompt_ids=ids):            # sparse prefill, dense decode
    out = model.generate(torch.tensor([ids]).cuda(), max_new_tokens=64, do_sample=False)
```

The prompt token ids are needed because structural linking looks for repeated token n-grams. Batch size 1.

The layer-level API is `sculptattention.sculpt_attend` (one sparse call) and `sculptattention.prefill` (whole prompt of one layer:
chunks, sparse region, dense tail).

## The method (v0.1)

Tokens are grouped in pages of 128; 32 pages form one segment. The unit of work is one KV head x one 128-row query tile. Prompts
below 4,096 rows are dense, the last 2,048 prompt rows are dense, and decode is dense. For every other unit the pages read are
the union of:

| Component | Rule |
|---|---|
| Header | the first segment (32 pages), in full |
| Geometric selection | per earlier complete segment, the 128 keys with the largest Euclidean distance from the segment's mean key (query-free), packed as one hot page (G=32, h=1, c=1, sal="euclid") |
| Local window | pages from Lp = floor((t - 8) / 32) * 32 up to the diagonal page (W=8) |
| Stochastic expansion | a seeded random 50 % of the units (seed lid\*100003 + c0) also read their top 6 % of causal pages by query-page score (x=0.06, f=0.5, sig="R", samp="none") |
| Structural linking | pages holding earlier occurrences of the tile's 6-grams that have 1..4 earlier occurrences (NG=6, RMAX=4, XLINK=0.03; at most max(8, 3 % of the causal pages) pages per unit) |

Final configuration (`sculptattention.SCULPT`):

```python
dict(G=32, h=1, c=1, W=8, sal="euclid", x=0.06, f=0.5, sig="R", samp="none", NG=6, RMAX=4, XLINK=0.03)
```

Keys keep their original RoPE positions, so packed pages are exact copies. Segments are packed once, from their own keys.

## Results summary

All numbers come from the per-case tables in [`data/`](../data/) (see [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md)). Scores are task scores in
[0, 1] summed over prompts, unless stated. Speedup = dense prefill time / method prefill time on the same prompt and machine
(NVIDIA H200-class GPU). `bfla` is an external sparse-prefill baseline run with its default configuration.

| Model | Benchmark | n | Dense | SculptAttention v0.1 | Prefill speedup |
|---|---|---|---|---|---|
| Qwen3.8-27B | RULER, 8 tasks, 128K and 524K | 64 | 57.75 | 57.00 (paired diff -0.75, MDE 2.89; 1 better, 1 worse) | 1.91x at 524K (1.85-1.96), density 9.1 % |
| Qwen3.8-27B | RULER, 13 tasks, 32K / 64K / 128K | 312 | 299.47 (95.98 %) | 296.27 (94.96 %); `bfla` 296.80 (95.13 %) | 1.40x / 1.34x / 1.31x (`bfla` 1.45x / 1.35x / 1.29x) |
| Qwen3.8-27B | RULER, 524K | 16 | 12.75 | 13.00; `bfla` 10.75 | 1.91x (`bfla` 1.88x), from means: 144.4 s, 75.8 s, 76.7 s |
| Llama-3.1-8B-Instruct | RULER, 64K-128K, 20 selected cases | 20 | 12.23 | 13.03 (paired diff +0.80, MDE 3.96) | mean 1.37x, median 1.41x (1.05-1.47), density 18.8 % |
| Inkling-2-Mini | LongBench v2 (accuracy) | 10 | 6/10 | 6/10 (identical per case) | 0.86x at 15K to 4.27x at 660K (range over the 10 cases) |
| Inkling-2-Mini | MRCR v2, 8 needles, 256K-512K (mean ratio) | 10 | 0.397 | 0.647 | 2.48x to 3.60x (270K-520K tokens) |
| Inkling-2-Mini | AA-LCR v1.1 (accuracy) | 10 | 6/10 | 8/10 | 1.26x to 1.57x (77K-123K tokens) |

Notes on reading the table:

* RULER 312, paired against dense: -3.20 summed score (MDE 4.79; 0 prompts better, 6 worse). Against `bfla`: -0.53 (MDE 3.62; 4 better,
  6 worse). The Qwen speedups for 32K-128K exclude the first prompt of each machine (warm-up); the CSV keeps all prompts.
* Inkling-2-Mini: one sample per case at temperature 1.0, so the MRCR and AA-LCR differences are not evidence of a gain. The sparse
  rule ran in a serving-engine kernel (not included here). Prefill is the time to the first token on a warm model; speedup depends
  strongly on length (the two prompts of about 15K-17K tokens were slower than dense, 0.86x-0.88x).
* Llama-3.1-8B: 20 cases, of which 6 were chosen because related variants had been affected on them, so the set is not
  representative. Prompt plus answer budget stay within the model's 131,072-token limit.

## Limitations

* Small samples; most differences are inside the MDE. Nothing here shows a quality gain over dense attention.
* The 64-case Qwen set was also used during development: RMAX=4 was chosen after inspecting results on a subset of it. Treat it as
  a development set, not a held-out test.
* The selection of units for stochastic expansion is a seeded random draw over all tiles of a call, and its quantile threshold
  depends on the number of tiles. A longer prompt with the same prefix therefore marks a different set of units
  (about 9 % of units differed in a 15K vs 20K test); units marked in both runs get the same pages. Header, hot keys, local window
  and structural linking are prefix-stable, and changing rows after a tile never changes that tile's selection
  (`tests/test_causality.py`).
* Speedups are measured end-to-end for prefill on long prompts; short prompts (about 15K-17K tokens) were slower than dense because
  of selection overhead. Decode is not accelerated.
* Only `sal="euclid"`, `samp="none"` and `c=1` are implemented in this release.
* The Hugging Face integration supports batch size 1 and calls with key length equal to query length (prefill) for the sparse
  path; everything else runs dense.
* The fast path has been exercised only inside the research harnesses; the repository tests cover the CPU reference path.

## Contributing results

Open an issue with the model, prompt length, benchmark, dense and method scores, prefill times and the commit used. Negative and
null results are as welcome as positive ones.

## Citation

```
Fahad Alasmari. SculptAttention: Training-Free Sparse Attention via Geometric Selection, Stochastic Expansion, and Structural
Linking. Version 0.1.0, 2026. DOI: to be added.
```

See `CITATION.cff`.

## Licence

Code: Apache License 2.0 (see `LICENSE`). Paper: CC BY 4.0.
