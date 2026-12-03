# Cases: IDs, selection rules, build script

No benchmark text is redistributed (docs/BENCHMARK_LICENCES.md). What is published instead: case IDs, SHA-256 hashes of the exact prompt
text, a script that regenerates the prompts from the official sources, and the pinned inputs of that script.

## Files

| File | Content |
|---|---|
| `case_ids.csv` | the 206 cases of the fresh sets: set (C1 attention-mass prompts, C2 ablation list, C3 Qwen 524K, C4 Llama 128K), case id (`ruler_<task>_<length>:d<id>`), task, nominal length, prompt length in Qwen-tokenizer tokens, SHA-256 and first 16 hex characters of the prompt |
| `build_ruler_prompts.py` | regenerates prompts with the official RULER generator and compares the SHA-256 of every prompt (C3, C4, C1) |
| `ruler_generator.patch.txt` | the patch applied to the RULER checkout (unchanged from the one used for every set): clamps one word-list bound and speeds up token counting; it does not change any generated prompt |
| `../data/*.csv` | per-case scores and timings with the 16-character prompt hash for the earlier sets |

## Pinned generator inputs

| Input | Value |
|---|---|
| RULER | `github.com/NVIDIA/RULER`, commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a`, plus `ruler_generator.patch.txt` (SHA-256 of the patch file: `3b54f4059cee70d9b5b24e2047fb71dd2b79edc3365355e35aee9ad62eefb07d`) |
| Tokenizer used by the generator | tokenizer files of `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, for both models |
| Seeds | 42 for the earlier sets, 20261203 for the fresh sets |
| Prompt text | `row["input"] + " " + row["answer_prefix"].strip()`; for `niah_multikey_2` and `niah_multikey_3` rows with an ambiguous key (a key not named exactly twice) are dropped first |
| Check | the recipe was validated by regenerating seed-42 prompts at 32K and matching the stored prompt hashes byte for byte |

## Selection rules

* **C3 (Qwen3.8-27B, 524,288 tokens, 80 cases):** 8 tasks (single needle 3, multi-key 2, multi-key 3, multi-query, multi-value,
  variable tracking, HotpotQA, SQuAD) x 10. Per task the first 10 generator rows (after the multikey filter) that pass the overlap gates
  below. `doc_id = 1000 + row index`.
* **C4 (Llama-3.1-8B-Instruct, 131,072 nominal, 100 cases):** 10 tasks (the 8 above plus common-word and frequent-word extraction) x 10.
  Per task the first 10 rows that pass the overlap gates and satisfy `prompt tokens (Llama tokenizer) + answer budget <= 131,072`
  (budgets: needle 128, variable tracking 30, question answering 32, common words 120, frequent words 50).
* **C1 (attention-mass prompts, 6):** for each of cwe, fwe, niah_multikey_2, niah_multikey_3, niah_multiquery, niah_multivalue the
  C4 case with the lowest doc index.
* **C2 (Llama ablation, 20):** the 20 cases of the earlier Llama set, unchanged (their 16-character hashes are in
  `data/llama31_8b_ruler_20cases.csv`).
* **Overlap gates.** A candidate row is rejected if its full prompt, its last 3,000 characters, any needle key-value pair, a needle answer
  value equal to an earlier answer value, a variable-tracking chain, a question-answering question, or a common/frequent-word target
  tuple already occurs in any case file used earlier in development (2,194 earlier prompts were checked). No model output was read
  when the cases were chosen. The earlier development prompts are not published, so the gates cannot be re-run by outsiders; they only
  decide which generator rows were skipped, and the listed rows can be rebuilt and verified by hash without them.
  Question-answering rows were skipped in large numbers (about 110 of the first 120 generator rows per task) because their questions
  repeat earlier ones; the id ranges of C3 and C4 reflect this.

## Rebuild and verify

```bash
git clone https://github.com/NVIDIA/RULER && git -C RULER checkout c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
patch -p1 -d RULER < cases/ruler_generator.patch.txt      # the file starts with a prose header; patch skips it
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --include "tokenizer*" "vocab*" "merges*" "*.json" --local-dir qwen_tok
python cases/build_ruler_prompts.py --ruler RULER --tokenizer qwen_tok --work work --set C4      # also C3 and C1
```

The generator is deterministic for a fixed seed and tokenizer. Generating the 524K cells takes hours and many CPU cores; the
question-answering tasks need about 125 generator rows per cell. The build script has been written from the code that produced the locked
sets but has not been executed in a clean environment as part of this release (GAPS.md).

## Benchmarks used and where their licences are discussed

RULER (Apache-2.0 code; haystack essays without a stated licence; SQuAD v2 and HotpotQA under CC BY-SA 4.0), LongBench v2 (Apache-2.0 on the
dataset card), MRCR v2 8-needle (MIT), AA-LCR v1.1 (questions Apache-2.0, documents third-party). Details, required notices and what may be
redistributed: `docs/BENCHMARK_LICENCES.md`. The Inkling 30-case set is identified by the dataset item identifiers in
`data/inkling2mini_long_context_30cases.csv`; rebuild it from the official dataset pages listed in `data/README.md`.
