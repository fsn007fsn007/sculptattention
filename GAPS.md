# Gaps and unverified points of this release

Stated so that nobody has to discover them. None of them changes a number in the paper; each limits what can be re-checked.

1. **Llama-3.1-8B-Instruct weights revision not recorded.** The weights were downloaded without a pinned revision and the run
   records do not hold one. Fix: record the revision of the copy used for the next run, or pin the current one and re-run one row.
2. **Inkling weights revision of the serving-engine pilot (appendix B) not recorded.** The 30-case set used revision
   `fcd43a42...`; the appendix B pilot downloaded the weights without a revision.
3. **Ablation: per-case rows of 4 of the 20 cases are lost** (`multikey_3 d15`, `multivalue d11`, `multivalue d7`, `qa_hotpot d8`). The
   per-arm score sums over those four cases are kept (derived as the published 20-case total minus the 16 recovered cases) in
   `data/llama_ablation_4cases_aggregate_only.csv`. Per-case timings and densities of those four are not available. The paper's 20-case
   ablation table can be rebuilt from the 16 per-case rows plus these sums, but the bootstrap intervals of that table cannot be
   recomputed on 20 cases (`stats/paired_ci_fresh.py` runs on the 16 cases and says so).
4. **Appendix B (Inkling serving-engine pilot) is released as the reported table** (`data/spec_pilot_inkling.csv`), not as raw
   engine logs.
5. **Earlier sets use 16-character prompt hashes only** (64-case suite, 312 prompts, the 16 cases at 524K, the Llama 20 cases, the
   Inkling 30 cases); full SHA-256 values exist for the fresh sets only. The generator, seed and tokenizer for the earlier RULER sets
   are pinned (`cases/README.md`), and the recipe was validated on seed-42 32K prompts, but the 128K and 524K seed-42 prompts have
   not been re-hashed against a fresh build in this release.
6. **`cases/build_ruler_prompts.py` has not been run in a clean environment** for this release. It follows the code that built the
   locked sets; the first run will either print OK for every case or show which hashes differ.
7. **The 312-prompt speedups in the paper drop the first prompt of each machine** (warm-up). The CSV keeps all prompts in file order and
   does not record the machine, so `reproduce/tables.py bfla_ruler` prints the all-prompt speedups and an approximation of the rule.
8. **Development overlap gates cannot be re-run** (they compare against earlier development prompts that are not published).
   The selected rows are verifiable by hash.
9. **Reference code vs research harness.** The paper's timings and scores come from the research harness (one paged FlashAttention-3
   call per chunk, model-specific adapters). `code/` is the clean reference; the Hugging Face integration has not been re-run on a real
   checkpoint, and the hybrid-model and serving-engine adapters are not included.
10. **Licence and archive.** Code is released under Apache-2.0 and the paper under CC BY 4.0. No archive DOI has been created yet.
11. **No fresh-machine dry run.** The install steps were assembled from the recorded environments; they have not been executed on a new
    machine for this release.
12. **NumPy reference.** The equivalence test of `code/reference/ref_numpy.py` against the research harness ran inside the harness and is not
    included.
13. **Component tables.** The 14 Qwen and 7 Llama ablation cases are a selected sample (cases on which the method or its variants had shown
    sensitivity); some are development cases. Only scores, mean read density and prompt hashes are released for them, not timings or answers.
    The 20 new multi-value cases have full SHA-256 hashes; the prompts themselves are not redistributed.
