# Contributing

SculptAttention v0.1.0 is a preprint and has not been peer reviewed. The author is an independent researcher with limited compute and
cannot run the larger experiments. Reproductions, challenges and extensions are welcome, including null and negative results.

## Reporting a reproduction or a new experiment

Open an issue titled **"Result: <experiment name>"** (use the numbering of `OPEN_EXPERIMENTS.md` where it applies). Include:

1. the case list (identifiers, and prompt hashes where the benchmark allows), fixed **before** the run;
2. model name and weights revision, decoding settings, answer budget;
3. per-case scores for **every** arm, with prefill times if you measured them; do not drop cases and list every loss;
4. the code revision (commit of this repository) and the analysis script you used;
5. GPU type, driver, library versions (`pip freeze`);
6. the paired difference with a 95 % paired bootstrap interval (resample cases; resample documents or task types where cases share a
   generator) and the exact two-sided sign test on the cases that differ; for non-inferiority, the margin stated before the run
   (5 % of the dense total by default) and which claim is the primary one;
7. a short summary of what you conclude and what you do not.

Please run a pilot (1-2 GPU-hours) before a full run. Run all arms of a case on the same machine, with greedy decoding unless the
experiment says otherwise.

Pull requests are welcome for scripts, bug fixes in `code/`, additional tests, and per-case result files in the format of `data/`.
Please keep numbers reproducible: a PR that adds a table should add the command to `reproduce/tables.py`.

## Reporting a problem in the paper or the code

Open an issue with the section, table or file, what you expected and what you found. A mismatch between the paper and this repository is
a bug in one of them and will be fixed in a later version with credit to the reporter.

## Acknowledgement and co-authorship policy

All contributions will be appropriately acknowledged. Substantial scientific contributions (for example a powered experiment, an
independent reproduction, a counter-example, or a significant code or analysis contribution used in the paper) will be considered for
co-authorship in future versions of the paper, where appropriate. Decisions are made by the author and communicated in the issue
before a new version is released. Negative and null results are treated the same as confirmations.

## Licence of contributions

By contributing code you agree that it is released under Apache-2.0, as the rest of the code. Data you contribute must not contain benchmark
source text beyond short answers (see `docs/BENCHMARK_LICENCES.md`).
