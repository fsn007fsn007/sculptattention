# Setup: pinned versions, model revisions, decoding settings

Three software stacks produced the numbers in the paper. They are kept apart because they need different torch / triton /
transformers combinations. Every number below was read from the environment records of the runs (`env/`), not typed from memory.
A "not recorded" entry is a gap, not an omission of a pinned value.

Hardware for every timed run: one NVIDIA H200 (143,771 MiB), driver 595.112.07, CUDA 12.8 toolkit, Python 3.11.11. The dense arm
and the sparse arm of a case always ran on the same machine, back to back, with the same prompt and settings.

## 0. CPU only (tests and all tables)

```bash
python -m venv .venv && . .venv/bin/activate        # Python >= 3.9
pip install numpy torch pytest                       # any recent CPU build is enough
pip install -e code/
pytest code/tests                                    # CPU tests, under a minute
python reproduce/tables.py --list                    # every table is recomputed from data/*.csv
```

## 1. Stack A: Llama-3.1-8B-Instruct runs (20-case set, 100-case set, ablation)

Exact package list: `env/requirements_llama_ruler.txt`.

| Item | Pinned value |
|---|---|
| torch | 2.8.0+cu128 |
| transformers | 5.25.1 |
| triton | 3.4.0 |
| FlashAttention-3 | `flash-attn-3` 3.0.1, wheel `3.0.1+20261123.cu128torch280cxx11abitrue.cc7b69` (module `flash_attn_interface`) |
| numpy / tokenizers / accelerate / huggingface_hub / jinja2 | 2.4.6 / 0.23.3 / 1.16.0 / 2.5.0 / 3.1.6 |
| Model | `meta-llama/Llama-3.1-8B-Instruct`, bf16, `attn_implementation="sculptattention"` (code/sculptattention/hf_patch.py) |
| Model revision | **not recorded** (the weights were fetched without `--revision`). Gap: see GAPS.md |

## 2. Stack B: Qwen3.8-27B runs (64-case suite, 312-prompt RULER set, 524K sets, BFLA comparison)

Exact package list: `env/requirements_qwen_ruler.txt`.

| Item | Pinned value |
|---|---|
| torch | 2.8.0+cu128 |
| triton | 3.6.0 (forced; the torch 2.8.0 wheel pins 3.4.0, see "Known install problems") |
| transformers | development build 5.23.0.dev0, git commit `5f6629d89508568afaadf5d60cace11ec0edebbc` |
| flash-linear-attention (`fla`) | 0.4.1 (`fla-core` 0.4.1) |
| FlashAttention-3 | `flash-attn-3` 3.0.1, same wheel as stack A |
| flashinfer-python | 0.7.3 |
| BFLA operator (baseline arm only) | package `bfla` 0.1.1, repository `Alicewithrabbit/BFLA` (Apache-2.0), commit `73f5ca8e938989b2241c45b59044777dc7308756`; default `BFLAConfig` |
| Model | `Qwen/Qwen3.8-27B`, revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, bf16; YaRN context 524,288 for the 524K sets |
| Sparse layers | the 16 full-attention layers (every fourth layer: 3, 7, ..., 63); the linear-attention layers are untouched |

## 3. Stack C: speculative-decoding pilot (appendix A, Qwen3.8-27B)

| Item | Pinned value |
|---|---|
| torch / triton | 2.8.0+cu128 / 3.6.0 (forced) |
| transformers | 5.25.0 (needed for the linear-attention rollback API `DynamicCache.activate_past_recording` + `crop`) |
| fla / flash-qla / tilelang / causal-conv1d | 0.6.0 / 0.1.4 / 0.1.16 / 1.7.0 (flash-qla and causal-conv1d are optional; every reported row ran with the FlashQLA backend off) |
| FlashAttention-3 | prebuilt `flash_attn_3` wheel for cu128 / torch 2.8 |
| Target model | `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Drafter | `z-lab/Qwen3.8-27B-DFlash2` revision `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`, used unmodified |
| Drafting code | `github.com/z-lab/dflash` commit `1a3834c3` (greedy `dflash_generate` loop), loaded by file path |
| Cache | preallocated key/value cache (capacity = prompt + new tokens + 16, in-place writes, `crop` moves a length pointer) |
| Decode attention | `num_splits=0` (automatic split-KV) for q_len <= 16 and key length >= 4096; prefill unchanged |

## 4. Stack D: Inkling-2-Mini runs (30-case set; serving-engine pilot, appendix B)

| Item | Value |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini`; 30-case set: revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`; appendix B pilot: weights fetched without a revision (**not recorded**) |
| Engine | vLLM nightly build `94e09ea` (0.34.1rc1.dev353, torch 2.14 + CUDA 13.2); the method runs as a hook inside the engine's relative-attention kernel; sink and gate terms merged through the log-sum-exp |
| Drafter (appendix B only) | `incoai/Inkling-2-Mini-DFlash2`, DFlash speculative decoding, 7 draft tokens, probabilistic acceptance, layers [5, 23, 41, 48] |
| Note | the engine hook is not part of this release (see README, "What is and is not included") |

## 5. Decoding settings

| Run | Decoding |
|---|---|
| Qwen RULER sets (64, 312, 16, 80) | greedy, answer cap 128 tokens, batch size 1, prefill chunk 32,768 rows, no prefix cache |
| Llama RULER sets (20, 100, ablation) | greedy (`do_sample=False`), batch size 1, prefill chunk 32,768, no prefix cache; per-task answer budget: needle tasks 128, variable tracking 30, question answering 32, common words 120, frequent words 50 tokens |
| Appendix A (Qwen speculative pilot) | greedy, 128 new tokens, batch 1, bf16, chunk 32,768, one run per arm |
| Inkling 30-case set | temperature 1.0, reasoning effort 0.9, output budget 32,768 tokens, one sample per case |
| Appendix B (Inkling pilot) | greedy, effort 0.9, output budget 32,768, chunk 32,768, CUDA graphs on, one run per arm; TTFT from a repeat run on a warm model |
| Scores | RULER: string match of the reference strings, fraction found, case-insensitive; MRCR: sequence-similarity ratio; LongBench v2: letter match; AA-LCR: judged by an open model |
| Timing | prefill seconds = wall-clock of the prefill pass (GPU synchronised); speedup = dense / sparse on the same prompt |
| Statistics | paired bootstrap, 10,000 resamples, seed 20261203, 95 % percentile interval, MDE = 2.8 x bootstrap SD |

## 6. Known install problems and their fixes (stack C; the same cause applies to stack B)

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` of `flash-qla` / `tilelang` ends in `ResolutionImpossible` | torch 2.8.0 metadata pins `triton==3.4.0` while the stack forces 3.6.0 | install `flash-qla==0.1.4`, `tilelang==0.1.16`, `causal-conv1d==1.7.0` with `--no-deps` and their non-torch dependencies by hand; build `causal-conv1d` with `--no-build-isolation --no-cache-dir` inside the venv |
| `accelerate` "installed" but `from_pretrained(device_map=...)` says it is missing | the resolver picked a placeholder `accelerate 0.0.1` under the triton conflict | `pip install --no-deps accelerate==1.10.1` (stack C) and check `pip list` for absurd versions |
| model load fails with "Version 1 of kernels-community/activation is not available ... offline mode" | transformers 5.2x loads Hub kernels by default; the machine was offline | pass `use_kernels=False` to every `from_pretrained` call (target and drafter); this keeps native ops and is identical for every arm |
| FlashQLA path fails with `cannot import name 'triton_key'` | torch 2.8 inductor expects the triton 3.4 API | not needed for the reported rows (FlashQLA off). A second venv with torch 2.10.0 (its own pin is triton 3.6.0) removes the conflict without shims |
| decode at 500K tokens runs at 4 tokens/s | the stock dynamic cache re-copies all keys/values every step; FA3 defaults to `num_splits=1` for short queries | preallocated cache plus `num_splits=0` (19.5 tokens/s dense at 500K); the pilot table uses this |

General rules that held: pin the tested trio (torch, triton, transformers); install everything else with `--no-deps` plus explicit
dependencies rather than a constraints file that touches torch; print an import table (OK / MISSING per module) after setup; keep
one venv per stack.
