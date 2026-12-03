"""Dense vs SculptAttention on one prompt file with a Hugging Face model: prints score and prefill time.

    python scripts/run_ruler_case.py --model PATH_OR_HUB_ID --prompt prompt.txt --refs "answer one,answer two" [--max-new 128]

--prompt   plain-text file holding the full user prompt (it is wrapped in the model's chat template)
--refs     comma-separated reference strings; score = fraction of them found in the output (RULER string-match-all style,
           case-insensitive). Without --refs only the answers and times are printed.
Prefill time is the time of a 1-token generation (warm model: one untimed dense run comes first). Requires a CUDA GPU for long
prompts; flash-attn (FlashAttention-3, module flash_attn_interface) is used when installed.
Prompts are not distributed with this repository; see data/README.md for how to rebuild them from the official generators.
"""
import argparse
import time

import torch

from sculptattention.hf_patch import register, sculpt


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def generate(model, ids, n_new, pad_id):
    x = torch.tensor([ids], device=model.device)
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n_new, do_sample=False, pad_token_id=pad_id)
    sync()
    return out[0, len(ids):].tolist(), time.perf_counter() - t0


def score(text, refs):
    if not refs:
        return None
    t = text.lower()
    return sum(r.lower() in t for r in refs) / len(refs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--refs", default="")
    ap.add_argument("--max-new", type=int, default=128)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sculptattention").eval()
    prompt = open(a.prompt, encoding="utf-8").read()
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
    refs = [r for r in a.refs.split(",") if r]
    pad = tok.eos_token_id
    print(f"prompt tokens: {len(ids)}")
    with sculpt(None):
        generate(model, ids, 1, pad)                                  # warm-up
    for name, pids in (("dense", None), ("sculptattention_v0.1", ids)):
        with sculpt(pids):
            _, t_prefill = generate(model, ids, 1, pad)
        with sculpt(pids):
            toks, t_all = generate(model, ids, a.max_new, pad)
        text = tok.decode(toks, skip_special_tokens=True)
        print(f"{name}: prefill {t_prefill:.2f} s, total {t_all:.2f} s, score {score(text, refs)}")
        print(f"  answer: {text.strip()[:200]!r}")


if __name__ == "__main__":
    main()
