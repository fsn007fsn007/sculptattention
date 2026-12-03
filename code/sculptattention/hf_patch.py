"""Hugging Face transformers integration for Llama-style models (and other models whose full-attention layers call the
transformers attention interface, e.g. Qwen-style decoders).

Usage:
    from sculptattention.hf_patch import register, sculpt
    register()                                              # once
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sculptattention")
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    with sculpt(prompt_ids=ids):                            # SculptAttention prefill; decode stays dense
        out = model.generate(torch.tensor([ids]).cuda(), max_new_tokens=64, do_sample=False)
    with sculpt(None):                                      # dense (FlashAttention-3 if installed, else torch)
        out = model.generate(...)

Batch size 1. Prompts below MIN_ROWS rows, decode steps and any call whose key length differs from its query length run dense.
The prompt token ids are needed for structural linking; pass the same ids that the model receives.
Status: written for transformers >= 4.48; not exercised against a real checkpoint in this release (see README).
"""
from __future__ import annotations

import contextlib

from . import attention
from .config import MIN_ROWS, SCULPT

_STATE = {"cfg": None, "prompt_ids": None}
NAME = "sculptattention"


def attention_forward(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs):
    """Drop-in attention function. query (1, Hq, T, D); key/value (1, Hkv, S, D). Returns (out (1, T, Hq, Dv), None)."""
    assert query.shape[0] == 1, "batch size 1 only"
    sc = scaling if scaling is not None else module.scaling
    q, k, v = query[0], key[0], value[0]
    cfg = _STATE["cfg"]
    if cfg is not None and q.shape[1] >= MIN_ROWS and k.shape[1] == q.shape[1]:
        assert _STATE["prompt_ids"] is not None, "use `with sculpt(prompt_ids=...)`"
        out = attention.prefill(q, k, v, sc, module.layer_idx, cfg, _STATE["prompt_ids"], chunk=32768)
    else:
        out = attention.dense_attention(q, k, v, sc)
    return out.transpose(0, 1)[None].contiguous(), None


def register(name: str = NAME):
    """Register the attention function (and a no-op mask builder) under `name` with transformers."""
    from transformers import AttentionInterface
    AttentionInterface.register(name, attention_forward)
    try:
        from transformers.masking_utils import AttentionMaskInterface
        AttentionMaskInterface.register(name, lambda *args, **kwargs: None)
    except Exception:                                    # noqa: BLE001  (older transformers: no mask interface)
        pass


@contextlib.contextmanager
def sculpt(prompt_ids=None, cfg=SCULPT):
    """Run the enclosed forward passes with SculptAttention (prompt_ids given) or dense attention (prompt_ids None).
    Clears all per-prompt state on entry."""
    prev = dict(_STATE)
    attention.reset()
    _STATE["cfg"] = cfg if prompt_ids is not None else None
    _STATE["prompt_ids"] = None if prompt_ids is None else list(prompt_ids)
    try:
        yield
    finally:
        _STATE.update(prev)
