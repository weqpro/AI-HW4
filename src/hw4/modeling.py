"""Load Gemma-3 / MamayLM for training (text only) and pick LoRA target modules."""
from __future__ import annotations

import re

from .config import resolve

LORA_PROJ = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"


def load_model_and_tokenizer(model: str, dtype: str = "bfloat16", attn: str = "eager"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = resolve(model)
    cfg = AutoConfig.from_pretrained(path)
    archs = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in archs):
        from transformers import AutoModelForImageTextToText as Auto   # Gemma-3 4B is multimodal
    else:
        Auto = AutoModelForCausalLM
    model_obj = Auto.from_pretrained(path, dtype=getattr(torch, dtype), attn_implementation=attn)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    patch_token_type_ids(model_obj)
    return model_obj, tok


def patch_token_type_ids(model) -> None:
    """Gemma-3 multimodal models require token_type_ids while training; text-only means all zeros."""
    if "ConditionalGeneration" not in type(model).__name__:
        return
    import torch
    original = model.forward

    def forward(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if kwargs.get("token_type_ids") is None and ids is not None:
            kwargs["token_type_ids"] = torch.zeros_like(ids)
        return original(*args, **kwargs)

    model.forward = forward


def lora_target_regex(model) -> str:
    """Adapt only the language model (never the vision tower)."""
    names = [n for n, _ in model.named_modules()]
    if any("language_model" in n for n in names):
        return rf".*language_model.*\.({LORA_PROJ})"
    return rf".*\.({LORA_PROJ})"


def count_lora_targets(model, regex: str) -> int:
    pat = re.compile(regex)
    return sum(1 for n, _ in model.named_modules() if pat.fullmatch(n))
