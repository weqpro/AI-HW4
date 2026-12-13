"""Merge a LoRA adapter into its base model so vLLM can serve it.

    python -m src.hw4.merge --name mamay-sft
    -> outputs/models/mamay-sft-merged/   (then: run_prompting --model outputs/models/mamay-sft-merged)
"""
from __future__ import annotations

import argparse
import json

from .config import MODELS_DIR
from .modeling import load_model_and_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="adapter run name under outputs/models/")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    from peft import PeftModel

    adapter_dir = MODELS_DIR / args.name / "adapter"
    base = json.loads((adapter_dir / "adapter_config.json").read_text())["base_model_name_or_path"]
    model, tok = load_model_and_tokenizer(base, dtype=args.dtype)
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    if hasattr(merged, "forward") and "forward" in merged.__dict__:
        del merged.__dict__["forward"]          # drop the training-time token_type_ids patch
    out = MODELS_DIR / f"{args.name}-merged"
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    try:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(base).save_pretrained(out)   # vLLM wants it for Gemma-3
    except Exception as exc:  # text-only bases have no processor
        print(f"no processor saved ({type(exc).__name__})")
    from pathlib import Path
    marker = Path(base) / "hw4_base_model.txt"           # keep the original base through SFT -> GRPO
    (out / "hw4_base_model.txt").write_text(marker.read_text().strip() if marker.exists() else base)
    print(f"merged model saved to {out}")


if __name__ == "__main__":
    main()
