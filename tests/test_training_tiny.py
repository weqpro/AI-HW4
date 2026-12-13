"""CPU check of LoRA training, merging and GRPO on a TINY random Gemma-3 model.

Builds a 2-layer Gemma-3 (with a vision tower, like the real 4B model) and a small
word-level tokenizer with a Gemma-style chat template, then runs the real scripts.
Skipped when torch / transformers / peft / trl are missing.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_pipeline_e2e import make_fixture, run  # noqa: E402

CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'system' %}{% set role = 'user' %}"
    "{% elif m['role'] == 'assistant' %}{% set role = 'model' %}{% else %}{% set role = m['role'] %}{% endif %}"
    "<start_of_turn>{{ role }}\n{{ m['content'] | trim }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)


def build_tiny_gemma(path: Path) -> None:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig,
                              PreTrainedTokenizerFast, SiglipVisionConfig)

    specials = ["<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<img>", "<boi>", "<eoi>"]
    words = sorted(set("user model system ``` python print Fraction Decimal ( ) , 1 2 3 4 5 a b = + - * / \n".split(" ")))
    vocab = {t: i for i, t in enumerate(specials + [w for w in words if w])}
    for ch in "абвгґдеєжзиіїйклмнопрстуфхцчшщьюяАБВГДЕЖЗИІЇКЛМНОПРСТУФХЦЧШЩЮЯ0123456789.,:;!?«»—–'\"()[]{}<>_#%":
        vocab.setdefault(ch, len(vocab))
    tok_model = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_model.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(),
                                                       pre_tokenizers.Split("", "isolated")])
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_model, bos_token="<bos>", eos_token="<end_of_turn>",
                                  pad_token="<pad>", unk_token="<unk>",
                                  additional_special_tokens=["<start_of_turn>", "<end_of_turn>"])
    tok.chat_template = CHAT_TEMPLATE
    text = Gemma3TextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=16,
                            max_position_embeddings=2048, pad_token_id=0, bos_token_id=1, eos_token_id=5)
    vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                image_size=28, patch_size=14)
    cfg = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4,
                       image_token_index=vocab["<img>"], boi_token_index=vocab["<boi>"], eoi_token_index=vocab["<eoi>"])
    torch.manual_seed(0)
    model = Gemma3ForConditionalGeneration(cfg)
    model.save_pretrained(path)
    tok.save_pretrained(path)


def test_lora_merge_grpo(tmp_path):
    env = make_fixture(tmp_path)
    run(env, "-m", "src.hw4eval.splits")
    run(env, "-m", "src.hw4.teacher", "--teacher", "stub", "--n", "3")
    tiny = tmp_path / "tiny-gemma3"
    build_tiny_gemma(tiny)
    (tiny / "hw4_base_model.txt").write_text("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0")

    out = run(env, "-m", "src.hw4.train_lora", "--base", str(tiny), "--name", "tiny-sft", "--epochs", "1",
              "--batch", "2", "--grad-accum", "1", "--dtype", "float32", "--limit", "6").stdout
    assert "saved adapter" in out
    info = json.loads((tmp_path / "outputs" / "metrics" / "tiny-sft.train.json").read_text())
    assert info["lora"]["target_modules"] > 0 and "language_model" in info["lora"]["target_regex"]

    run(env, "-m", "src.hw4.merge", "--name", "tiny-sft", "--dtype", "float32")
    merged = tmp_path / "outputs" / "models" / "tiny-sft-merged"
    assert (merged / "config.json").exists() and (merged / "hw4_base_model.txt").exists()
    from transformers import AutoModelForImageTextToText
    AutoModelForImageTextToText.from_pretrained(merged)

    card = run(env, "-m", "src.hw4.publish_hf", "--name", "tiny-sft", "--repo", "me/tiny", "--dry-run").stdout
    assert "model card written" in card

    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    g = run(env, "-m", "src.hw4.grpo", "--init", str(merged), "--name", "tiny-grpo", "--steps", "1",
            "--batch", "4", "--num-generations", "2", "--max-completion", "8", "--limit", "4", "--no-synth")
    assert "saved GRPO adapter" in g.stdout
