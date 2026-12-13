"""Publish a LoRA adapter (and optionally the merged weights) to Hugging Face with a model card.

    export HF_TOKEN=...            # write token
    python -m src.hw4.publish_hf --name mamay-sft --repo YOUR_USER/mamay-gemma3-4b-uk-math-lora
    python -m src.hw4.publish_hf --name mamay-sft --repo YOUR_USER/... --dry-run   # only writes the card

The card is filled from the metrics files: base model, training data (and how the
synthetic data was made), training setup, validation accuracy. Read it before pushing.
"""
from __future__ import annotations

import argparse
import json
import os

from .config import METRICS_DIR, MODELS_DIR


def _load(name: str) -> dict:
    f = METRICS_DIR / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def best_val(prefix: str) -> dict:
    best = {}
    for f in METRICS_DIR.glob(f"{prefix}__*.json"):
        if f.name.endswith((".gen.json", ".train.json")):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("split") == "val" and m.get("accuracy", -1) > best.get("accuracy", -1):
            best = m
    return best


def model_card(name: str, repo: str) -> str:
    train = _load(f"{name}.train.json")
    teacher, synth = _load("teacher_stats.json"), _load("synth_stats.json")
    ft = best_val(f"{name}-merged")
    base_tag = "mamay" if "MamayLM" in train.get("base_model", "") else "gemma"
    base = best_val(base_tag)
    synth_used = train.get("sources", {}).get("synthetic", 0) > 0
    synth_text = (
        f"- **Synthetic problems** ({train['sources']['synthetic']} examples): {synth.get('teacher')} wrote new grade-5 "
        f"problems in the style of dev-split problems of each skill; each was solved {synth.get('agreement_rule', '')} "
        f"times with Python and kept only when the executed answers agreed. Near-duplicates of validation, lockbox "
        f"and test problems were removed (character 5-gram Jaccard).\n" if synth_used else "")
    acc = lambda m: f"{100 * m['accuracy']:.1f}% (95% CI {100 * m['ci95'][0]:.1f}–{100 * m['ci95'][1]:.1f})" if m else "n/a"
    return f"""---
base_model: {train.get('base_model', '')}
library_name: peft
language: [uk]
license: gemma
tags: [math, ukrainian, lora, program-of-thought, distillation]
---

# {repo.split('/')[-1]}

LoRA adapter for **{train.get('base_model', '')}** that solves grade-5 Ukrainian math word problems by
writing a short Python program (program-of-thought); the program is executed and its printed value is the
answer. Made for UCU AI 2026, HW4.

## Training data
- **Teacher distillation** ({train.get('sources', {}).get('teacher', 0)} examples): {teacher.get('teacher', '')}
  (open model, thinking off) wrote Python solutions for the competition's training problems (dev split only,
  never the validation or test problems), {teacher.get('samples_per_problem', '')} samples per problem with the
  problem's hint. A program was kept only if its executed answer equalled the gold answer; at most 2 distinct
  programs per problem. Yield: {teacher.get('solved', '')}/{teacher.get('problems', '')} problems.
{synth_text}- No closed / proprietary model produced, labeled or solved any data.

## Training setup
- LoRA r={train.get('lora', {}).get('r')}, alpha={train.get('lora', {}).get('alpha')}, dropout={train.get('lora', {}).get('dropout')}, on the language model's attention and MLP projections only
- {train.get('epochs')} epochs, lr {train.get('lr')}, cosine schedule, batch {train.get('batch')} x grad-accum {train.get('grad_accum')}, max length {train.get('max_len')}, {train.get('precision')}, seed {train.get('seed')}
- Loss on the assistant turn only; {train.get('examples')} examples; {train.get('minutes')} minutes

## Validation accuracy
Fixed 300-problem validation split from train.csv (never trained on), strict canonical-format match:
- Base model, best prompting strategy ({base.get('run', 'n/a')}): {acc(base)}
- This adapter, merged ({ft.get('run', 'n/a')}): {acc(ft)}

## Use
Prompt with the program-of-thought instruction from `src/hw4/prompts.py`, run the returned code with the
prelude in `src/hw4/sandbox.py` (Fraction, Decimal, school rounding), and take the last printed line.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", required=True, help="user/model-name on Hugging Face")
    ap.add_argument("--merged", action="store_true", help="also push the merged weights to <repo>-merged")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    adapter = MODELS_DIR / args.name / "adapter"
    card = model_card(args.name, args.repo)
    (adapter / "README.md").write_text(card, encoding="utf-8")
    print(f"model card written to {adapter / 'README.md'}")
    if args.dry_run:
        return
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(folder_path=str(adapter), repo_id=args.repo, commit_message="LoRA adapter + model card")
    print(f"pushed https://huggingface.co/{args.repo}")
    if args.merged:
        merged = MODELS_DIR / f"{args.name}-merged"
        (merged / "README.md").write_text(card, encoding="utf-8")
        api.create_repo(f"{args.repo}-merged", exist_ok=True)
        api.upload_folder(folder_path=str(merged), repo_id=f"{args.repo}-merged", commit_message="merged weights")
        print(f"pushed https://huggingface.co/{args.repo}-merged")


if __name__ == "__main__":
    main()
