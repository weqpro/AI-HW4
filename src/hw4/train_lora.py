"""LoRA supervised fine-tuning on verified teacher programs (distillation from Qwen3).

    python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl --name mamay-sft
    python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl synth_pot.jsonl --name mamay-sft-synth
    python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl --name smoke --limit 16 --epochs 1

Loss is computed on the assistant turn only. Training rows must come from the dev split
or synthetic data; the script refuses any val/lockbox id.

Writes outputs/models/<name>/adapter/ and outputs/metrics/<name>.train.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import time

from src.hw4eval.splits import ids

from .config import METRICS_DIR, MODELS_DIR, SFT_DIR, ensure_dirs, resolve
from .modeling import count_lora_targets, load_model_and_tokenizer, lora_target_regex


def load_records(files: list[str], limit: int = 0) -> list[dict]:
    forbidden = set(ids("val")) | set(ids("lockbox"))
    records = []
    for f in files:
        path = SFT_DIR / f if not f.startswith("/") and "/" not in f else f
        with open(path, encoding="utf-8") as fh:
            records += [json.loads(line) for line in fh if line.strip()]
    leaked = [r["id"] for r in records if r["id"] in forbidden]
    if leaked:
        raise SystemExit(f"refusing to train: {len(leaked)} rows from val/lockbox, e.g. {leaked[:3]}")
    return records[:limit] if limit else records


def encode(record: dict, tok, max_len: int) -> dict | None:
    """Token ids with labels masked (-100) everywhere except the assistant answer."""
    messages = record["messages"]
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: full conversation does not start with the prompt")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids or len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids_, labels, mask = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids_.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        t = lambda x: torch.tensor(x, dtype=torch.long)
        return {"input_ids": t(ids_), "labels": t(labels), "attention_mask": t(mask)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mamay")
    ap.add_argument("--data", nargs="+", default=["teacher_pot.jsonl"])
    ap.add_argument("--name", default="mamay-sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    ensure_dirs()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    records = load_records(args.data, args.limit)
    model, tok = load_model_and_tokenizer(args.base, dtype=args.dtype)
    encoded = [e for e in (encode(r, tok, args.max_len) for r in records) if e]
    print(f"train examples: {len(encoded)} (skipped {len(records) - len(encoded)} too long)")

    regex = lora_target_regex(model)
    lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=regex,
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    out = MODELS_DIR / args.name
    use_bf16 = args.dtype == "bfloat16" and torch.cuda.is_available()
    steps = math.ceil(len(encoded) / (args.batch * args.grad_accum)) * args.epochs
    wanted = dict(
        output_dir=str(out / "trainer"), per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * steps)), logging_steps=10, save_strategy="no",
        report_to="none", bf16=use_bf16, gradient_checkpointing=torch.cuda.is_available(),
        gradient_checkpointing_kwargs={"use_reentrant": False}, remove_unused_columns=False,
        seed=args.seed, dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )
    accepted = inspect.signature(TrainingArguments.__init__).parameters   # works across transformers versions
    targs = TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})
    t0 = time.time()
    trainer = Trainer(model=model, args=targs, train_dataset=encoded, data_collator=Collator(tok.pad_token_id))
    trainer.train()
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    info = {"name": args.name, "base_model": resolve(args.base), "data": args.data,
            "examples": len(encoded), "sources": {s: sum(r.get("source") == s for r in records)
                                                  for s in ("teacher", "synthetic")},
            "lora": {"r": args.r, "alpha": args.alpha, "dropout": args.dropout, "target_regex": regex,
                     "target_modules": count_lora_targets(model.base_model.model, regex)},
            "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "grad_accum": args.grad_accum,
            "max_len": args.max_len, "seed": args.seed, "precision": "bf16" if use_bf16 else "fp32",
            "minutes": round((time.time() - t0) / 60, 1), "loss_first": losses[:1], "loss_last": losses[-1:],
            "loss_curve": losses}
    (METRICS_DIR / f"{args.name}.train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved adapter to {out / 'adapter'}; loss {losses[:1]} -> {losses[-1:]}")


if __name__ == "__main__":
    main()
