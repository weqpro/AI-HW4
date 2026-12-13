"""BONUS: GRPO reinforcement learning with a verifiable reward (the program's executed
answer must equal the gold answer). Start from the merged SFT model. Time-boxed by --steps.

    python -m src.hw4.grpo --init outputs/models/mamay-sft-merged --name mamay-grpo --steps 150
    python -m src.hw4.grpo --init outputs/models/mamay-sft-merged --name mamay-grpo --use-vllm   # faster, riskier
    then: python -m src.hw4.merge --name mamay-grpo

Training prompts: dev split (+ synthetic problems with agreed answers if present).
Reward: 1.0 correct, 0.1 runs and prints a number, 0.0 otherwise.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time

from src.hw4eval.data import load
from src.hw4eval.normalize import canonical
from src.hw4eval.splits import ids

from .config import METRICS_DIR, MODELS_DIR, SFT_DIR, ensure_dirs
from .modeling import load_model_and_tokenizer, lora_target_regex
from .parse import extract_code
from .prompts import build_messages
from .sandbox import run_many


def _text(completion) -> str:
    if isinstance(completion, list):
        return "".join(m.get("content", "") for m in completion if isinstance(m, dict))
    return str(completion)


def correctness_reward(completions, answer, **_) -> list[float]:
    results = run_many([extract_code(_text(c)) for c in completions])
    return [1.0 if a == gold else (0.1 if a is not None else 0.0) for (a, _s), gold in zip(results, answer)]


def build_dataset(limit: int, with_synth: bool):
    from datasets import Dataset
    train = load("train").set_index("id")
    dev = train.loc[ids("dev")].reset_index()
    rows = [{"prompt": build_messages(r.problem, "pot"), "answer": canonical(r.answer)} for r in dev.itertuples()]
    synth = SFT_DIR / "synth_pot.jsonl"
    if with_synth and synth.exists():
        for line in synth.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            rows.append({"prompt": build_messages(rec["problem"], "pot"), "answer": rec["answer"]})
    rows = [r for r in rows if r["answer"]]
    return Dataset.from_list(rows[:limit] if limit else rows).shuffle(seed=42)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="merged SFT model dir (or mamay/gemma)")
    ap.add_argument("--name", default="mamay-grpo")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max-completion", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--use-vllm", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    import torch
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    model, tok = load_model_and_tokenizer(args.init)
    dataset = build_dataset(args.limit, not args.no_synth)
    wanted = dict(output_dir=str(MODELS_DIR / args.name / "trainer"), max_steps=args.steps,
                  learning_rate=args.lr, per_device_train_batch_size=args.batch,
                  num_generations=args.num_generations, max_completion_length=args.max_completion,
                  max_prompt_length=1024, temperature=0.8, beta=0.0, logging_steps=5, save_strategy="no",
                  report_to="none", bf16=torch.cuda.is_available(), gradient_checkpointing=torch.cuda.is_available(),
                  use_vllm=args.use_vllm, log_completions=False, seed=42)
    if args.use_vllm:
        wanted.update(vllm_mode="colocate", vllm_gpu_memory_utilization=0.35)
    accepted = inspect.signature(GRPOConfig.__init__).parameters
    config = GRPOConfig(**{k: v for k, v in wanted.items() if k in accepted})

    lora = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.0,
                      target_modules=lora_target_regex(model), task_type="CAUSAL_LM")
    t0 = time.time()
    trainer = GRPOTrainer(model=model, reward_funcs=correctness_reward, args=config, train_dataset=dataset,
                          processing_class=tok, peft_config=lora)
    trainer.train()
    out = MODELS_DIR / args.name / "adapter"
    trainer.model.save_pretrained(out)
    tok.save_pretrained(out)
    history = [h for h in trainer.state.log_history if "reward" in h]
    info = {"name": args.name, "init": args.init, "steps": args.steps, "num_generations": args.num_generations,
            "lr": args.lr, "lora_r": args.r, "prompts": len(dataset), "minutes": round((time.time() - t0) / 60, 1),
            "reward_curve": [round(h["reward"], 4) for h in history]}
    (METRICS_DIR / f"{args.name}.train.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved GRPO adapter to {out}; reward {info['reward_curve'][:1]} -> {info['reward_curve'][-1:]}")


if __name__ == "__main__":
    main()
