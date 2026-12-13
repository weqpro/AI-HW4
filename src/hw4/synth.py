"""BONUS: synthetic problems made by an OPEN model (Qwen3), answers verified by agreement.

    python -m src.hw4.synth --teacher qwen8 --per-skill 40
    python -m src.hw4.synth --teacher stub --per-skill 3          # CPU smoke test

1. For each skill, Qwen3 sees a few dev problems of that skill and writes new ones
   (new numbers and stories).
2. Qwen3 solves each new problem n times with Python; we keep a problem only when at
   least --agree of the n executed answers are identical. That answer becomes the label.
3. Near-duplicates of any val / lockbox / test problem are removed (character 5-gram
   Jaccard), so nothing close to an evaluation item is trained on.

The rules allow synthetic data generated with your own code or open models. No closed
model writes, labels or solves anything here.

Writes outputs/raw/sft/synth_pot.jsonl and outputs/metrics/synth_stats.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict

from src.hw4eval.data import load
from src.hw4eval.splits import ids

from .backends import make_backend
from .config import METRICS_DIR, SFT_DIR, ensure_dirs
from .prompts import SYSTEM, pick_examples
from .teacher import sft_record, solve_and_verify

GEN_PROMPT = (
    "Ось приклади задач з математики для 5 класу на одну тему:\n\n{examples}\n\n"
    "Склади {m} НОВИХ задач на цю саму тему і такого самого рівня складності, з іншими числами "
    "та іншими сюжетами. Кожна задача повинна мати одну числову відповідь. "
    "Не пиши розв'язків і відповідей. Кожну задачу почни з нового рядка словом «Задача:»."
)


def shingles(text: str, k: int = 5) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def too_close(candidate: set[str], index: dict[str, set[int]], pool: list[set[str]], threshold: float) -> bool:
    hits = Counter(j for s in list(candidate)[:60] for j in index.get(s, ()))
    for j, _ in hits.most_common(20):
        other = pool[j]
        if len(candidate & other) / max(1, len(candidate | other)) >= threshold:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="qwen8")
    ap.add_argument("--per-skill", type=int, default=40, help="target new problems per skill")
    ap.add_argument("--batch", type=int, default=5, help="problems requested per generation call")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--agree", type=int, default=3)
    ap.add_argument("--jaccard", type=float, default=0.5)
    args = ap.parse_args()
    ensure_dirs()
    t0 = time.time()

    train = load("train").set_index("id")
    dev = train.loc[ids("dev")].reset_index()
    protected = [train.loc[ids("val"), "problem"].tolist(), train.loc[ids("lockbox"), "problem"].tolist(),
                 load("test")["problem"].tolist()]
    pool = [shingles(p) for group in protected for p in group]
    index: dict[str, set[int]] = defaultdict(set)
    for j, sh in enumerate(pool):
        for s in sh:
            index[s].add(j)

    backend = make_backend(args.teacher)
    calls = max(1, args.per_skill // args.batch)
    convs, call_skill = [], []
    for skill, group in dev.groupby("skill"):
        for c in range(calls):
            ex = pick_examples(group, f"synth-{skill}-{c}", skill, k=min(4, len(group)))
            examples = "\n\n".join(f"Задача: {p}" for p in ex["problem"])
            convs.append([{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": GEN_PROMPT.format(examples=examples, m=args.batch)}])
            call_skill.append(skill)
    texts = backend.chat(convs, n=1, temperature=0.9, max_tokens=1500)

    candidates, seen = [], []
    seen_index: dict[str, set[int]] = defaultdict(set)
    dropped_dup = 0
    for skill, (text,) in zip(call_skill, texts):
        for part in re.split(r"(?:^|\n)\s*(?:\d+[.)]\s*)?Задача\s*\d*\s*[:.]", text)[1:]:
            problem = part.strip().split("\n\n")[0].strip()
            if len(problem) < 15:
                continue
            sh = shingles(problem)
            if too_close(sh, index, pool, args.jaccard) or too_close(sh, seen_index, seen, 0.8):
                dropped_dup += 1
                continue
            for s in sh:
                seen_index[s].add(len(seen))
            seen.append(sh)
            candidates.append({"id": f"synth{len(candidates):05d}", "skill": skill, "problem": problem})

    results = solve_and_verify(backend, candidates, args.n, 0.7, use_hint=False)
    kept = 0
    per_skill = Counter()
    with open(SFT_DIR / "synth_pot.jsonl", "w", encoding="utf-8") as fh:
        for row, samples in zip(candidates, results):
            votes = Counter(a for _, a in samples)
            if not votes:
                continue
            answer, count = votes.most_common(1)[0]
            if count < args.agree:
                continue
            program = next(c for c, a in samples if a == answer)
            rec = sft_record(row["id"], row["skill"], row["problem"], program, "synthetic")
            rec["answer"] = answer
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            per_skill[row["skill"]] += 1

    stats = {"teacher": args.teacher, "generation_calls": len(convs), "candidates": len(candidates),
             "dropped_near_duplicates": dropped_dup, "kept_after_agreement": kept,
             "agreement_rule": f">={args.agree}/{args.n}", "seconds": round(time.time() - t0, 1),
             "per_skill_kept": dict(sorted(per_skill.items()))}
    (METRICS_DIR / "synth_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"synth: {len(candidates)} candidates, {dropped_dup} near-duplicates dropped, {kept} kept")


if __name__ == "__main__":
    main()
