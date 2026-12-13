"""Teacher data: Qwen3 writes Python solutions; keep only programs whose executed answer
equals the gold answer (rejection sampling). Uses the dev split only (never val/lockbox/test).

    python -m src.hw4.teacher --teacher qwen8 --n 4
    python -m src.hw4.teacher --teacher stub --limit 20          # CPU smoke test

The teacher sees the hint (allowed: train data) but never the gold answer. The saved
training example uses the student's prompt (no hint), so training matches inference.

Writes outputs/raw/sft/teacher_pot.jsonl and outputs/metrics/teacher_stats.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict

from src.hw4eval.data import load
from src.hw4eval.normalize import canonical
from src.hw4eval.splits import ids

from .backends import make_backend
from .config import METRICS_DIR, SFT_DIR, ensure_dirs
from .parse import extract_code
from .prompts import build_messages
from .sandbox import run_many

_LITERAL = r"""(?:-?[\d.]+|Fraction\(\s*-?\d+\s*,\s*\d+\s*\)|Decimal\(\s*['"][-\d.]+['"]\s*\)|['"][-\d./]+['"])"""
_TRIVIAL = re.compile(rf"^(?:answer\s*=\s*{_LITERAL}\s*\n)?print\(\s*(?:answer|{_LITERAL})\s*\)$")


def is_trivial(code: str) -> bool:
    """A program that only prints a hard-coded number teaches nothing; drop it."""
    body = "\n".join(ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    return bool(_TRIVIAL.match(body))


def sft_record(row_id: str, skill: str, problem: str, program: str, source: str) -> dict:
    messages = build_messages(problem, "pot")
    messages.append({"role": "assistant", "content": f"```python\n{program.strip()}\n```"})
    return {"id": row_id, "skill": skill, "problem": problem, "program": program.strip(),
            "source": source, "messages": messages}


def solve_and_verify(backend, rows: list[dict], n: int, temperature: float, use_hint: bool):
    """rows: dicts with id, skill, problem, hint, gold (canonical or None for unlabeled).
    Returns per-row list of (program, answer) for every sample whose code ran."""
    convs = [build_messages(r["problem"], "pot", hint=(r.get("hint") or None) if use_hint else None) for r in rows]
    texts = backend.chat(convs, n=n, temperature=temperature, max_tokens=768)
    codes = [[extract_code(t) for t in samples] for samples in texts]
    flat = run_many([c for row in codes for c in row])
    it = iter(flat)
    out = []
    for row_codes in codes:
        results = []
        for code in row_codes:
            answer, status = next(it)
            if status == "ok" and code and not is_trivial(code):
                results.append((code, answer))
        out.append(results)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="qwen8")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--keep", type=int, default=2, help="max distinct verified programs per problem")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()

    train = load("train").set_index("id")
    dev = train.loc[ids("dev")].reset_index()
    if args.limit:
        dev = dev.head(args.limit)
    rows = [{"id": r.id, "skill": r.skill, "problem": r.problem, "hint": getattr(r, "hint", ""),
             "gold": canonical(r.answer)} for r in dev.itertuples()]

    t0 = time.time()
    backend = make_backend(args.teacher)
    results = solve_and_verify(backend, rows, args.n, args.temperature, use_hint=True)

    per_skill = defaultdict(lambda: [0, 0])
    kept = 0
    with open(SFT_DIR / "teacher_pot.jsonl", "w", encoding="utf-8") as fh:
        for row, samples in zip(rows, results):
            per_skill[row["skill"]][1] += 1
            good, seen = [], set()
            for code, answer in samples:
                key = re.sub(r"\s+", "", code)
                if answer == row["gold"] and key not in seen:
                    seen.add(key)
                    good.append(code)
            if good:
                per_skill[row["skill"]][0] += 1
            for code in good[: args.keep]:
                fh.write(json.dumps(sft_record(row["id"], row["skill"], row["problem"], code, "teacher"),
                                    ensure_ascii=False) + "\n")
                kept += 1

    solved = sum(v[0] for v in per_skill.values())
    stats = {"teacher": args.teacher, "samples_per_problem": args.n, "problems": len(rows), "solved": solved,
             "yield": round(solved / max(1, len(rows)), 4), "examples_kept": kept,
             "seconds": round(time.time() - t0, 1),
             "per_skill_yield": {k: round(v[0] / v[1], 3) for k, v in sorted(per_skill.items())}}
    (METRICS_DIR / "teacher_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"teacher: solved {solved}/{len(rows)} dev problems, kept {kept} verified programs")


if __name__ == "__main__":
    main()
