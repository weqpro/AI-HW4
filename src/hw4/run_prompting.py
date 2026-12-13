"""Run one model with several prompting strategies on a split (one model load).

    python -m src.hw4.run_prompting --model mamay --strategies direct,cot,plan,fewshot,pot,pot_sc --split val
    python -m src.hw4.run_prompting --model mamay --strategies pot_sc --split val --limit 20      # smoke test
    python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --strategies pot_sc --split test

A strategy ending in _sc uses self-consistency: --n samples at --temperature, majority vote.
Code strategies (pot, pot_fs) also write a "_fb" variant where rows whose program
failed fall back to greedy chain-of-thought.

Writes
  outputs/preds/<tag>__<strategy>.csv             id,answer (val/dev)
  submissions/<tag>__<strategy>.csv               id,answer (test; checked by the referee)
  outputs/metrics/<tag>__<strategy>.json          scores from the frozen referee (val/dev)
  outputs/metrics/<tag>__<strategy>.gen.json      time, code-failure counts, fallback use
  outputs/raw/<split>/<tag>__<strategy>.jsonl     full generations (human-only)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import pandas as pd

from src.hw4eval import score as referee
from src.hw4eval.check_submission import check
from src.hw4eval.data import load
from src.hw4eval.splits import ids

from .backends import make_backend
from .config import (METRICS_DIR, PREDS_DIR, RAW_DIR, SFT_DIR, SUBMISSIONS_DIR, ensure_dirs,
                     is_submission_model, tag_of)
from .parse import extract_answer, majority
from .prompts import CODE_STRATEGIES, MAX_TOKENS, STRATEGIES, build_messages
from .sandbox import run_many


def load_split(split: str) -> pd.DataFrame:
    if split == "test":
        df = load("test")
        order = load("sample_submission")["id"].tolist()
        return df.set_index("id").loc[order].reset_index()
    train = load("train").set_index("id")
    return train.loc[ids(split)].reset_index()


def example_pools() -> dict[str, pd.DataFrame]:
    train = load("train").set_index("id")
    pools = {"fewshot": train.loc[ids("dev")].reset_index()}
    teacher = SFT_DIR / "teacher_pot.jsonl"
    if teacher.exists():
        rows = [json.loads(line) for line in teacher.read_text(encoding="utf-8").splitlines()]
        pools["pot_fs"] = pd.DataFrame([{"id": r["id"], "skill": r["skill"], "problem": r["problem"],
                                         "program": r["program"]} for r in rows]).drop_duplicates("id")
    return pools


def parse_spec(spec: str) -> tuple[str, bool]:
    base, sc = (spec[:-3], True) if spec.endswith("_sc") else (spec, False)
    if base not in STRATEGIES:
        raise SystemExit(f"unknown strategy {spec}; choose from {STRATEGIES} (+ _sc)")
    return base, sc


def generate(backend, df: pd.DataFrame, base: str, n: int, temperature: float, pools, k: int):
    convs = [build_messages(r.problem, base, row_id=r.id, skill=r.skill, examples=pools.get(base), k=k)
             for r in df.itertuples()]
    texts = backend.chat(convs, n=n, temperature=temperature, max_tokens=MAX_TOKENS[base])
    statuses: list[list[str]] = []
    if base in CODE_STRATEGIES:
        from .parse import extract_code
        flat = run_many([extract_code(t) for samples in texts for t in samples])
        answers, it = [], iter(flat)
        for samples in texts:
            res = [next(it) for _ in samples]
            answers.append([a for a, _ in res])
            statuses.append([s for _, s in res])
    else:
        answers = [[extract_answer(t) for t in samples] for samples in texts]
        statuses = [["ok" if a else "no_answer" for a in row] for row in answers]
    return texts, answers, statuses


def save_preds(df: pd.DataFrame, finals: list[str | None], split: str, name: str) -> str:
    preds = pd.DataFrame({"id": df["id"], "answer": [f or "" for f in finals]})
    if split == "test":
        preds["answer"] = preds["answer"].replace("", "0")
        path = SUBMISSIONS_DIR / f"{name}.csv"
    else:
        path = (PREDS_DIR if split == "val" else PREDS_DIR / split) / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(path, index=False)
    return str(path)


def report(path: str, split: str, limited: bool) -> str:
    if split == "test":
        issues = check(path)
        return f"{path}: " + ("submission OK" if not issues else "INVALID " + "; ".join(issues))
    if limited or split == "lockbox":
        return f"{path}: written (not scored: {'smoke run' if limited else 'lockbox is human-only'})"
    return referee.summary_line(referee.run(path, split))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--strategies", default="direct,cot,plan,fewshot,pot,pot_sc")
    ap.add_argument("--split", default="val", choices=["val", "dev", "lockbox", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--k", type=int, default=3, help="few-shot examples")
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    if args.split == "test" and not is_submission_model(args.model):
        raise SystemExit("rules: only Gemma-3-4B / MamayLM (or your fine-tunes of them) may answer test")
    ensure_dirs()
    tag = args.tag or tag_of(args.model)
    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    pools = example_pools()
    backend = make_backend(args.model, max_model_len=args.max_model_len)
    raw_dir = RAW_DIR / args.split
    raw_dir.mkdir(parents=True, exist_ok=True)

    for spec in args.strategies.split(","):
        base, sc = parse_spec(spec.strip())
        if base == "pot_fs" and "pot_fs" not in pools:
            print(f"skip {spec}: run src.hw4.teacher first (needs verified teacher programs)")
            continue
        name = f"{tag}__{spec}" + (f"__lim{args.limit}" if args.limit else "")
        t0 = time.time()
        texts, answers, statuses = generate(backend, df, base, args.n if sc else 1,
                                            args.temperature if sc else 0.0, pools, args.k)
        finals = [majority(a) for a in answers]
        gen = {"run": name, "split": args.split, "rows": len(df), "samples_per_row": args.n if sc else 1,
               "seconds": round(time.time() - t0, 1),
               "status_counts": dict(Counter(s for row in statuses for s in row)),
               "rows_without_answer": sum(f is None for f in finals)}
        written = [save_preds(df, finals, args.split, name)]

        if base in CODE_STRATEGIES:
            missing = [i for i, f in enumerate(finals) if f is None]
            fb = list(finals)
            if missing:
                _, cot_answers, _ = generate(backend, df.iloc[missing], "cot", 1, 0.0, pools, args.k)
                for i, a in zip(missing, cot_answers):
                    fb[i] = a[0]
            gen["fallback_rows"] = len(missing)
            written.append(save_preds(df, fb, args.split, f"{name}_fb"))

        with open(raw_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r, t, a, s, f in zip(df.itertuples(), texts, answers, statuses, finals):
                fh.write(json.dumps({"id": r.id, "skill": r.skill, "problem": r.problem, "outputs": t,
                                     "answers": a, "status": s, "final": f}, ensure_ascii=False) + "\n")
        (METRICS_DIR / f"{name}.gen.json").write_text(json.dumps(gen, indent=2), encoding="utf-8")
        for path in written:
            print(report(path, args.split, bool(args.limit)))


if __name__ == "__main__":
    main()
