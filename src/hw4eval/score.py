"""The referee (FROZEN). Scores a predictions CSV (id,answer) against a train split.

    python -m src.hw4eval.score outputs/preds/RUN.csv --split val
    python -m src.hw4eval.score outputs/preds/NEW.csv --split val --compare outputs/preds/BEST.csv

Matching is strict string equality with the canonical gold answer, like Kaggle.
Writes outputs/metrics/<RUN>.json (aggregates) and outputs/metrics/<RUN>.rows.csv
(id, skill, category; no problem text). Prints one short summary.

The lockbox split is scored only when the human sets HW4_UNLOCK_LOCKBOX=1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from pathlib import Path

import pandas as pd

from .data import OUT_DIR, load
from .normalize import canonical, value_of
from .splits import ids

CATEGORIES = ["correct", "format_only", "typical_wrong", "no_answer", "other_wrong"]


def _wrong_set(raw: str) -> set[str]:
    if not raw:
        return set()
    items: list = []
    try:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]
    except (ValueError, TypeError):
        items = re.split(r"[;|\n]", raw)
    out = set()
    for it in items:
        c = canonical(str(it))
        if c is not None:
            out.add(c)
    return out


def _categorize(pred: str, gold: str, wrong: set[str]) -> str:
    if pred == gold:
        return "correct"
    if not pred or canonical(pred) is None:
        return "no_answer"
    if value_of(pred) == value_of(gold):
        return "format_only"
    if canonical(pred) in wrong:
        return "typical_wrong"
    return "other_wrong"


def _bootstrap(flags: list[int], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(flags)
    stats = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def _mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def score_frame(preds: pd.DataFrame, split: str) -> pd.DataFrame:
    if split == "lockbox" and os.environ.get("HW4_UNLOCK_LOCKBOX") != "1":
        raise SystemExit("lockbox is human-only: set HW4_UNLOCK_LOCKBOX=1 yourself, once, at the end")
    train = load("train").set_index("id")
    split_ids = ids(split)
    gold = train.loc[split_ids]
    p = preds.assign(id=preds["id"].astype(str)).drop_duplicates("id").set_index("id")["answer"]
    rows = []
    for i in split_ids:
        g = canonical(gold.at[i, "answer"])
        pred = p.get(i, "")
        pred = "" if pd.isna(pred) else str(pred).strip()
        wrong = _wrong_set(gold.at[i, "wrong"]) if "wrong" in gold.columns else set()
        rows.append({"id": i, "skill": gold.at[i, "skill"], "category": _categorize(pred, g, wrong)})
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> dict:
    flags = (rows["category"] == "correct").astype(int).tolist()
    lo, hi = _bootstrap(flags)
    per_skill = (rows.assign(ok=flags).groupby("skill")["ok"].agg(["size", "mean"])
                 .sort_values("mean"))
    return {
        "n": len(rows),
        "accuracy": round(sum(flags) / len(flags), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "categories": {c: int((rows["category"] == c).sum()) for c in CATEGORIES},
        "per_skill": {k: {"n": int(v["size"]), "acc": round(float(v["mean"]), 4)}
                      for k, v in per_skill.iterrows()},
    }


def compare(rows_new: pd.DataFrame, rows_old: pd.DataFrame) -> dict:
    a = rows_new.set_index("id")["category"].eq("correct")
    b = rows_old.set_index("id")["category"].eq("correct").reindex(a.index)
    new_only, old_only = int((a & ~b).sum()), int((~a & b).sum())
    diffs = (a.astype(int) - b.astype(int)).tolist()
    rng = random.Random(1)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return {"delta": round(sum(diffs) / n, 4), "delta_ci95": [round(boots[50], 4), round(boots[1949], 4)],
            "new_only_correct": new_only, "old_only_correct": old_only,
            "mcnemar_p": round(_mcnemar_p(new_only, old_only), 4)}


def run(preds_path: str | Path, split: str = "val", compare_to: str | Path | None = None) -> dict:
    """Score a predictions file, write metrics files, return the result dict."""
    name = Path(preds_path).stem
    rows = score_frame(pd.read_csv(preds_path, dtype=str, keep_default_na=False), split)
    result = {"run": name, "split": split, **summarize(rows)}
    if compare_to:
        old = score_frame(pd.read_csv(compare_to, dtype=str, keep_default_na=False), split)
        result["vs"] = {"baseline": Path(compare_to).stem, **compare(rows, old)}
    out_dir = OUT_DIR / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if split == "val" else f".{split}"
    (out_dir / f"{name}{suffix}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows.to_csv(out_dir / f"{name}{suffix}.rows.csv", index=False)
    return result


def summary_line(result: dict) -> str:
    line = f"{result['run']} [{result['split']}] acc={result['accuracy']:.3f} ci95={result['ci95']} {result['categories']}"
    if "vs" in result:
        v = result["vs"]
        line += f" | vs {v['baseline']}: delta={v['delta']:+.3f} ci95={v['delta_ci95']} p={v['mcnemar_p']}"
    return line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--split", default="val", choices=["val", "lockbox", "dev"])
    ap.add_argument("--compare", default=None, help="baseline predictions CSV for a paired test")
    args = ap.parse_args()
    print(summary_line(run(args.preds, args.split, args.compare)))


if __name__ == "__main__":
    main()
