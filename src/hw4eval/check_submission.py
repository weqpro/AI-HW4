"""Validate a Kaggle submission file (FROZEN).

    python -m src.hw4eval.check_submission submissions/NAME.csv

Checks: exactly the columns id,answer; same ids in the same order as
sample_submission.csv; no empty answers; every answer already canonical.
"""
from __future__ import annotations

import sys

import pandas as pd

from .data import DATA_DIR
from .normalize import is_canonical


def check(path: str) -> list[str]:
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str, keep_default_na=False)
    problems = []
    if list(sub.columns) != ["id", "answer"]:
        problems.append(f"columns are {list(sub.columns)}, expected ['id', 'answer']")
        return problems
    if len(sub) != len(sample):
        problems.append(f"{len(sub)} rows, expected {len(sample)}")
    if sub["id"].tolist() != sample["id"].tolist():
        problems.append("ids differ from sample_submission.csv or are in a different order")
    if sub["id"].duplicated().any():
        problems.append(f"{int(sub['id'].duplicated().sum())} duplicated ids")
    empty = sub["answer"].str.strip().eq("")
    if empty.any():
        problems.append(f"{int(empty.sum())} empty answers (write 0 instead)")
    bad = ~sub["answer"].map(is_canonical)
    if bad.any():
        problems.append(f"{int(bad.sum())} answers not in canonical format, e.g. {sub.loc[bad, 'answer'].head(3).tolist()}")
    return problems


if __name__ == "__main__":
    issues = check(sys.argv[1])
    print("OK" if not issues else "INVALID: " + "; ".join(issues))
    sys.exit(1 if issues else 0)
