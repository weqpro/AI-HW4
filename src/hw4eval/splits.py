"""Create the fixed splits ONCE (FROZEN).

  splits/val_ids.txt      300 rows: every comparison in the report uses this split
  splits/lockbox_ids.txt  150 rows: scored ONCE, by the human, at the very end
  splits/dev_ids.txt      the rest: few-shot examples, teacher data, fine-tuning

Stratified by skill, seed 42. Refuses to overwrite existing splits.

    python -m src.hw4eval.splits
"""
from __future__ import annotations

import json
import os

import pandas as pd

from .data import SPLITS_DIR, column_map, load, DATA_DIR

SEED = 42
VAL_SIZE = int(os.environ.get("HW4_VAL_SIZE", 300))
LOCKBOX_SIZE = int(os.environ.get("HW4_LOCKBOX_SIZE", 150))


def _take(df: pd.DataFrame, size: int, seed: int) -> pd.Index:
    frac = size / len(df)
    shuffled = df.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby("skill").cumcount()
    group_n = shuffled.groupby("skill")["id"].transform("size")
    quota = (group_n * frac).round().astype(int)
    picked = shuffled[rank < quota]
    if len(picked) > size:                      # rounding overshoot
        picked = picked.sample(n=size, random_state=seed)
    elif len(picked) < size:                    # rounding undershoot
        rest = shuffled.drop(picked.index)
        picked = pd.concat([picked, rest.sample(n=size - len(picked), random_state=seed)])
    return picked.index


def main() -> None:
    SPLITS_DIR.mkdir(exist_ok=True)
    targets = [SPLITS_DIR / f for f in ("val_ids.txt", "lockbox_ids.txt", "dev_ids.txt")]
    if any(p.exists() for p in targets):
        raise SystemExit("splits already exist; they are frozen. Delete them by hand only if you mean it.")
    train = load("train")
    val_idx = _take(train, VAL_SIZE, SEED)
    rest = train.drop(val_idx)
    lock_idx = _take(rest, LOCKBOX_SIZE, SEED + 1)
    dev = rest.drop(lock_idx)
    for path, ids in zip(targets, (train.loc[val_idx, "id"], rest.loc[lock_idx, "id"], dev["id"])):
        path.write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    raw_cols = column_map(pd.read_csv(DATA_DIR / "train.csv", dtype=str, nrows=1))
    meta = {"seed": SEED, "val": len(val_idx), "lockbox": len(lock_idx), "dev": len(dev),
            "columns": raw_cols, "skills": int(train["skill"].nunique())}
    (SPLITS_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


def ids(split: str) -> list[str]:
    path = SPLITS_DIR / f"{split}_ids.txt"
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


if __name__ == "__main__":
    main()
