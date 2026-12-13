"""Describe the competition CSVs WITHOUT showing any problem text.

    python tools/schema.py

This is the only way Claude Code looks at the data. It prints column names,
dtypes, row counts, text lengths, value counts for low-cardinality columns
(such as skill), and the answer-format mix. It never prints a row.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("HW4_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
LOW_CARDINALITY = 60


def answer_format(series: pd.Series) -> dict[str, int]:
    kinds = {"integer": r"^-?\d+$", "decimal_comma": r"^-?\d+,\d+$", "decimal_dot": r"^-?\d+\.\d+$",
             "fraction": r"^-?\d+/\d+$"}
    s = series.astype(str).str.strip()
    out = {k: int(s.str.match(p).sum()) for k, p in kinds.items()}
    out["other"] = len(s) - sum(out.values())
    return out


def describe(name: str) -> None:
    path = DATA / f"{name}.csv"
    if not path.exists():
        print(f"{name}.csv: missing")
        return
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    print(f"\n== {name}.csv: {len(df)} rows, {len(df.columns)} columns")
    for col in df.columns:
        s = df[col]
        nunique = s.nunique()
        lengths = s.str.len()
        line = f"  {col!r}: unique={nunique} empty={int(s.eq('').sum())} len(mean/max)={lengths.mean():.0f}/{lengths.max()}"
        if col.lower() in {"answer", "target", "label"}:
            line += f" format={answer_format(s)}"
        print(line)
        is_text = re.search(r"answer|target|label|error|wrong|distract|hint|solution|problem|question|text|task|condition|statement|prompt", col, re.I)
        if 1 < nunique <= min(LOW_CARDINALITY, len(df) / 5) and lengths.mean() < 40 and not is_text:
            counts = s.value_counts().head(LOW_CARDINALITY)
            print("    values:", ", ".join(f"{k}={v}" for k, v in counts.items()))
        elif re.search(r"error|wrong|distract", col, re.I):
            print("    looks like:", "JSON list" if s.str.startswith("[").mean() > 0.5 else "delimited text")


if __name__ == "__main__":
    for n in ("train", "test", "sample_submission"):
        describe(n)
