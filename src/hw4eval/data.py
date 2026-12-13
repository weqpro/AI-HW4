"""Load competition CSVs with standard column names (FROZEN).

The column names of train.csv are not known in advance. They are detected from
candidate lists; if detection is wrong, the HUMAN writes splits/columns.json, e.g.
{"problem": "question", "skill": "topic"}. Claude Code cannot edit splits/.

Standard names: id, problem, answer, skill, hint, wrong
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HW4_DATA_DIR", ROOT / "data"))
SPLITS_DIR = Path(os.environ.get("HW4_SPLITS_DIR", ROOT / "splits"))
OUT_DIR = Path(os.environ.get("HW4_OUT_DIR", ROOT / "outputs"))

CANDIDATES = {
    "id": ["id", "row_id", "problem_id"],
    "problem": ["problem", "question", "text", "task", "condition", "prompt", "statement"],
    "answer": ["answer", "target", "label", "correct_answer"],
    "skill": ["skill", "topic", "category", "type", "section", "subtopic", "skill_id"],
    "hint": ["hint", "hints", "solution", "explanation"],
    "wrong": ["typical_errors", "typical_wrong_answers", "wrong_answers",
              "typical_error", "distractors", "common_mistakes"],
}


def column_map(df: pd.DataFrame) -> dict[str, str]:
    override = {}
    p = SPLITS_DIR / "columns.json"
    if p.exists():
        override = json.loads(p.read_text(encoding="utf-8"))
    lower = {c.lower(): c for c in df.columns}
    out: dict[str, str] = {}
    for key, cands in CANDIDATES.items():
        if key in override:
            out[key] = override[key]
            continue
        for c in cands:
            if c in lower:
                out[key] = lower[c]
                break
    return out


def load(name: str) -> pd.DataFrame:
    """name: 'train' | 'test' | 'sample_submission'. Returns standard column names."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
    cmap = column_map(df)
    if "id" not in cmap:
        raise KeyError(f"no id column in {name}.csv; write splits/columns.json")
    df = df.rename(columns={v: k for k, v in cmap.items()})
    if "skill" not in df.columns:
        df["skill"] = "all"
    return df
