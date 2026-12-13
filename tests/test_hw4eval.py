"""Tests for the frozen referee (FROZEN). Fixtures contain ids and numbers only."""
from decimal import Decimal
from fractions import Fraction

import pandas as pd
import pytest

from src.hw4eval import score as score_mod
from src.hw4eval.normalize import canonical, is_canonical, value_of


@pytest.mark.parametrize("raw, expected", [
    ("1220", "1220"), ("1 220", "1220"), ("1 220", "1220"), ("17,7", "17.7"),
    ("17.70", "17.7"), ("3,50", "3.5"), ("5.0", "5"), ("0,5", "0.5"), ("9/10", "9/10"),
    ("18/20", "9/10"), ("4/2", "2"), ("2 1/3", "7/3"), ("\\frac{3}{4}", "3/4"),
    ("\\boxed{12}", "12"), ("25%", "25"), ("**42**", "42"), ("−3", "-3"), ("12.", "12"),
    ("1/0", None), ("abc", None), ("", None), ("nan", None),
])
def test_canonical_strings(raw, expected):
    assert canonical(raw) == expected


def test_canonical_objects():
    assert canonical(Fraction(6, 8)) == "3/4"
    assert canonical(Fraction(10, 5)) == "2"
    assert canonical(0.1 + 0.2) == "0.3"
    assert canonical(2.5) == "2.5"
    assert canonical(Decimal("2.50")) == "2.5"
    assert canonical(7) == "7"
    assert canonical(True) is None
    assert canonical(float("inf")) is None


def test_value_and_flags():
    assert value_of("0,5") == value_of("1/2")
    assert is_canonical("9/10") and not is_canonical("18/20") and not is_canonical("17,7")


@pytest.fixture
def fake_split(monkeypatch):
    train = pd.DataFrame({
        "id": ["a", "b", "c", "d"], "answer": ["17,7", "9/10", "5", "12"],
        "skill": ["dec", "frac", "int", "int"], "wrong": ["", "", "[\"6\"]", ""],
    })
    monkeypatch.setattr(score_mod, "load", lambda name: train.copy())
    monkeypatch.setattr(score_mod, "ids", lambda split: ["a", "b", "c", "d"])
    return train


def test_score_categories(fake_split):
    preds = pd.DataFrame({"id": ["a", "b", "c"], "answer": ["17.7", "0.9", "6"]})
    rows = score_mod.score_frame(preds, "val")
    cats = dict(zip(rows["id"], rows["category"]))
    assert cats == {"a": "correct", "b": "format_only", "c": "typical_wrong", "d": "no_answer"}
    summary = score_mod.summarize(rows)
    assert summary["accuracy"] == 0.25 and summary["n"] == 4


def test_compare_and_lockbox(fake_split, monkeypatch):
    new = score_mod.score_frame(pd.DataFrame({"id": list("abcd"), "answer": ["17.7", "9/10", "5", "1"]}), "val")
    old = score_mod.score_frame(pd.DataFrame({"id": list("abcd"), "answer": ["17.7", "1", "1", "1"]}), "val")
    cmp = score_mod.compare(new, old)
    assert cmp["new_only_correct"] == 2 and cmp["old_only_correct"] == 0 and cmp["delta"] == 0.5
    monkeypatch.delenv("HW4_UNLOCK_LOCKBOX", raising=False)
    with pytest.raises(SystemExit):
        score_mod.score_frame(pd.DataFrame({"id": ["a"], "answer": ["1"]}), "lockbox")
