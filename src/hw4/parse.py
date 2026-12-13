"""Pull the final answer or the Python program out of a model's text.

These functions only READ what the model wrote; they never compute an answer.
"""
from __future__ import annotations

import re
from collections import Counter

from src.hw4eval.normalize import canonical

_ANSWER_TAG = re.compile(r"(?:Відповідь|Answer|Ответ)\s*[:：]", re.IGNORECASE)
_NUM = re.compile(
    r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?"           # 1 220 / 17,7 / 3.5
    r"(?:\s+\d+\s*/\s*\d+|\s*/\s*\d+(?:[ \u00a0]\d{3})*)?"  # mixed 2 1/3 or fraction 9/10
)
_LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")
_CODE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


def _clean(text: str) -> str:
    text = _LATEX_FRAC.sub(r"\1/\2", text)
    return text.replace("**", "").replace("\u2212", "-").replace("\\,", "").replace("$", "")


def extract_answer(text: str | None) -> str | None:
    """Canonical number after the last 'Відповідь:'; otherwise the last number in the text."""
    if not text:
        return None
    t = _clean(text)
    tags = list(_ANSWER_TAG.finditer(t))
    if tags:
        tail = t[tags[-1].end():]
        m = _NUM.search(tail)
        if m:
            return canonical(m.group(0))
    nums = _NUM.findall(t)
    return canonical(nums[-1]) if nums else None


def extract_code(text: str | None) -> str | None:
    if not text:
        return None
    blocks = _CODE.findall(text)
    if blocks:
        with_print = [b for b in blocks if "print" in b]
        return with_print[-1] if with_print else blocks[-1]
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", text, re.DOTALL)   # cut-off block
    if m:
        return m.group(1)
    return text if "print(" in text else None


def majority(answers: list[str | None]) -> str | None:
    """Most common non-empty answer; ties go to the earliest sample."""
    valid = [a for a in answers if a]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(a for a in valid if counts[a] == best)
