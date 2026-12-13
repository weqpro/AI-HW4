"""Canonical answer format for HW4 (FROZEN: Claude Code may not edit this file).

Kaggle compares strings after both sides are in canonical form:
  * integer without spaces/separators:   1220
  * decimal with a dot, no trailing 0s:  17.7   (train.csv uses a comma: 17,7)
  * fraction a/b in lowest terms:        9/10

This module ONLY changes how a number is written. It never decides whether an
answer should be a fraction or a decimal and never computes anything from the
problem, so it stays within the "the model solves the problem" rule.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_MAX_DECIMALS = 9  # trims float noise such as 0.30000000000000004
_SPACES = re.compile(r"[\s\u00a0\u202f\u2009\u2007]+")
_MIXED = re.compile(r"^(-?)(\d+)\s+(\d+)\s*/\s*(\d+)$")
_FRACTION = re.compile(r"^(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)$")
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")
_LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")


def _fmt_fraction(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def _fmt_decimal(d: Decimal) -> str | None:
    if not d.is_finite():
        return None
    if d == d.to_integral_value():
        return str(int(d))
    exp = d.as_tuple().exponent
    if isinstance(exp, int) and -exp > _MAX_DECIMALS:
        d = d.quantize(Decimal(1).scaleb(-_MAX_DECIMALS))
        if d == d.to_integral_value():
            return str(int(d))
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def canonical(x) -> str | None:
    """Return the canonical string for a number, or None if x is not a number.

    Accepts int, float, Decimal, Fraction or a string such as "17,7", "1 220",
    "9/10", "2 1/3" (mixed number -> 7/3), "\\frac{3}{4}", "25%".
    """
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, Fraction):
        return _fmt_fraction(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return _fmt_decimal(Decimal(repr(x)))
    if isinstance(x, Decimal):
        return _fmt_decimal(x)

    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("$", "")
    s = _LATEX_FRAC.sub(r"\1/\2", s)
    s = s.replace("**", "")
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[len("\\boxed{"):-1]
    s = s.strip()
    s = s.rstrip(".;").rstrip("%").strip()

    m = _MIXED.match(s)
    if m:
        sign, whole, num, den = m.groups()
        if int(den) == 0:
            return None
        value = int(whole) + Fraction(int(num), int(den))
        return _fmt_fraction(-value if sign else value)

    s = _SPACES.sub("", s)          # thousands separators: "1 220" -> "1220"
    s = s.replace(",", ".")          # Ukrainian decimal comma

    m = _FRACTION.match(s)
    if m:
        try:
            num, den = Fraction(Decimal(m.group(1))), Fraction(Decimal(m.group(2)))
        except InvalidOperation:
            return None
        if den == 0:
            return None
        return _fmt_fraction(num / den)

    if _NUMBER.match(s):
        try:
            return _fmt_decimal(Decimal(s))
        except InvalidOperation:
            return None
    return None


def value_of(s) -> Fraction | None:
    """Exact numeric value of a canonical-able string (for format-error analysis)."""
    c = canonical(s)
    if c is None:
        return None
    if "/" in c:
        a, b = c.split("/")
        return Fraction(int(a), int(b))
    return Fraction(Decimal(c))


def is_canonical(s) -> bool:
    return isinstance(s, str) and canonical(s) == s
