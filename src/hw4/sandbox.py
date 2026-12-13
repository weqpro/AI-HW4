"""Run model-written Python in a separate, time- and memory-limited process (tool use)."""
from __future__ import annotations

import os
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .parse import extract_answer

PRELUDE = '''\
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP, getcontext
import math
getcontext().prec = 50

def round_half_up(x, ndigits=0):
    """School rounding (2.25 -> 2.3). ndigits<0 rounds to tens, hundreds, ..."""
    if isinstance(x, Fraction):
        d = Decimal(x.numerator) / Decimal(x.denominator)
    elif isinstance(x, Decimal):
        d = x
    else:
        d = Decimal(str(x))
    r = d.quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_UP)
    return int(r) if ndigits <= 0 else r
'''

TIMEOUT_S = 5
MEMORY_BYTES = 1 << 30


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
    os.setsid()


def run_code(code: str | None) -> tuple[str | None, str]:
    """Returns (canonical answer or None, status). Status: ok|no_code|timeout|error|no_output|not_a_number."""
    if not code:
        return None, "no_code"
    if "input(" in code:
        code = code.replace("input(", "(lambda *a: '0')(")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", PRELUDE + "\n" + code], capture_output=True,
                                  text=True, timeout=TIMEOUT_S + 1, cwd=tmp, preexec_fn=_limits,
                                  env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired:
            return None, "timeout"
    if proc.returncode < 0:          # killed by the CPU/memory limit
        return None, "timeout"
    if proc.returncode != 0:
        return None, "error"
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return None, "no_output"
    answer = extract_answer(lines[-1])
    return (answer, "ok") if answer else (None, "not_a_number")


def run_many(codes: list[str | None], workers: int | None = None) -> list[tuple[str | None, str]]:
    workers = workers or max(2, (os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_code, codes))
