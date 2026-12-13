"""Unit tests for parsing, the code sandbox, prompts and teacher filters (CPU only)."""
import pandas as pd

from src.hw4.parse import extract_answer, extract_code, majority
from src.hw4.prompts import STRATEGIES, build_messages
from src.hw4.sandbox import run_code
from src.hw4.teacher import is_trivial


def test_extract_answer():
    assert extract_answer("Крок 1 ... 12 + 5 = 17\nВідповідь: 17,7 см") == "17.7"
    assert extract_answer("**Відповідь:** 1 220 грн") == "1220"
    assert extract_answer("Відповідь: \\frac{3}{4}") == "3/4"
    assert extract_answer("Відповідь: 2 1/3") == "7/3"
    assert extract_answer("спочатку 3, потім 8. Отже 11") == "11"
    assert extract_answer("Відповідь: 9/10.") == "9/10"
    assert extract_answer("") is None and extract_answer("немає чисел") is None


def test_extract_code():
    text = "План\n```python\nx = 1\n```\nі ще\n```python\nprint(x + 1)\n```"
    assert extract_code(text).strip() == "print(x + 1)"
    assert extract_code("```python\nprint(5)") .strip() == "print(5)"      # cut-off block
    assert extract_code("no code here") is None


def test_sandbox_exact_math_and_rounding():
    assert run_code("print(Fraction(1, 3) + Fraction(1, 6))") == ("1/2", "ok")
    assert run_code("print(Decimal('0.1') + Decimal('0.2'))") == ("0.3", "ok")
    assert run_code("print(0.1 + 0.2)") == ("0.3", "ok")                  # float noise trimmed
    assert run_code("print(round_half_up(Decimal('2.25'), 1))") == ("2.3", "ok")
    assert run_code("print(round_half_up(1250, -2))") == ("1300", "ok")
    assert run_code("print(round(2.25, 1))")[0] == "2.2"                # why round_half_up exists


def test_sandbox_failures():
    assert run_code("while True: pass")[1] == "timeout"
    assert run_code("raise ValueError()")[1] == "error"
    assert run_code("x = 1")[1] == "no_output"
    assert run_code("print('hello')")[1] == "not_a_number"
    assert run_code(None)[1] == "no_code"


def test_majority():
    assert majority(["5", None, "6", "6"]) == "6"
    assert majority(["5", "6"]) == "5"
    assert majority([None, None]) is None


def test_prompts_build_all():
    pool = pd.DataFrame({"id": ["d1", "d2", "d3", "d4"], "skill": ["a", "a", "b", "a"],
                         "problem": ["p1", "p2", "p3", "p4"], "hint": ["h", "", "h", "h"],
                         "answer": ["1", "2,5", "3", "4"], "program": ["print(1)"] * 4})
    for s in STRATEGIES:
        msgs = build_messages("Задача X", s, row_id="v1", skill="a", examples=pool, k=3)
        assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
        assert "Задача X" in msgs[-1]["content"]
    few = build_messages("Q", "fewshot", row_id="v1", skill="a", examples=pool, k=3)
    assert len(few) == 1 + 2 * 3 + 1 and "Відповідь: 2.5" in "".join(m["content"] for m in few)


def test_trivial_program_filter():
    assert is_trivial("print(42)")
    assert is_trivial("answer = Fraction(3, 4)\nprint(answer)")
    assert not is_trivial("a = 12\nb = 5\nprint(a * b)")
    assert not is_trivial("print(Fraction(3, 4) + Fraction(1, 8))")
