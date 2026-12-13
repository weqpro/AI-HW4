"""Ukrainian prompts for every strategy. One function builds the chat messages.

Strategies
  direct   answer only
  cot      step-by-step reasoning, ends with "Відповідь: <число>"
  plan     plan-then-solve
  fewshot  cot with k solved examples of the same skill from the dev split (hint + answer)
  pot      the model writes Python; we run it (tool use)
  pot_fs   pot with k verified teacher programs of the same skill as examples
"""
from __future__ import annotations

import hashlib

import pandas as pd

from src.hw4eval.normalize import canonical

SYSTEM = "Ти — уважний учитель математики 5 класу. Ти розв'язуєш задачі українською мовою і ретельно перевіряєш обчислення."

FORMAT = (
    "Формат відповіді: лише число, без одиниць вимірювання і без слів. "
    "Ціле число пиши без пробілів (1220). Десятковий дріб — через крапку (17.7). "
    "Звичайний дріб — у вигляді a/b, нескоротний (9/10); мішане число перетвори на неправильний дріб (7/3)."
)

INSTRUCTIONS = {
    "direct": f"{FORMAT}\nНапиши тільки один рядок: «Відповідь: <число>».",
    "cot": f"Розв'яжи задачу крок за кроком, перевіряючи кожне обчислення.\n{FORMAT}\n"
           "Останній рядок має бути таким: «Відповідь: <число>».",
    "plan": "Спочатку склади короткий план розв'язання (2–4 пункти). Потім виконай план крок за кроком "
            f"і перевір результат.\n{FORMAT}\nОстанній рядок має бути таким: «Відповідь: <число>».",
    "pot": (
        "Напиши програму мовою Python, яка розв'язує цю задачу.\n"
        "Правила:\n"
        "- Обчислюй точно: звичайні дроби — Fraction(a, b), десяткові дроби — Decimal('2.5'), не float.\n"
        "- Для округлення використовуй round_half_up(x, n) — вона вже визначена і округлює як у школі "
        "(n — кількість знаків після коми; n=-1 — до десятків, n=-2 — до сотень).\n"
        "- Fraction, Decimal, math і round_half_up уже імпортовані. Не використовуй input().\n"
        "- Коротко пиши план у коментарях.\n"
        "- Наприкінці виведи лише відповідь: print(answer). Якщо відповідь — звичайний дріб, answer має бути Fraction; "
        "якщо десятковий дріб — Decimal; якщо ціле число — int.\n"
        "Дай відповідь одним блоком ```python ... ```."
    ),
}
INSTRUCTIONS["fewshot"] = INSTRUCTIONS["cot"]
INSTRUCTIONS["pot_fs"] = INSTRUCTIONS["pot"]

STRATEGIES = ["direct", "cot", "plan", "fewshot", "pot", "pot_fs"]
CODE_STRATEGIES = {"pot", "pot_fs"}


def user_turn(problem: str, strategy: str, hint: str | None = None) -> str:
    text = f"Задача: {problem.strip()}\n\n{INSTRUCTIONS[strategy]}"
    if hint:
        text += f"\n\nПідказка до розв'язання: {hint.strip()}"
    return text


def _stable_rank(key: str) -> str:
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def pick_examples(pool: pd.DataFrame, row_id: str, skill: str, k: int) -> pd.DataFrame:
    """k examples of the same skill (other skills fill any gap), deterministic per row."""
    pool = pool[pool["id"] != row_id]
    same = pool[pool["skill"] == skill]
    other = pool[pool["skill"] != skill]
    order = lambda df: df.assign(_r=df["id"].map(lambda i: _stable_rank(row_id + i))).sort_values("_r")
    chosen = order(same).head(k)
    if len(chosen) < k:
        chosen = pd.concat([chosen, order(other).head(k - len(chosen))])
    return chosen


def build_messages(problem: str, strategy: str, *, row_id: str = "", skill: str = "",
                   examples: pd.DataFrame | None = None, k: int = 3, hint: str | None = None) -> list[dict]:
    """Chat messages for one problem.

    examples: for 'fewshot' the dev rows (id, skill, problem, hint, answer);
              for 'pot_fs' verified teacher rows (id, skill, problem, program).
    """
    messages = [{"role": "system", "content": SYSTEM}]
    if strategy in ("fewshot", "pot_fs"):
        if examples is None or examples.empty:
            raise ValueError(f"{strategy} needs an example pool")
        for _, ex in pick_examples(examples, row_id, skill, k).iterrows():
            messages.append({"role": "user", "content": user_turn(ex["problem"], strategy)})
            if strategy == "fewshot":
                hint_text = str(ex.get("hint", "") or "").strip()
                body = f"Розв'язання: {hint_text}\n" if hint_text else ""
                messages.append({"role": "assistant", "content": f"{body}Відповідь: {canonical(ex['answer'])}"})
            else:
                messages.append({"role": "assistant", "content": f"```python\n{ex['program'].strip()}\n```"})
    messages.append({"role": "user", "content": user_turn(problem, strategy, hint)})
    return messages


MAX_TOKENS = {"direct": 48, "cot": 1024, "plan": 1200, "fewshot": 1024, "pot": 768, "pot_fs": 768}
