"""End-to-end CPU run of the whole pipeline with the stub model and placeholder data.

The placeholder rows are not math problems and are never used for training a real
model; they only exercise file formats and code paths.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def make_fixture(tmp: Path) -> dict:
    data = tmp / "data"
    data.mkdir()
    answers = ["5", "6", "2,3", "1/2", "17,7"]
    train = pd.DataFrame({
        "id": [f"t{i:03d}" for i in range(80)],
        "problem": [f"тестова задача номер {i} для перевірки формату" for i in range(80)],
        "answer": [answers[i % 5] for i in range(80)],
        "skill": [["decimals", "fractions", "rounding", "words"][i % 4] for i in range(80)],
        "hint": ["підказка" for _ in range(80)],
        "typical_errors": [json.dumps(["6"]) if i % 5 == 0 else "[]" for i in range(80)],
    })
    test = pd.DataFrame({"id": [f"x{i:03d}" for i in range(30)],
                         "problem": [f"тестова задача тесту {i}" for i in range(30)],
                         "skill": ["words"] * 30})
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    pd.DataFrame({"id": test["id"][::-1], "answer": 0}).to_csv(data / "sample_submission.csv", index=False)
    env = dict(os.environ, HW4_DATA_DIR=str(data), HW4_SPLITS_DIR=str(tmp / "splits"),
               HW4_OUT_DIR=str(tmp / "outputs"), HW4_SUBMISSIONS_DIR=str(tmp / "submissions"),
               HW4_IMAGES_DIR=str(tmp / "images"), HW4_VAL_SIZE="20", HW4_LOCKBOX_SIZE="10")
    env.pop("HW4_UNLOCK_LOCKBOX", None)
    return env


def run(env, *args, ok=True):
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    if ok and proc.returncode != 0:
        raise AssertionError(f"{args} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}")
    return proc


def test_full_pipeline(tmp_path):
    env = make_fixture(tmp_path)
    out = tmp_path / "outputs"

    run(env, "-m", "src.hw4eval.splits")
    meta = json.loads((tmp_path / "splits" / "meta.json").read_text())
    assert meta["val"] == 20 and meta["lockbox"] == 10 and meta["dev"] == 50
    assert run(env, "-m", "src.hw4eval.splits", ok=False).returncode != 0          # frozen

    schema = run(env, "tools/schema.py").stdout
    assert "тестова" not in schema and "skill" in schema

    r = run(env, "-m", "src.hw4.run_prompting", "--model", "stub", "--split", "val", "--n", "3",
            "--strategies", "direct,cot,plan,fewshot,pot,pot_sc,pot_fs").stdout
    assert "acc=" in r and "skip pot_fs" in r
    assert (out / "preds" / "stub__pot_sc_fb.csv").exists()
    assert (out / "metrics" / "stub__cot.json").exists()

    assert "kept" in run(env, "-m", "src.hw4.teacher", "--teacher", "stub", "--n", "3").stdout
    lines = (out / "raw" / "sft" / "teacher_pot.jsonl").read_text().splitlines()
    assert lines and all(json.loads(l)["messages"][-1]["role"] == "assistant" for l in lines)
    assert "acc=" in run(env, "-m", "src.hw4.run_prompting", "--model", "stub", "--strategies", "pot_fs").stdout

    assert "kept" in run(env, "-m", "src.hw4.synth", "--teacher", "stub", "--per-skill", "5", "--n", "3",
                         "--agree", "2").stdout

    sub = run(env, "-m", "src.hw4.run_prompting", "--model", "stub", "--split", "test",
              "--strategies", "pot_sc", "--n", "3").stdout
    assert "submission OK" in sub
    blocked = run(env, "-m", "src.hw4.run_prompting", "--model", "qwen8", "--split", "test", ok=False)
    assert blocked.returncode != 0 and "rules" in blocked.stderr

    smoke = run(env, "-m", "src.hw4.run_prompting", "--model", "stub", "--strategies", "cot", "--limit", "5").stdout
    assert "smoke run" in smoke

    cmp_ = run(env, "-m", "src.hw4eval.score", str(out / "preds" / "stub__pot_sc.csv"),
               "--compare", str(out / "preds" / "stub__cot.csv")).stdout
    assert "mcnemar" not in cmp_ and "p=" in cmp_
    lock = run(env, "-m", "src.hw4eval.score", str(out / "preds" / "stub__cot.csv"), "--split", "lockbox", ok=False)
    assert lock.returncode != 0 and "human-only" in (lock.stderr + lock.stdout)

    assert "best runs" in run(env, "-m", "src.hw4.analyze").stdout
    for f in ("results.md", "per_skill.md", "comparisons.md", "training.md", "results.png", "errors.png"):
        assert (out / "analysis" / f).exists(), f
    assert (out / "raw" / "error_samples.md").exists()
    assert (tmp_path / "docs" / "assets" / "results.png").exists()
