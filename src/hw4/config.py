"""Model registry and paths."""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.hw4eval.data import OUT_DIR, ROOT

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen8": "Qwen/Qwen3-8B",        # teacher only: never allowed to answer test
    "qwen4": "Qwen/Qwen3-4B",        # teacher only
    "stub": "stub",                  # CPU fake model for tests
}

PREDS_DIR = OUT_DIR / "preds"
METRICS_DIR = OUT_DIR / "metrics"
RAW_DIR = OUT_DIR / "raw"            # contains problem text: Claude Code may not read it
SFT_DIR = RAW_DIR / "sft"
MODELS_DIR = OUT_DIR / "models"
ANALYSIS_DIR = OUT_DIR / "analysis"
SUBMISSIONS_DIR = Path(os.environ.get("HW4_SUBMISSIONS_DIR", ROOT / "submissions"))
IMAGES_DIR = Path(os.environ.get("HW4_IMAGES_DIR", ROOT / "images"))  # figures for report.md (GitHub Pages)


def resolve(model: str) -> str:
    return MODELS.get(model, model)


def tag_of(model: str) -> str:
    if model in MODELS:
        return model
    return Path(model.rstrip("/")).name


def is_submission_model(model: str) -> bool:
    """True only for Gemma-3-4B / MamayLM and models fine-tuned from them."""
    path = resolve(model)
    if path == "stub":
        return True
    if path in (MODELS["gemma"], MODELS["mamay"]):
        return True
    cfg = Path(path) / "config.json"
    marker = Path(path) / "hw4_base_model.txt"
    if cfg.exists() and marker.exists():
        base = marker.read_text().strip()
        return base in (MODELS["gemma"], MODELS["mamay"]) and json.loads(cfg.read_text()).get("model_type", "").startswith("gemma3")
    return False


def ensure_dirs() -> None:
    for d in (PREDS_DIR, METRICS_DIR, RAW_DIR, SFT_DIR, MODELS_DIR, ANALYSIS_DIR, SUBMISSIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
