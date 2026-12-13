"""Text generation backends: vLLM on the GPU, a deterministic stub on CPU for tests."""
from __future__ import annotations

import json
from pathlib import Path

from .config import resolve


def _arch(model_path: str) -> tuple[str, list[str]]:
    cfg_file = Path(model_path) / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text())
    else:
        from huggingface_hub import hf_hub_download
        cfg = json.loads(Path(hf_hub_download(model_path, "config.json")).read_text())
    return cfg.get("model_type", ""), cfg.get("architectures", []) or []


class VLLMBackend:
    def __init__(self, model: str, max_model_len: int = 4096, gpu_memory_utilization: float = 0.88, seed: int = 0):
        from vllm import LLM
        path = resolve(model)
        model_type, archs = _arch(path)
        kwargs = dict(model=path, dtype="bfloat16", max_model_len=max_model_len, seed=seed,
                      gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True)
        if any("ConditionalGeneration" in a for a in archs):
            kwargs["limit_mm_per_prompt"] = {"image": 0}   # text only: frees vision-encoder memory
        self.is_qwen3 = model_type.startswith("qwen3")
        self.llm = LLM(**kwargs)

    def chat(self, conversations: list[list[dict]], n: int = 1, temperature: float = 0.0,
             max_tokens: int = 1024) -> list[list[str]]:
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                                max_tokens=max_tokens)
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if self.is_qwen3 else {}
        outputs = self.llm.chat(conversations, params, use_tqdm=True, **extra)
        return [[c.text for c in out.outputs] for out in outputs]


class StubBackend:
    """CPU stand-in that never looks at the problem. Exercises every code path."""

    def chat(self, conversations, n=1, temperature=0.0, max_tokens=1024):
        out = []
        for i, conv in enumerate(conversations):
            last = conv[-1]["content"]
            samples = []
            for j in range(n):
                if "```python" in last or "Python" in last:
                    body = "print(Fraction(1, 2))" if (i + j) % 3 else "print(round_half_up(Decimal('2.25'), 1))"
                    if (i + j) % 7 == 6:
                        body = "raise ValueError('boom')"
                    samples.append(f"# план\n```python\n{body}\n```")
                elif "Склади" in last:
                    samples.append("\n".join(f"Задача: тестова заглушка номер {i * 10 + k} {'ab' * (i + k)} {'xy' * j}" for k in range(3)))
                else:
                    samples.append(f"Крок 1.\nВідповідь: {5 + (i + j) % 2}")
            out.append(samples)
        return out


def make_backend(model: str, **kwargs):
    return StubBackend() if resolve(model) == "stub" else VLLMBackend(model, **kwargs)
