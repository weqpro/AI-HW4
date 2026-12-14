# Training data and runs

## teacher_stats

```json
{
  "teacher": "qwen4",
  "samples_per_problem": 4,
  "problems": 1076,
  "solved": 979,
  "yield": 0.9099,
  "examples_kept": 1791,
  "seconds": 920.0,
  "per_skill_yield": {
    "AVG": 0.738,
    "D-ADD": 0.744,
    "D-MUL10": 0.881,
    "D-SUB": 0.881,
    "EQ-ADD-SUB": 0.884,
    "EQ-MUL": 0.974,
    "F-MIXED": 0.792,
    "F-REDUCE": 0.846,
    "G-AREA": 0.545,
    "G-PERIM": 0.818,
    "G-VOL": 0.806,
    "MOTION": 0.951,
    "N-ADD-MULTI": 0.952,
    "N-DIV-MULTI": 1.0,
    "N-DIVREM": 1.0,
    "N-DIVTEST": 1.0,
    "N-GCD": 1.0,
    "N-LCM": 1.0,
    "N-MUL-MULTI": 0.976,
    "N-ORDER": 0.976,
    "N-POWER": 0.833,
    "N-ROUND": 0.714,
    "N-SUB-MULTI": 1.0,
    "P-PCT": 0.829,
    "U-LEN": 0.949,
    "U-MASS": 0.949,
    "U-TIME": 0.944,
    "WORD-1": 1.0,
    "WORD-2": 1.0
  }
}
```

## mamay-sft-smoke

```json
{
  "name": "mamay-sft-smoke",
  "base_model": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
  "data": [
    "teacher_pot.jsonl"
  ],
  "examples": 16,
  "sources": {
    "teacher": 16,
    "synthetic": 0
  },
  "lora": {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_regex": ".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    "target_modules": 238
  },
  "epochs": 1.0,
  "lr": 0.0002,
  "batch": 4,
  "grad_accum": 4,
  "max_len": 1536,
  "seed": 42,
  "precision": "bf16",
  "minutes": 0.3,
  "loss_first": [],
  "loss_last": []
}
```

## mamay-sft

```json
{
  "name": "mamay-sft",
  "base_model": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
  "data": [
    "teacher_pot.jsonl"
  ],
  "examples": 1791,
  "sources": {
    "teacher": 1791,
    "synthetic": 0
  },
  "lora": {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_regex": ".*language_model.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    "target_modules": 238
  },
  "epochs": 2.0,
  "lr": 0.0002,
  "batch": 4,
  "grad_accum": 4,
  "max_len": 1536,
  "seed": 42,
  "precision": "bf16",
  "minutes": 30.8,
  "loss_first": [
    0.5964431285858154
  ],
  "loss_last": [
    0.18530954122543336
  ]
}
```
