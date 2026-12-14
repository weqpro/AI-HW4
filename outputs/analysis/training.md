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

## synth_stats

```json
{
  "teacher": "qwen4",
  "generation_calls": 232,
  "candidates": 445,
  "dropped_near_duplicates": 709,
  "kept_after_agreement": 278,
  "agreement_rule": ">=3/4",
  "seconds": 400.7,
  "per_skill_kept": {
    "AVG": 8,
    "D-ADD": 1,
    "D-MUL10": 18,
    "D-SUB": 12,
    "EQ-ADD-SUB": 5,
    "F-REDUCE": 1,
    "G-AREA": 2,
    "G-PERIM": 1,
    "G-VOL": 3,
    "MOTION": 8,
    "N-ADD-MULTI": 18,
    "N-DIV-MULTI": 23,
    "N-DIVREM": 9,
    "N-DIVTEST": 39,
    "N-GCD": 4,
    "N-LCM": 2,
    "N-MUL-MULTI": 6,
    "N-ORDER": 4,
    "N-POWER": 1,
    "N-SUB-MULTI": 26,
    "P-PCT": 9,
    "U-LEN": 2,
    "U-MASS": 4,
    "U-TIME": 5,
    "WORD-1": 31,
    "WORD-2": 36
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

## mamay-sft-synth-smoke

```json
{
  "name": "mamay-sft-synth-smoke",
  "base_model": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
  "data": [
    "teacher_pot.jsonl",
    "synth_pot.jsonl"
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
  "minutes": 0.2,
  "loss_first": [],
  "loss_last": []
}
```

## mamay-sft-synth

```json
{
  "name": "mamay-sft-synth",
  "base_model": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
  "data": [
    "teacher_pot.jsonl",
    "synth_pot.jsonl"
  ],
  "examples": 2069,
  "sources": {
    "teacher": 1791,
    "synthetic": 278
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
  "minutes": 35.6,
  "loss_first": [
    0.5737134456634522
  ],
  "loss_last": [
    0.19129263162612914
  ]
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
