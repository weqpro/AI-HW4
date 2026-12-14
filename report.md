---
title: "Homework 4: Ukrainian School Math with Small LLMs"
author: Konovalenko Stanislav
course: Artificial Intelligence · UCU
date: 2026-12-14
---

## Summary

The task was to make a 4B model solve grade-5 Ukrainian math word problems, where the answer is a single number that has to match exactly. Without any training, my best result was 95.0% on validation: Gemma-3-4B-it writes a Python program, sees three checked example programs in the prompt, and I take a majority vote over six samples. Fine-tuning MamayLM-Gemma-3-4B with LoRA on programs written by a Qwen3-4B teacher raised this to 99.3%, which is 4.3 points better (p = 0.0002). Adding synthetic problems to the training data made the model worse.

## Methodology

I split `train.csv` once (seed 42) into 300 validation rows, 150 lockbox rows that are never scored, and 1,076 dev rows. All comparisons use the validation split. Training data and prompt examples come only from dev. An answer is correct if it equals the gold answer after both are normalised (integer, decimal, or irreducible fraction). I report accuracy with a 95% bootstrap confidence interval and compare runs with McNemar's test on the same rows.

| Strategy | What the model does |
|---|---|
| `direct` | gives only the answer |
| `cot` | reasons step by step, then writes `Відповідь: <число>` |
| `plan` | writes a short plan, then solves and checks |
| `fewshot` | `cot` with 3 solved dev problems of the same skill |
| `pot` | writes a Python program, which I run in a sandbox with `Fraction`, `Decimal` and school rounding |
| `pot_fs` | `pot` with 3 checked teacher programs of the same skill |

The suffix `_sc` means 6 samples at temperature 0.7 with a majority vote. `_fb` means a chain-of-thought answer is used when the program crashes. The model always solves the problem itself; my code only runs its program and formats the number.

For the teacher data, Qwen3-4B wrote 4 programs for each dev problem, and I kept a program only if running it gave the gold answer. This left 1,791 programs covering 979 of the 1,076 problems. I then trained a LoRA adapter (rank 16, 2 epochs, learning rate 2e-4) on MamayLM for 31 minutes on one L4, and merged it into the model for inference with vLLM.

## Experiments and results

Direct answers gave 63.0% for Gemma and 70.0% for MamayLM. Reasoning helped: chain-of-thought gave MamayLM 86.0%, and plan-then-solve gave Gemma 89.0%. Writing code without examples was worse (70.3% and 63.0%), mostly because many programs crashed.

Adding three teacher programs to the prompt fixed most of the crashes. With voting, Gemma reached 95.0% (95% CI 92.7 to 97.3) and MamayLM reached 92.7%. Both gains were significant: p = 0.006 for Gemma against plan-then-solve, and p = 0.002 for MamayLM against code with voting but no examples.

The fine-tuned MamayLM scored 97.0% with one greedy sample and 99.3% (95% CI 98.3 to 100.0) with voting. Compared with the best prompting run, it was right on 13 rows that Gemma got wrong and wrong on none that Gemma got right.

The mistakes left without fine-tuning were mostly in multi-step skills: volume (4 of 8 wrong), reducing fractions, mass units and equations. The fine-tuned model made only 2 mistakes, one in mass units and one in fractions. With only 300 validation rows, differences of 1 or 2 points between the top runs are within noise.

## Failed attempts

- Code without examples did not work well. Both models wrote programs that crashed or gave wrong answers. The fallback only fixed the crashed rows (Gemma 81.7%, MamayLM 67.0%).
- Few-shot chain-of-thought lowered MamayLM from 86.0% to 72.3%. I don't know the exact reason.
- Synthetic problems did not help. After removing anything too similar to the evaluation problems and keeping only problems where the teacher's answers agreed, just 278 problems were left, and almost none of them were in the weak skills. Training on them together with the teacher data gave 96.7%, worse than without them (p = 0.02).
- For GRPO, I wrote the script but did not run it, because at 99.3% any gain would be too small to measure on 300 rows.

## Final model and how to run it

| Submission | Run | Validation accuracy |
|---|---|---|
| `final_1.csv` | MamayLM + LoRA, `pot_sc` (6 samples, majority vote) | 99.3% |
| `final_2.csv` | MamayLM + LoRA, `pot_fb` (1 sample, fallback) | 97.3% |

Every one of the 3,561 test problems got an answer. The LoRA adapter is on Hugging Face: [huggingface.co/weqpro/ai-hw4](https://huggingface.co/weqpro/ai-hw4). To reproduce the results, run `notebooks/reproduce.ipynb` on Colab, or run:

```bash
python -m src.hw4.teacher --teacher qwen4 --n 4
python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl --name mamay-sft --batch 4 --grad-accum 4
python -m src.hw4.merge --name mamay-sft
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --tag mamay-sft-merged \
       --strategies pot,pot_sc --split test
```

Test answers come only from MamayLM and Gemma. Qwen3-4B was used only to create training data. The code and a first draft of this report were written with an AI assistant; I reviewed and edited the text.

---

## Appendix

### A. Validation accuracy by strategy and model (%, with 95% CI)

| strategy | Gemma | MamayLM | MamayLM + SFT | MamayLM + SFT (with synthetic) |
|---|---|---|---|---|
| direct | 63.0 (57.7-68.3) | 70.0 (65.0-75.0) | - | - |
| cot | 81.7 (77.3-86.0) | 86.0 (82.0-90.0) | - | - |
| plan | 89.0 (85.0-92.3) | 82.7 (78.3-87.0) | - | - |
| fewshot | 79.7 (75.3-84.0) | 72.3 (67.3-77.0) | - | - |
| pot | 70.3 (65.0-75.3) | 63.0 (57.3-68.7) | 97.0 (95.0-98.7) | 95.7 (93.3-97.7) |
| pot_fb | 81.7 (77.3-86.0) | 67.0 (61.3-72.3) | 97.3 (95.3-99.0) | 95.7 (93.3-97.7) |
| pot_sc | 80.3 (76.0-85.0) | 84.3 (80.0-88.3) | **99.3 (98.3-100.0)** | 96.7 (94.7-98.7) |
| pot_sc_fb | 81.0 (76.7-85.7) | 84.3 (80.0-88.3) | 99.3 (98.3-100.0) | 96.7 (94.7-98.7) |
| pot_fs | 92.7 (89.7-95.3) | 90.3 (87.0-93.7) | - | - |
| pot_fs_fb | 93.7 (91.0-96.3) | 91.0 (87.7-94.0) | - | - |
| pot_fs_sc | 95.0 (92.7-97.3) | 92.7 (89.7-95.3) | - | - |
| pot_fs_sc_fb | 95.0 (92.7-97.3) | 92.7 (89.7-95.3) | - | - |

![Validation accuracy by strategy and model](images/results.png)

### B. Per-skill accuracy of the strongest runs (%)

Only skills where at least one run scored below 100% are shown.

| skill | n | Gemma pot_fs_sc | MamayLM pot_fs_sc | MamayLM + SFT pot_sc | + synthetic pot_sc |
|---|---|---|---|---|---|
| G-VOL | 8 | 50.0 | 50.0 | 100.0 | 75.0 |
| G-AREA | 3 | 66.7 | 33.3 | 100.0 | 100.0 |
| F-REDUCE | 11 | 72.7 | 72.7 | 90.9 | 63.6 |
| U-MASS | 11 | 81.8 | 100.0 | 90.9 | 100.0 |
| EQ-MUL | 11 | 81.8 | 100.0 | 100.0 | 100.0 |
| D-ADD | 11 | 90.9 | 100.0 | 100.0 | 100.0 |
| P-PCT | 12 | 91.7 | 83.3 | 100.0 | 100.0 |
| N-MUL-MULTI | 12 | 91.7 | 66.7 | 100.0 | 100.0 |
| AVG | 12 | 100.0 | 91.7 | 100.0 | 83.3 |
| G-PERIM | 3 | 100.0 | 66.7 | 100.0 | 66.7 |
| EQ-ADD-SUB | 11 | 100.0 | 100.0 | 100.0 | 90.9 |
| U-TIME | 10 | 100.0 | 90.0 | 100.0 | 100.0 |
| N-GCD | 10 | 100.0 | 90.0 | 100.0 | 100.0 |
| MOTION | 12 | 100.0 | 91.7 | 100.0 | 100.0 |
| N-ADD-MULTI | 12 | 100.0 | 91.7 | 100.0 | 100.0 |
| D-MUL10 | 12 | 100.0 | 91.7 | 100.0 | 100.0 |

![Per-skill accuracy](images/per_skill.png)

### C. Errors and training

![Where the errors come from](images/errors.png)

![Training curves](images/training_curves.png)
