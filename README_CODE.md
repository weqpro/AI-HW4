# Ukrainian School Math with Small LLMs (HW4, UCU AI 2026)

Make Gemma-3-4B-it / MamayLM-Gemma-3-4B solve grade-5 Ukrainian math word problems.
The report is `report.md` at the repo root (published with GitHub Pages); its figures are in `images/`.
This README covers the code and how to rerun it.

## What is in the repo

| Path | Purpose |
|---|---|
| `src/hw4eval/` | Referee: canonical answer format, fixed splits, scorer with 95% CI and paired test, submission checker |
| `src/hw4/prompts.py` | Ukrainian prompts: direct, chain-of-thought, plan-then-solve, few-shot (same skill), program-of-thought (tool use), program-of-thought with teacher examples |
| `src/hw4/run_prompting.py` | vLLM inference for any model x strategy set; self-consistency (`_sc`) and code-failure fallback (`_fb`) |
| `src/hw4/sandbox.py` | Runs model-written Python with time/memory limits; exact `Fraction`/`Decimal`; school rounding |
| `src/hw4/teacher.py` | Qwen3-4B teacher programs on the dev split, kept only when the executed answer equals the gold answer |
| `src/hw4/synth.py` | Synthetic problems from Qwen3-4B, labels by answer agreement, near-duplicates of eval problems removed |
| `src/hw4/train_lora.py`, `merge.py` | LoRA SFT (assistant-turn loss), merge for vLLM |
| `src/hw4/grpo.py` | GRPO with a verifiable reward (written, not run) |
| `src/hw4/publish_hf.py` | Hugging Face upload with model card |
| `src/hw4/analyze.py` | Results tables in `outputs/analysis/`, figures in `outputs/analysis/` and `images/` |
| `experiments_log.md` | Every run, including failed ones |
| `notebooks/reproduce.ipynb` | One notebook that reruns the core pipeline on Colab |

## Reproduce (Colab GPU; the logged runs used an L4, about 2 h for the core pipeline)

```bash
pip install -r requirements.txt && pip install -U kaggle
huggingface-cli login                     # accept the Gemma license on huggingface.co first
# Kaggle auth: in Colab, put your API token (KGAT_...) or kaggle.json content in a secret named "kaggle";
# notebooks/reproduce.ipynb turns it into ~/.kaggle credentials. Elsewhere: export KAGGLE_API_TOKEN=...
kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data && unzip -o data/*.zip -d data
python -m src.hw4eval.splits              # already committed in splits/; skip if present
python -m pytest -q tests                 # CPU tests incl. a stub end-to-end run

# 1. Prompting baselines on the validation split (code strategies also write a _fb variant)
python -m src.hw4.run_prompting --model mamay --strategies direct,cot,plan,fewshot,pot,pot_sc,pot_fs,pot_fs_sc
python -m src.hw4.run_prompting --model gemma --strategies direct,cot,plan,fewshot,pot,pot_sc,pot_fs,pot_fs_sc

# 2. Teacher programs (Qwen3-4B, dev split only) and LoRA SFT of MamayLM
python -m src.hw4.teacher --teacher qwen4 --n 4
python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl --name mamay-sft --batch 4 --grad-accum 4
python -m src.hw4.merge --name mamay-sft
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --tag mamay-sft-merged --strategies pot,pot_sc

# 3. Test predictions and the two final submissions
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --tag mamay-sft-merged --strategies pot,pot_sc --split test
cp submissions/mamay-sft-merged__pot_sc.csv submissions/final_1.csv
cp submissions/mamay-sft-merged__pot_fb.csv submissions/final_2.csv

# 4. Tables and figures
python -m src.hw4.analyze
```

Optional (bonus experiment, made validation accuracy worse): synthetic problems added to the SFT data.

```bash
python -m src.hw4.synth --teacher qwen4 --per-skill 40
python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl synth_pot.jsonl --name mamay-sft-synth --batch 4 --grad-accum 4
python -m src.hw4.merge --name mamay-sft-synth
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-synth-merged --tag mamay-sft-synth-merged --strategies pot,pot_sc
```

## Results

Validation accuracy on the fixed 300-row split from train.csv (95% bootstrap CI). Full tables are in
`outputs/analysis/` and every run is in `experiments_log.md`.

| Run | Model | Val accuracy, % |
|---|---|---|
| `mamay__cot` | MamayLM, chain-of-thought | 86.0 [82.0–90.0] |
| `gemma__plan` | Gemma, plan-then-solve | 89.0 [85.0–92.3] |
| `mamay__pot_fs_sc` | MamayLM, program + teacher examples + self-consistency | 92.7 [89.7–95.3] |
| `gemma__pot_fs_sc` | Gemma, program + teacher examples + self-consistency (best prompting) | 95.0 [92.7–97.3] |
| `mamay-sft-merged__pot` | MamayLM + LoRA SFT, program, greedy | 97.0 [95.0–98.7] |
| `mamay-sft-merged__pot_sc` | MamayLM + LoRA SFT, program + self-consistency | **99.3 [98.3–100.0]** |
| `mamay-sft-synth-merged__pot_sc` | MamayLM + LoRA SFT on teacher + synthetic data | 96.7 [94.7–98.7] |

Final submissions:
- `submissions/final_1.csv`: `mamay-sft-merged__pot_sc` (val 99.3%)
- `submissions/final_2.csv`: `mamay-sft-merged__pot_fb` (val 97.3%)

Fine-tuned model (LoRA adapter + model card): https://huggingface.co/weqpro/ai-hw4

## Rules compliance

- Test answers come only from Gemma-3-4B-it / MamayLM-4B or LoRA fine-tunes of MamayLM (`run_prompting` refuses other models on test).
- The model solves each problem; the code only runs the Python the model wrote and reformats numbers.
- Qwen3 (open) is used only as a teacher for training data. No proprietary model labeled, generated or solved data.
- All comparisons use one fixed 300-row validation split from train.csv; training uses only the remaining dev rows and synthetic data.

## Citations

- vLLM (Kwon et al., 2023); PEFT / LoRA (Hu et al., 2021); TRL (von Werra et al.); Hugging Face Transformers.
- Program-of-thought (Chen et al., 2022); PAL (Gao et al., 2022); self-consistency (Wang et al., 2022);
  plan-and-solve prompting (Wang et al., 2023); GRPO (Shao et al., 2024, DeepSeekMath).
- Models: google/gemma-3-4b-it, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0, Qwen/Qwen3-4B (teacher programs and synthetic problems).
- Pipeline code was written with the help of an AI coding assistant (allowed for code by the course rules); the report was written by the author.
