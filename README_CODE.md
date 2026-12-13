# Ukrainian School Math with Small LLMs (HW4, UCU AI 2026)

Make Gemma-3-4B-it / MamayLM-Gemma-3-4B solve grade-5 Ukrainian math word problems.
The report is in `report/` (published with GitHub Pages). This README covers the code and how to rerun it.

## What is in the repo

| Path | Purpose |
|---|---|
| `src/hw4eval/` | Referee: canonical answer format, fixed splits, scorer with 95% CI and paired test, submission checker |
| `src/hw4/prompts.py` | Ukrainian prompts: direct, chain-of-thought, plan-then-solve, few-shot (same skill), program-of-thought (tool use), program-of-thought with teacher examples |
| `src/hw4/run_prompting.py` | vLLM inference for any model x strategy set; self-consistency (`_sc`) and code-failure fallback (`_fb`) |
| `src/hw4/sandbox.py` | Runs model-written Python with time/memory limits; exact `Fraction`/`Decimal`; school rounding |
| `src/hw4/teacher.py` | Qwen3 teacher programs on the dev split, kept only when the executed answer equals the gold answer |
| `src/hw4/synth.py` | Synthetic problems from Qwen3, labels by answer agreement, near-duplicates of eval problems removed |
| `src/hw4/train_lora.py`, `merge.py` | LoRA SFT (assistant-turn loss), merge for vLLM |
| `src/hw4/grpo.py` | GRPO with a verifiable reward (optional bonus) |
| `src/hw4/publish_hf.py` | Hugging Face upload with model card |
| `src/hw4/analyze.py` | Results tables and figures in `outputs/analysis/` |
| `experiments.md` | Every run, including failed ones |
| `notebooks/reproduce.ipynb` | One notebook that reruns the final pipeline on a Colab A100 |

## Reproduce (Colab A100, about 1.5 h for the core pipeline)

```bash
pip install -r requirements.txt && pip install -U kaggle
huggingface-cli login                     # accept the Gemma license on huggingface.co first
# Kaggle auth: in Colab, put your API token (KGAT_...) or kaggle.json content in a secret named "kaggle";
# notebooks/reproduce.ipynb turns it into ~/.kaggle credentials. Elsewhere: export KAGGLE_API_TOKEN=...
kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data && unzip -o data/*.zip -d data
python -m src.hw4eval.splits              # already committed in splits/; skip if present
python -m pytest -q tests                 # CPU tests incl. a stub end-to-end run

python -m src.hw4.run_prompting --model mamay --strategies direct,cot,plan,fewshot,pot,pot_sc
python -m src.hw4.run_prompting --model gemma --strategies direct,cot,plan,fewshot,pot,pot_sc
python -m src.hw4.teacher --teacher qwen8 --n 4
python -m src.hw4.train_lora --base mamay --data teacher_pot.jsonl --name mamay-sft
python -m src.hw4.merge --name mamay-sft
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --tag mamay-sft-merged --strategies pot,pot_sc
python -m src.hw4.run_prompting --model outputs/models/mamay-sft-merged --tag mamay-sft-merged --strategies pot_sc --split test
python -m src.hw4.analyze
```

## Results

<!-- Filled from outputs/analysis/*.md by /finalize-repo: validation table, paired comparisons,
final submission files and their val accuracy, Hugging Face link. -->

## Rules compliance

- Test answers come only from Gemma-3-4B-it / MamayLM-4B or LoRA fine-tunes of MamayLM (`run_prompting` refuses other models on test).
- The model solves each problem; the code only runs the Python the model wrote and reformats numbers.
- Qwen3 (open) is used only as a teacher for training data. No proprietary model labeled, generated or solved data.
- All comparisons use one fixed 300-row validation split from train.csv; training uses only the remaining dev rows and synthetic data.

## Citations

- vLLM (Kwon et al., 2023); PEFT / LoRA (Hu et al., 2021); TRL (von Werra et al.); Hugging Face Transformers.
- Program-of-thought (Chen et al., 2022); PAL (Gao et al., 2022); self-consistency (Wang et al., 2022);
  plan-and-solve prompting (Wang et al., 2023); GRPO (Shao et al., 2024, DeepSeekMath).
- Models: google/gemma-3-4b-it, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0, Qwen/Qwen3-8B (teacher).
- Pipeline code was written with the help of an AI coding assistant (allowed for code by the course rules); the report was written by the author.
