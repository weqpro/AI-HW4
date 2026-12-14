# Validation accuracy (%; 95% bootstrap CI), 300 fixed rows

| strategy | gemma | mamay | mamay-sft-merged |
|---|---|---|---|
| cot | 81.7 [77.3–86.0] | 86.0 [82.0–90.0] | – |
| direct | 63.0 [57.7–68.3] | 70.0 [65.0–75.0] | – |
| fewshot | 79.7 [75.3–84.0] | 72.3 [67.3–77.0] | – |
| plan | 89.0 [85.0–92.3] | 82.7 [78.3–87.0] | – |
| pot | 70.3 [65.0–75.3] | 63.0 [57.3–68.7] | 97.0 [95.0–98.7] |
| pot_fb | 81.7 [77.3–86.0] | 67.0 [61.3–72.3] | 97.3 [95.3–99.0] |
| pot_sc | 80.3 [76.0–85.0] | 84.3 [80.0–88.3] | 99.3 [98.3–100.0] |
| pot_sc_fb | 81.0 [76.7–85.7] | 84.3 [80.0–88.3] | 99.3 [98.3–100.0] |

## All runs

| run | kind | accuracy | format_only | typical_wrong | no_answer | other_wrong | samples | seconds |
|---|---|---|---|---|---|---|---|---|
| gemma__plan | base | 89.0 [85.0–92.3] | 1 | 0 | 0 | 32 | 1 | 71.8 |
| gemma__cot | base | 81.7 [77.3–86.0] | 1 | 0 | 0 | 54 | 1 | 63.0 |
| gemma__pot_fb | base | 81.7 [77.3–86.0] | 0 | 0 | 0 | 55 | 1 | 75.7 |
| gemma__pot_sc_fb | base | 81.0 [76.7–85.7] | 0 | 0 | 0 | 57 | 6 | 278.6 |
| gemma__pot_sc | base | 80.3 [76.0–85.0] | 0 | 0 | 2 | 57 | 6 | 278.6 |
| gemma__fewshot | base | 79.7 [75.3–84.0] | 0 | 0 | 0 | 61 | 1 | 108.9 |
| gemma__pot | base | 70.3 [65.0–75.3] | 0 | 0 | 41 | 48 | 1 | 75.7 |
| gemma__direct | base | 63.0 [57.7–68.3] | 1 | 0 | 0 | 110 | 1 | 9.2 |
| mamay__cot | base | 86.0 [82.0–90.0] | 1 | 0 | 0 | 41 | 1 | 48.9 |
| mamay__pot_sc | base | 84.3 [80.0–88.3] | 1 | 0 | 0 | 46 | 6 | 234.9 |
| mamay__pot_sc_fb | base | 84.3 [80.0–88.3] | 1 | 0 | 0 | 46 | 6 | 234.9 |
| mamay__plan | base | 82.7 [78.3–87.0] | 1 | 0 | 0 | 51 | 1 | 66.0 |
| mamay__fewshot | base | 72.3 [67.3–77.0] | 0 | 0 | 0 | 83 | 1 | 105.9 |
| mamay__direct | base | 70.0 [65.0–75.0] | 1 | 0 | 0 | 89 | 1 | 8.5 |
| mamay__pot_fb | base | 67.0 [61.3–72.3] | 0 | 0 | 0 | 99 | 1 | 55.7 |
| mamay__pot | base | 63.0 [57.3–68.7] | 0 | 0 | 14 | 97 | 1 | 55.7 |
| mamay-sft-merged__pot_sc | fine-tuned | 99.3 [98.3–100.0] | 0 | 0 | 0 | 2 | 6 | 2726.6 |
| mamay-sft-merged__pot_sc_fb | fine-tuned | 99.3 [98.3–100.0] | 0 | 0 | 0 | 2 | 6 | 2726.6 |
| mamay-sft-merged__pot_fb | fine-tuned | 97.3 [95.3–99.0] | 0 | 0 | 0 | 8 | 1 | 692.7 |
| mamay-sft-merged__pot | fine-tuned | 97.0 [95.0–98.7] | 0 | 0 | 1 | 8 | 1 | 692.7 |
