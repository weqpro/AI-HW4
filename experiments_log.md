## Log
One row per run, including failures. Delta and p are from `--compare` against the best run so far.

| Time | Run | Val acc | 95% CI | Delta vs best | p | Note |
|---|---|---|---|---|---|---|
| 12-14 01:27 | mamay__cot__lim20, mamay__pot__lim20 | smoke (not scored) | | | | Q2: pipeline works on L4; pot 1/20 code error |
| 12-14 01:45 | mamay__cot | 0.860 | [0.820, 0.900] | (baseline, best) | | Q3 |
| 12-14 01:45 | mamay__plan | 0.827 | [0.783, 0.870] | -0.033 [-0.083, 0.013] | 0.229 | Q3; n.s. |
| 12-14 01:45 | mamay__pot_sc | 0.843 | [0.800, 0.883] | -0.017 [-0.070, 0.037] | 0.620 | Q3; n.s.; _fb identical |
| 12-14 01:45 | mamay__fewshot | 0.723 | [0.673, 0.770] | -0.137 [-0.200, -0.073] | <0.001 | Q3 |
| 12-14 01:45 | mamay__direct | 0.700 | [0.650, 0.750] | -0.160 [-0.217, -0.100] | <0.001 | Q3 |
| 12-14 01:45 | mamay__pot_fb | 0.670 | [0.613, 0.723] | -0.190 [-0.253, -0.123] | <0.001 | Q3; CoT fallback fixes the 14 no-answer rows |
| 12-14 01:45 | mamay__pot | 0.630 | [0.573, 0.687] | -0.230 [-0.300, -0.160] | <0.001 | Q3; 14 rows no answer (code errors) |

