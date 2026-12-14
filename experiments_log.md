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
| 12-14 01:55 | gemma__plan | 0.890 | [0.850, 0.923] | +0.030 [-0.013, 0.077] | 0.233 | Q4; highest val acc, n.s. vs mamay__cot |
| 12-14 01:55 | gemma__cot | 0.817 | [0.773, 0.860] | -0.043 [-0.097, 0.010] | 0.136 | Q4 |
| 12-14 01:55 | gemma__pot_fb | 0.817 | [0.773, 0.860] | -0.043 [-0.097, 0.010] | 0.148 | Q4; fallback recovers 41 no-answer rows |
| 12-14 01:55 | gemma__pot_sc_fb | 0.810 | [0.767, 0.857] | -0.050 [-0.103, 0.003] | 0.091 | Q4 |
| 12-14 01:55 | gemma__pot_sc | 0.803 | [0.760, 0.850] | -0.057 [-0.113, 0.000] | 0.057 | Q4; 2 no-answer |
| 12-14 01:55 | gemma__fewshot | 0.797 | [0.753, 0.840] | -0.063 [-0.120, -0.007] | 0.032 | Q4 |
| 12-14 01:55 | gemma__pot | 0.703 | [0.650, 0.753] | -0.157 [-0.220, -0.093] | <0.001 | Q4; 41 rows no answer (code errors) |
| 12-14 01:55 | gemma__direct | 0.630 | [0.577, 0.683] | -0.230 [-0.287, -0.170] | <0.001 | Q4 |
| 12-14 02:10 | teacher qwen4 n=4 (dev) | yield 0.910 | | | | Q5; 1791 verified programs; not a test-eligible model |
| 12-14 02:45 | mamay-sft (LoRA train) | train loss 0.596 -> 0.185 | | | | Q6; 2 epochs, 31 min on L4 |
| 12-14 02:51 | mamay-sft-merged__pot_sc | 0.993 | [0.983, 1.000] | +0.103 [0.070, 0.137] | <0.001 | Q7; new best; +0.150 vs base pot_sc (p<0.001); _fb identical |
| 12-14 02:51 | mamay-sft-merged__pot_fb | 0.973 | [0.953, 0.990] | +0.083 [0.043, 0.123] | <0.001 | Q7 |
| 12-14 02:51 | mamay-sft-merged__pot | 0.970 | [0.950, 0.987] | +0.080 [0.040, 0.120] | <0.001 | Q7; 1 no-answer |
| 12-14 03:20 | mamay-sft-merged pot, pot_sc (test) | test, not scored | | | | Q8; 4 submission files, all pass check; final_1 vs final_2 differ on 145/3561 rows |
| 12-14 04:12 | gemma__pot_fs_sc | 0.950 | [0.927, 0.973] | -0.043 [-0.067, -0.023] | <0.001 | Q10; best base run; +0.060 vs gemma__plan (p=0.006); _fb identical |
| 12-14 04:12 | gemma__pot_fs_fb | 0.937 | [0.910, 0.963] | -0.057 [-0.083, -0.033] | <0.001 | Q10 |
| 12-14 04:12 | gemma__pot_fs | 0.927 | [0.897, 0.953] | -0.067 [-0.097, -0.040] | <0.001 | Q10; 3 no-answer |
| 12-14 04:12 | mamay__pot_fs_sc | 0.927 | [0.897, 0.953] | -0.067 [-0.097, -0.040] | <0.001 | Q10; +0.083 vs mamay__pot_sc (p=0.002); _fb identical |
| 12-14 04:12 | mamay__pot_fs_fb | 0.910 | [0.877, 0.940] | -0.083 [-0.113, -0.053] | <0.001 | Q10 |
| 12-14 04:12 | mamay__pot_fs | 0.903 | [0.870, 0.937] | -0.090 [-0.127, -0.060] | <0.001 | Q10; 4 no-answer |
| 12-14 04:20 | synth qwen4 per-skill 40 | 278 kept / 1160 target | | | | Q11; decontamination filter (Jaccard 0.5 vs val/lockbox/test) removes most templated-skill candidates; weak skills barely covered |
| 12-14 05:05 | mamay-sft-synth-merged__pot_sc | 0.967 | [0.947, 0.987] | -0.027 [-0.047, -0.010] | 0.022 | Q12; worse than Q7 SFT (same strategy); _fb identical |
| 12-14 05:05 | mamay-sft-synth-merged__pot | 0.957 | [0.933, 0.977] | -0.037 vs best; -0.013 [-0.040, 0.010] vs Q7 pot | 0.455 (vs Q7 pot) | Q12; _fb identical; 0 no-answer |


## Submissions
- `submissions/final_1.csv`: mamay-sft-merged__pot_sc, val 0.993 [0.983, 1.000] (first choice)
- `submissions/final_2.csv`: mamay-sft-merged__pot_fb, val 0.973 [0.953, 0.990] (second choice)
- pot_sc vs pot_fb on val: -0.020, 95% CI [-0.040, -0.003], p=0.070
