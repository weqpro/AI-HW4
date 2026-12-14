# Paired comparisons on the same validation rows

| run | vs | delta_pp | ci95_pp | only_run_correct | only_vs_correct | mcnemar_p |
|---|---|---|---|---|---|---|
| mamay-sft-merged__pot_sc | gemma__pot_fs_sc | 4.3 | [2.3, 6.7] | 13 | 0 | 0.0002 |
| mamay-sft-merged__pot_sc_fb | gemma__pot_fs_sc | 4.3 | [2.3, 6.7] | 13 | 0 | 0.0002 |
| mamay-sft-merged__pot_fb | gemma__pot_fs_sc | 2.3 | [-0.3, 5.0] | 12 | 5 | 0.1435 |
| mamay-sft-merged__pot | gemma__pot_fs_sc | 2.0 | [-0.7, 4.7] | 12 | 6 | 0.2379 |
| mamay-sft-synth-merged__pot_sc | gemma__pot_fs_sc | 1.7 | [-1.0, 4.3] | 11 | 6 | 0.3323 |
| mamay-sft-synth-merged__pot_sc_fb | gemma__pot_fs_sc | 1.7 | [-1.0, 4.3] | 11 | 6 | 0.3323 |
| mamay-sft-synth-merged__pot | gemma__pot_fs_sc | 0.7 | [-2.0, 3.3] | 9 | 7 | 0.8036 |
| mamay-sft-synth-merged__pot_fb | gemma__pot_fs_sc | 0.7 | [-2.0, 3.3] | 9 | 7 | 0.8036 |
| gemma__pot_fs_sc_fb | gemma__pot_fs_sc | 0.0 | [0.0, 0.0] | 0 | 0 | 1.0 |
| gemma__pot_fs_fb | gemma__pot_fs_sc | -1.3 | [-3.3, 0.7] | 2 | 6 | 0.2891 |
| mamay__pot_fs_sc_fb | gemma__pot_fs_sc | -2.3 | [-5.0, 0.3] | 5 | 12 | 0.1435 |
