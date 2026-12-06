| method | miss_avg | img_miss | txt_miss | gap | complete | params_M | S_raw | S_seed | paired Δmiss_avg vs cmpt | diag (no budget) miss/complete |
|---|---|---|---|---|---|---|---|---|---|---|
| alt_deepsets | 18.02 | 18.9 | 17.15 | 1.75 | 33.55 | 0.003 | -61.40 | -44.21 |  |  |
| alt_frozen_attnprobe | 41.33 | 41.65 | 41 | 0.65 | 84 | 0.003186 | +0.99 | +6.89 |  |  |
| alt_frozen_probe | 36.2 | 37.3 | 35.1 | 2.2 | 84 | 0.002098 | -8.16 | -1.45 |  |  |
| alt_meanpool_lr | 11.77 | 11.9 | 11.65 | 0.25 | 15.5 | 0.002096 | -79.51 | -57.80 |  |  |
| better_longer_s0 | 45.17 | 51.1 | 39.25 | 11.85 | 86.1 | 0.00162 | +4.47 | +1.52 |  |  |
| better_moredata_s0 | 44.67 | 48.6 | 40.75 | 7.85 | 86.05 | 0.00162 | +5.03 | +4.87 |  |  |
| better_rank2 | 44.3 | 49.15 | 39.45 | 9.7 | 87 | 0.002644 | +4.16 | +2.86 |  |  |
| brute_fullft | 0 | 0 | 0 | 100 | 0 | 0.004 | -126.95 | -170.45 |  |  |
| brute_perscenario_lora | 0 | 0 | 0 | 100 | 0 | 0.004 | -126.95 | -170.45 |  |  |
| brute_rawlr | 0 | 0 | 0 | 100 | 0 | 0.004 | -126.95 | -170.45 |  |  |
| cmpt | 42.38 | 46.9 | 37.85 | 9.05 | 84.5 | 0.00162 | +0.00 | +0.00 |  |  |
| cmpt_no_align | 49.25 | 55.2 | 43.3 | 11.9 | 87.2 | 0.00162 | +11.83 | +7.31 |  |  |
| cmpt_no_align_s1 | 48.17 | 53.45 | 42.9 | 10.55 | 88 | 0.00162 | +10.86 | +7.54 |  |  |
| cmpt_no_align_s2 | 48.75 | 54 | 43.5 | 10.5 | 87.75 | 0.00162 | +11.72 | +8.25 |  |  |
| cmpt_s1 | 44.85 | 49.15 | 40.55 | 8.6 | 86.55 | 0.00162 | +5.27 | +4.52 |  |  |
| cmpt_s2 | 43.35 | 47.8 | 38.9 | 8.9 | 86.6 | 0.00162 | +2.68 | +2.27 |  |  |
| modality_dropout | 34.22 | 36.45 | 32 | 4.45 | 85.45 | 0.001556 | -11.80 | -5.92 |  |  |
| modality_dropout_s1 | 34.4 | 36.7 | 32.1 | 4.6 | 85.4 | 0.001556 | -11.62 | -5.89 |  |  |
| modality_dropout_s2 | 31.55 | 34.1 | 29 | 5.1 | 85.2 | 0.001556 | -16.78 | -10.32 |  |  |
| no_cmpt_baseline | 24.42 | 25.2 | 23.65 | 1.55 | 86 | 0.001556 | -29.58 | -17.76 |  |  |
| weaker_short | 28.03 | 36.95 | 19.1 | 17.85 | 48.8 | 0.00162 | -44.40 | -42.22 |  |  |

Reference seed SD (cmpt, cmpt_s1, cmpt_s2): missing_avg_accuracy=1.25, missing_avg_macro_f1=1.29, missing_min_accuracy=1.36, missing_direction_gap=0.229, image_missing_accuracy=1.13, text_missing_accuracy=1.36, trainable_params_M=0, complete_accuracy=1.2, complete_macro_f1=1.18
