| method | miss_avg | img_miss | txt_miss | gap | complete | params_M | S_raw | S_seed | paired Δmiss_avg vs cmpt | diag (no budget) miss/complete |
|---|---|---|---|---|---|---|---|---|---|---|
| alt_deepsets | 21.95 | 22.25 | 21.65 | 0.6 | 34.85 | 0.003 | -84.29 | -93.72 |  |  |
| alt_frozen_attnprobe | 49.92 | 56.45 | 43.4 | 13.05 | 81.8 | 0.003186 | -20.45 | -16.49 |  |  |
| alt_frozen_probe | 41.62 | 47.75 | 35.5 | 12.25 | 81.8 | 0.002098 | -34.11 | -26.28 |  |  |
| alt_meanpool_lr | 14.2 | 14 | 14.4 | 0.4 | 17.25 | 0.002096 | -105.13 | -119.37 |  |  |
| better_longer_s0 | 61.2 | 66.6 | 55.8 | 10.8 | 85.1 | 0.00162 | +0.79 | -0.21 |  |  |
| better_moredata_s0 | 61.3 | 66.75 | 55.85 | 10.9 | 86.1 | 0.00162 | +1.36 | +0.84 |  |  |
| better_rank2 | 61.15 | 66.35 | 55.95 | 10.4 | 85.6 | 0.002644 | +1.07 | +0.19 |  |  |
| brute_fullft | 0 | 0 | 0 | 100 | 0 | 0.004 | -157.52 | -159.76 |  |  |
| brute_perscenario_lora | 0 | 0 | 0 | 100 | 0 | 0.004 | -157.52 | -159.76 |  |  |
| brute_rawlr | 0 | 0 | 0 | 100 | 0 | 0.004 | -157.52 | -159.76 |  |  |
| cmpt | 60.6 | 66.3 | 54.9 | 11.4 | 86.05 | 0.00162 | +0.00 | +0.00 |  |  |
| cmpt_no_align | 64.33 | 69.75 | 58.9 | 10.85 | 86.3 | 0.00162 | +6.54 | +4.57 |  |  |
| cmpt_no_align_s1 | 64.72 | 69.45 | 60 | 9.45 | 86.7 | 0.00162 | +7.89 | +5.37 |  |  |
| cmpt_no_align_s2 | 64.7 | 70.05 | 59.35 | 10.7 | 86.9 | 0.00162 | +7.50 | +5.58 |  |  |
| cmpt_s1 | 60.73 | 65.45 | 56 | 9.45 | 85.65 | 0.00162 | +0.69 | -0.31 |  |  |
| cmpt_s2 | 57.9 | 65.3 | 50.5 | 14.8 | 85.1 | 0.00162 | -6.15 | -3.95 |  |  |
| modality_dropout | 49.12 | 55.1 | 43.15 | 11.95 | 83.25 | 0.001556 | -20.78 | -16.12 |  |  |
| modality_dropout_s1 | 47.48 | 54.7 | 40.25 | 14.45 | 82.35 | 0.001556 | -24.94 | -18.89 |  |  |
| modality_dropout_s2 | 47.32 | 53.85 | 40.8 | 13.05 | 82.55 | 0.001556 | -24.44 | -18.83 |  |  |
| no_cmpt_baseline | 27.05 | 27.25 | 26.85 | 0.4 | 83.5 | 0.001556 | -56.73 | -44.18 |  |  |
| weaker_short | 48.8 | 61.8 | 35.8 | 26 | 82.8 | 0.00162 | -26.73 | -16.65 |  |  |

Reference seed SD (cmpt, cmpt_s1, cmpt_s2): missing_avg_accuracy=1.6, missing_avg_macro_f1=1.56, missing_min_accuracy=2.91, missing_direction_gap=2.71, image_missing_accuracy=0.539, text_missing_accuracy=2.91, trainable_params_M=0, complete_accuracy=0.477, complete_macro_f1=0.492
