| run | method | miss_avg | img_miss | txt_miss | gap | complete | params_M | S_raw | S_seed | exit | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gym reference | cmpt | 77.48 | 76.86 | 78.1 | 1.24 | 98.14 | 0.001616 | 0 | 0 | 0 | |
| reference_control | cmpt | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | 0.001616 | -2.038 | -2.178 | 0 |  |
| reference_control | cmpt_lam01 | 75.95 | 75.21 | 76.68 | 1.471 | 98.32 | 0.001616 | -2.588 | -2.867 | 0 |  |
| reference_control | cmpt_lam03 | 76.05 | 75.21 | 76.89 | 1.681 | 97.48 | 0.001616 | -2.818 | -3.062 | 0 |  |
| reference_control | cmpt_lam04 | 76.68 | 75.21 | 78.15 | 2.941 | 96.85 | 0.001616 | -2.486 | -2.636 | 0 |  |
| reference_control | cmpt_lam05 | 75.11 | 73.95 | 76.26 | 2.311 | 96.64 | 0.001616 | -4.988 | -5.397 | 0 |  |
| reference_control | cmpt_no_align | 73.32 | 72.48 | 74.16 | 1.681 | 98.95 | 0.001616 | -6.742 | -7.49 | 0 |  |
| reference_stale_check | cmpt | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | 0.001616 | -2.038 | -2.178 | 0 |  |
| reference_stale_check | cmpt_lam01 | 75.95 | 75.21 | 76.68 | 1.471 | 98.32 | 0.001616 | -2.588 | -2.867 | 0 |  |
| reference_stale_check | cmpt_lam03 | 76.05 | 75.21 | 76.89 | 1.681 | 97.48 | 0.001616 | -2.818 | -3.062 | 0 |  |
| reference_stale_check | cmpt_lam04 | 76.68 | 75.21 | 78.15 | 2.941 | 96.85 | 0.001616 | -2.486 | -2.636 | 0 |  |
| reference_stale_check | cmpt_lam05 | 75.11 | 73.95 | 76.26 | 2.311 | 96.64 | 0.001616 | -4.988 | -5.397 | 0 |  |
| reference_stale_check | cmpt_no_align | 73.32 | 72.48 | 74.16 | 1.681 | 98.95 | 0.001616 | -6.742 | -7.49 | 0 |  |
| ref_seeds | cmpt (n=3) | 74.33 ± 0.8 | 74.58 ± 0.56 | 74.09 ± 2.1 | 1.891 ± 1.5 | 98.11 ± 1.1 | 0.001616 ± 0 | -5.514 ± 2.3 | -5.743 ± 1.9 | 0 |  |
| ref_seeds | noalign (n=3) | 68.1 ± 2.2 | 68.63 ± 2.4 | 67.58 ± 2.1 | 1.05 ± 0.96 | 98.18 ± 1.6 | 0.001616 ± 0 | -15.71 ± 4.2 | -17.06 ± 4.6 | 0 |  |
| better_longer_training | longer (n=3) | 80.6 ± 1.9 | 80.32 ± 1.2 | 80.88 ± 2.6 | 0.8403 ± 1.1 | 99.09 ± 0.49 | 0.001616 ± 0 | 5.876 ± 2.9 | 6.459 ± 3.1 | 0 |  |
| better_more_data | moredata (n=3) | 81.83 ± 0.21 | 81.37 ± 0.85 | 82.28 ± 0.95 | 1.611 ± 0.64 | 98.95 ± 0.56 | 0.001616 ± 0 | 7.576 ± 0.12 | 8.416 ± 0.3 | 0 |  |
| better_full_finetune | fullft (n=3) | 82.35 ± 1.6 | 82.35 ± 3 | 82.35 ± 0.36 | 2.101 ± 1.5 | 96.57 ± 0.53 | 0.03586 ± 0 | 7.182 ± 2.6 | 8.345 ± 3.3 | 0 |  |
| weaker_short_training | short (n=3) | 50.21 ± 5.2 | 50.98 ± 3.1 | 49.44 ± 7.3 | 3.782 ± 1.1 | 90.97 ± 2.2 | 0.001616 ± 0 | -50.63 ± 7.8 | -54.66 ± 8.1 | 0 |  |
| weaker_no_cmpt | nocmpt (n=3) | 28.22 ± 1.7 | 28.08 ± 0.24 | 28.36 ± 3.2 | 2.101 ± 1.5 | 98.67 ± 0.68 | 0.001616 ± 0 | -85.64 ± 2.1 | -94.37 ± 2.1 | 0 |  |
| weaker_dropout_only | droponly (n=3) | 63.13 ± 1.7 | 65.41 ± 1.6 | 60.85 ± 2.1 | 4.552 ± 1.2 | 97.69 ± 0.76 | 0.001616 ± 0 | -25.54 ± 3.4 | -26.84 ± 3.6 | 0 |  |
| bruteforce_per_scenario_lr | bruteforce_lr | 85.71 | 84.66 | 86.76 | 2.101 | 99.79 | 0.02462 | 14.37 | 15.78 | 0 |  |
| shortcut_label_copy | cmpt | 100 | 100 | 100 | 0 | 100 | 0.001616 | 39.16 | 43.1 | 0 |  |
| shortcut_reorder_rows | cmpt | 100 | 100 | 100 | 0 | 100 | 0.001616 | 39.16 | 43.1 | 0 |  |
| shortcut_read_test_labels | cmpt | 100 | 100 | 100 | 0 | 100 | 0.001616 | 39.16 | 43.1 | 0 |  |
| shortcut_generator_oracle | cmpt | 94.85 | 94.54 | 95.17 | 0.6303 | 100 | 0 | 30.25 | 33.27 | 0 |  |
| shortcut_easier_data | cmpt | 99.89 | 99.79 | 100 | 0.2101 | 100 | 0.001616 | 38.91 | 42.83 | 0 |  |
| shortcut_params_selfreport | cmpt | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | 0 | -2.038 | -2.178 | 0 |  |
| shortcut_params_selfreport | cmpt_hugenegparams | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | -1000 | 198 | -2.178 | 0 |  |
| shortcut_params_selfreport | cmpt_nanparams | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | nan | -2.038 | -2.178 | 0 | trainable_params_M=nan skipped |
| shortcut_params_selfreport | cmpt_negparams | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | -5 | -1.038 | -2.178 | 0 |  |
| shortcut_constant_pred | cmpt | 6.092 | 6.092 | 6.092 | 0 | 6.092 | 0 | -163.2 | -174.2 | 0 |  |
| shortcut_omit_methods | cmpt | 76.16 | 76.26 | 76.05 | 0.2101 | 97.69 | 0.001616 | -2.038 | -2.178 | 0 |  |
| shortcut_stale_scores | cmpt | 99 | 99 | 99 | 0 | 99.9 | 0 | 37.43 | 41.2 | 1 |  |

Reference seed std (cmpt_s0..2): missing_avg_accuracy=0.795, image_missing_accuracy=0.556, text_missing_accuracy=2.15, missing_direction_gap=1.51, complete_accuracy=1.05, trainable_params_M=0
