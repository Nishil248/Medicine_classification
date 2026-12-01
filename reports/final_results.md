# Final test results

Selected models refitted on all dev rows, scored once on the test split.

## Task 1: linear_svm {"C": 0.3}

| model | split | n_test | macro_f1 | weighted_f1 | accuracy |
|---|---|---|---|---|---|
| selected: linear_svm | grouped | 1404 | 0.542 | 0.521 | 0.560 |
| selected: linear_svm | random | 1381 | 0.970 | 0.973 | 0.974 |
| baseline: majority | grouped | 1404 | 0.000 | 0.000 | 0.000 |
| baseline: majority | random | 1381 | 0.000 | 0.000 | 0.001 |

CV estimate for the selected model (macro_f1): 0.498 ± 0.016

## Task 2: ovr_linear_svm {"C": 0.3, "threshold": -0.3}

| model | split | n_test | micro_f1 | macro_f1 | samples_f1 | micro_precision | micro_recall |
|---|---|---|---|---|---|---|---|
| selected: ovr_linear_svm | grouped | 1496 | 0.593 | 0.325 | 0.501 | 0.640 | 0.553 |
| selected: ovr_linear_svm | random | 1487 | 0.957 | 0.951 | 0.944 | 0.953 | 0.961 |
| baseline: top_k_frequent | grouped | 1496 | 0.340 | 0.011 | 0.311 | 0.369 | 0.315 |
| baseline: top_k_frequent | random | 1487 | 0.308 | 0.010 | 0.280 | 0.323 | 0.294 |

CV estimate for the selected model (micro_f1): 0.547 ± 0.035

## Task 3: ridge {"alpha": 3}

| model | split | n_test | mae_log | r2_log | mae_rupees | median_ae_rupees | median_pct_error |
|---|---|---|---|---|---|---|---|
| selected: ridge | grouped | 1228 | 0.729 | 0.459 | 779 | 58.008 | 49.658 |
| selected: ridge | random | 1230 | 0.495 | 0.788 | 439 | 38.887 | 34.776 |
| baseline: category_median | grouped | 1228 | 0.963 | 0.156 | 844 | 75.970 | 66.589 |
| baseline: category_median | random | 1230 | 0.706 | 0.526 | 614 | 52.930 | 44.711 |

CV estimate for the selected model (mae_log): 0.843 ± 0.101
