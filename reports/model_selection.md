# Model selection (grouped 5-fold CV on dev rows, extended features)

Best setting of each model family; selection metric in bold. Test rows not used.

## Task 1

| model | params | macro_f1 | weighted_f1 | accuracy |
|---|---|---|---|---|
| linear_svm | {"C": 0.3} | **0.498 ± 0.016** | 0.500 ± 0.035 | 0.537 ± 0.038 |
| logreg | {"C": 3} | **0.469 ± 0.029** | 0.473 ± 0.044 | 0.509 ± 0.042 |
| majority | {} | **0.000 ± 0.000** | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Task 2

| model | params | micro_f1 | macro_f1 | samples_f1 | micro_precision | micro_recall |
|---|---|---|---|---|---|---|
| ovr_linear_svm | {"C": 0.3, "threshold": -0.3} | **0.547 ± 0.035** | 0.349 ± 0.030 | 0.492 ± 0.045 | 0.583 ± 0.033 | 0.516 ± 0.036 |
| ovr_logreg | {"C": 4, "threshold": 0.2} | **0.528 ± 0.029** | 0.300 ± 0.025 | 0.475 ± 0.038 | 0.591 ± 0.022 | 0.478 ± 0.035 |
| top_k_frequent | {} | **0.314 ± 0.028** | 0.013 ± 0.001 | 0.284 ± 0.027 | 0.326 ± 0.028 | 0.303 ± 0.030 |

## Task 3

| model | params | mae_log | r2_log | mae_rupees | median_ae_rupees | median_pct_error |
|---|---|---|---|---|---|---|
| ridge | {"alpha": 3} | **0.843 ± 0.101** | 0.458 ± 0.046 | 771 ± 453 | 73.535 ± 8.292 | 57.827 ± 6.243 |
| random_forest | {"n_estimators": 300, "max_features": 0.2, "min_samples_leaf": 2} | **0.852 ± 0.086** | 0.426 ± 0.044 | 707 ± 406 | 66.806 ± 6.904 | 55.876 ± 3.558 |
| lightgbm | {"n_estimators": 1500, "learning_rate": 0.02, "num_leaves": 31} | **0.885 ± 0.083** | 0.404 ± 0.076 | 741 ± 449 | 75.106 ± 8.692 | 58.573 ± 1.563 |
| svd_hist_gbm | {"svd": 150, "learning_rate": 0.05, "max_iter": 500} | **0.941 ± 0.078** | 0.300 ± 0.089 | 818 ± 418 | 85.436 ± 13.491 | 62.505 ± 5.552 |
| category_median | {} | **1.059 ± 0.100** | 0.099 ± 0.191 | 966 ± 422 | 89.786 ± 7.652 | 66.400 ± 4.786 |
