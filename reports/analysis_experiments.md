# Analysis experiments

Run after the final models were frozen; none of them changed the selected models. B–D use grouped 5-fold CV on dev rows only; A resamples the saved grouped test predictions.

## A. 95% confidence intervals for the grouped test scores

Cluster bootstrap over ingredient groups (1,000 resamples).

| task | products | groups | metric | test | 95% CI |
|---|---|---|---|---|---|
| task1 | 1404 | 242 | macro_f1 | 0.542 | [0.452, 0.564] |
| task1 | 1404 | 242 | accuracy | 0.560 | [0.463, 0.664] |
| task2 | 1496 | 267 | micro_f1 | 0.593 | [0.528, 0.660] |
| task2 | 1496 | 267 | macro_f1 | 0.407 | [0.335, 0.459] |
| task3 | 1228 | 230 | mae_log | 0.729 | [0.645, 0.824] |
| task3 | 1228 | 230 | r2_log | 0.459 | [0.365, 0.542] |
| task3 | 1228 | 230 | median_pct_error | 49.655 | [45.049, 55.291] |

## B. Feature ablation (selected model, grouped CV)

### task1

| features | macro_f1 | Δ vs all | folds |
|---|---|---|---|
| all extended features | 0.498 ± 0.016 | +0.000 | 0.502, 0.522, 0.502, 0.472, 0.492 |
| text only (base) | 0.429 ± 0.016 | -0.069 | 0.425, 0.456, 0.421, 0.409, 0.434 |
| composition only (no text) | 0.402 ± 0.031 | -0.096 | 0.385, 0.365, 0.420, 0.387, 0.454 |
| - ingredient stems | 0.424 ± 0.029 | -0.074 | 0.428, 0.475, 0.412, 0.386, 0.419 |
| - strength units | 0.508 ± 0.017 | +0.010 | 0.522, 0.519, 0.514, 0.474, 0.512 |
| - dosage form | 0.507 ± 0.006 | +0.009 | 0.504, 0.514, 0.511, 0.506, 0.498 |

### task2

| features | micro_f1 | Δ vs all | folds |
|---|---|---|---|
| all extended features | 0.547 ± 0.035 | +0.000 | 0.522, 0.508, 0.561, 0.538, 0.607 |
| base | 0.557 ± 0.036 | +0.009 | 0.534, 0.510, 0.576, 0.550, 0.614 |
| - text | 0.494 ± 0.028 | -0.053 | 0.476, 0.470, 0.492, 0.483, 0.549 |
| - ingredient stems | 0.554 ± 0.033 | +0.007 | 0.531, 0.513, 0.569, 0.549, 0.610 |
| - strength units | 0.550 ± 0.033 | +0.003 | 0.524, 0.508, 0.568, 0.548, 0.603 |
| - dosage form | 0.546 ± 0.030 | -0.001 | 0.516, 0.513, 0.555, 0.549, 0.597 |

### task3

| features | mae_log | Δ vs all | folds |
|---|---|---|---|
| all extended features | 0.843 ± 0.101 | +0.000 | 0.878, 0.780, 0.711, 1.010, 0.837 |
| base | 0.922 ± 0.111 | +0.079 | 0.930, 0.847, 0.773, 1.101, 0.960 |
| - ingredient stems | 0.900 ± 0.100 | +0.057 | 0.924, 0.822, 0.772, 1.064, 0.917 |
| - strength units | 0.844 ± 0.111 | +0.001 | 0.866, 0.771, 0.697, 1.029, 0.858 |
| - manufacturer target encoding | 0.857 ± 0.099 | +0.014 | 0.895, 0.800, 0.724, 1.019, 0.849 |
| - manufacturer size | 0.845 ± 0.100 | +0.002 | 0.876, 0.783, 0.713, 1.011, 0.840 |
| - category | 0.849 ± 0.111 | +0.006 | 0.921, 0.799, 0.695, 1.019, 0.811 |

## C. Task 2 with side-effect sentences kept in the description

| text input | micro_f1 | macro_f1 | threshold |
|---|---|---|---|
| desc_no_se (used) | 0.547 ± 0.035 | 0.349 ± 0.030 | -0.3 |
| desc_clean (side-effect text kept) | 0.570 ± 0.032 | 0.375 ± 0.026 | -0.4 |

## D. Task 2 logistic regression, extended threshold grid

| setting | best threshold | micro_f1 | threshold curve (mean micro_f1) |
|---|---|---|---|
| C=1 | 0.2 | 0.525 ± 0.027 | 0.05: 0.469, 0.1: 0.516, 0.15: 0.524, 0.2: 0.525, 0.25: 0.516, 0.3: 0.506 |
| C=4 | 0.15 | 0.539 ± 0.026 | 0.05: 0.510, 0.1: 0.535, 0.15: 0.539, 0.2: 0.528, 0.25: 0.525, 0.3: 0.519 |

## E. Task 1 top-k accuracy (frozen selected model)

| k | grouped CV | grouped test |
|---|---|---|
| top1 | 0.537 ± 0.038 | 0.560 |
| top3 | 0.713 ± 0.060 | 0.728 |
| top5 | 0.756 ± 0.069 | 0.778 |
