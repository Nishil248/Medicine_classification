# Machine Learning for Medicine Catalogues

DS 9000 group project (Western University): therapeutic-category classification,
multi-label side-effect prediction and price modelling on the Kaggle
[Indian Medicine Data](https://www.kaggle.com/datasets/mohneesh7/indian-medicine-data) catalogue.

## Results (grouped test split)
Test ingredient groups never appear in training, so these estimate performance on medicines
with new ingredients. The random-split column is the same model on a product-level random split.

| Task | Selected model | Grouped test | Random split | Baseline (grouped) |
|---|---|---|---|---|
| 1 category (184 classes) | Linear SVM, C = 0.3 | **macro-F1 0.542** (accuracy 0.560) | 0.970 | 0.000 (majority class) |
| 2 side effects (253 labels) | One-vs-rest linear SVM, C = 0.3, threshold −0.3 | **micro-F1 0.593** (macro-F1 0.407) | 0.957 | 0.340 (top-k frequent labels) |
| 3 price | Ridge, α = 3, on log price | **MAE 0.729 log, R² 0.459** (median error ₹58) | R² 0.788 | MAE 0.963 (category median) |

- **Leakage:** a random split overstates every task by 0.33–0.43, because near-identical
  products with the same ingredients land on both sides of the split.
- **Task 1** errors come in whole ingredient groups (entirely-wrong groups hold 89% of the
  misclassified products), and a few categories have almost no dev products under the grouped split.
- **Task 2** F1 rises with label frequency; rare side effects drive the low macro-F1.
- **Task 3** predictions are pulled toward the middle: cheap products are over-predicted,
  expensive specialty injectables strongly under-predicted.

95% CIs (cluster bootstrap over the 242 test ingredient groups): task 1 macro-F1 [0.452, 0.564],
task 2 micro-F1 [0.528, 0.660], task 3 R² [0.365, 0.542].

**Analysis experiments** (frozen models, grouped CV on dev rows; `reports/analysis_experiments.md`):
- Task 1 needs both inputs: text only 0.429, composition only 0.402, both 0.498 macro-F1.
  Ingredient-name stems carry the composition gain (−0.074 without them).
- Task 3: stems (−0.057 MAE log without) and manufacturer target encoding (−0.014) help.
- Task 2: with the tuned SVM, base features beat extended in all 5 folds (+0.009). The earlier
  feature comparison used an untuned logistic regression, so the feature choice did not transfer.
- Keeping side-effect sentences in the Task 2 text adds only +0.022 micro-F1, far less than the
  +0.36 from a random split.

Details: `reports/model_selection.md` (CV for every candidate), `reports/final_results.md`
(test scores), `reports/error_analysis.md`, `reports/analysis_experiments.md` and `reports/figures/`.

![Grouped vs random split](reports/figures/fig1_leakage_grouped_vs_random.png)

## Layout
```
data/raw/medicine_data.csv           # Kaggle file (not committed, 354 MB; download and place here)
data/processed/medicine_clean.csv    # one row per product, output of preprocess.py
data/processed/*.csv / *.json        # label counts, category counts, manual-check sample, log
src/preprocess.py                    # deterministic cleaning + splits (proposal steps i–vi)
src/features.py                      # transformers fitted inside each training fold
src/modeling.py                      # candidate models, baselines and metrics
scripts/smoke_test.py                # sanity checks + one quick model per task
scripts/compare_features.py          # base vs extended features (grouped CV)
scripts/select_models.py             # model selection (grouped CV, dev rows only)
scripts/final_eval.py                # one-off test evaluation (guarded by a flag)
scripts/error_analysis.py            # error analysis tables and figures
scripts/analysis_experiments.py      # bootstrap CIs, ablations, leakage and threshold checks
reports/preprocessing_report.md      # what each preprocessing step did, with all counts
reports/feature_comparison.json      # feature-set comparison
reports/model_selection.{md,json}    # every candidate, every fold
reports/selected_models.json         # best configuration per task
reports/final_results.{md,json}      # test scores (grouped and random split)
reports/test_predictions_task*.csv   # per-product grouped test predictions
reports/error_analysis.md            # error analysis
reports/analysis_experiments.{md,json} # CIs, ablations, leakage and threshold checks
reports/figures/                     # report figures
```

## Reproduce
Python 3.11; `requirements.txt` pins the exact package versions used for every result.
Run from the repo root, in this order:
```bash
python -m venv .venv
.venv\Scripts\activate                             # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python src/preprocess.py                           # ~5 s
python scripts/smoke_test.py                       # ~10 min, optional sanity check
python scripts/compare_features.py                 # ~15 min, base vs extended features
python scripts/select_models.py                    # ~20 min, writes reports/selected_models.json
python scripts/final_eval.py --i-am-done-tuning    # ~5 min, touches the test split
python scripts/error_analysis.py                   # seconds, tables + figures
python scripts/analysis_experiments.py             # ~40 min, CIs + ablations (dev folds only)
```
Times are for a laptop CPU. The test split has already been evaluated once; changing models
or features after looking at `final_results.md` makes the test estimate optimistic.

## Key facts after pre-processing
- 195,605 raw rows → **7,494 unique products** (187,960 exact duplicates; 151 rows differing only in price collapsed).
- Only `price` has missing values (1,430 products, 19%).
- 1,345 ingredient groups (sorted set of base ingredients) used for the grouped split.
- Task 1: 184 categories with ≥ 20 products (6,952 rows); 68 smaller categories dropped.
- Task 2: 253 side-effect labels with ≥ 20 occurrences.
- Test set: 20% held out by ingredient group (stratified by category); 5 grouped CV folds on the rest.
  Random-split columns (`rand_split`, `rand_fold`) are included for the leakage comparison.

See `reports/preprocessing_report.md` for the full details.

## Columns in `medicine_clean.csv`
| Column | Use |
|---|---|
| `category` | Task 1 target |
| `side_effect_labels` / `side_effect_labels_frequent` | Task 2 target (all / ≥ 20 occurrences), `\|`-separated |
| `price`, `log_price` | Task 3 target (model `log_price`) |
| `desc_clean` | Task 1 text input (product name replaced by "this medicine") |
| `desc_no_se` | Task 2 text input (sentences about side effects removed) |
| `ingredients`, `ingredient_bases`, `strengths`, `composition_norm` | normalised composition |
| `n_ingredients`, `total_strength_mg`, `max_strength_mg` | numeric composition features |
| `dosage_form`, `modified_release` | extracted from product name |
| `manufacturer`, `manufacturer_key` | raw / normalised manufacturer |
| `ingredient_group` | grouping key for GroupKFold |
| `split`, `fold` | grouped test split and CV folds (`fold = -1` for test) |
| `rand_split`, `rand_fold` | random-split counterparts |
| `task1_keep`, `task2_keep`, `task3_keep` | rows usable for each task |
| `price_outlier`, `near_dup_name`, `n_price_versions` | quality flags |

## Feature sets
`build_preprocessor(task, feature_set="base" | "extended")` in `src/features.py`.
`extended` adds ingredient-name character n-grams (drug-class stems such as -olol, -pril,
-floxacin), strength-unit flags, dosage form (tasks 1–2) and manufacturer target/frequency
encoding (task 3). Grouped 5-fold dev CV, same models as the smoke test
(`python scripts/compare_features.py`, results in `reports/feature_comparison.json`):

| Task | Metric | base | extended |
|---|---|---|---|
| 1 category | macro-F1 ↑ | 0.414 ± 0.027 | **0.468 ± 0.032** |
| 2 side effects | micro-F1 ↑ | 0.412 ± 0.023 | **0.445 ± 0.024** |
| 3 price | MAE ₹ ↓ | 820.8 ± 458.0 | **758.0 ± 454.0** |

`extended` is better on every fold of every task. Task 1 `extended` also uses composition,
not only description text.

## Leakage rules
- Everything fitted on inputs (TF-IDF, manufacturer grouping, ingredient vocabulary, scaling) is in
  `src/features.py` and goes inside a scikit-learn `Pipeline`, so it is re-fitted on each training fold.
- Task 2 uses `desc_no_se`, never `desc_clean` or the side-effect column.
- Task 3 uses no description text.
- Rows with `split == "test"` are used only by `scripts/final_eval.py`, which has been run once.
- Model selection (`select_models.py`) uses grouped CV on dev rows only; task 2 thresholds and
  all hyperparameters were chosen there.

Catalogue side-effect lists are not verified clinical data; nothing here is medical advice.
