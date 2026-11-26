# Machine Learning for Medicine Catalogues

DS 9000 group project (Western University): therapeutic-category classification,
multi-label side-effect prediction and price modelling on the Kaggle
[Indian Medicine Data](https://www.kaggle.com/datasets/mohneesh7/indian-medicine-data) catalogue.

## Layout
```
data/raw/medicine_data.csv         # Kaggle file (not committed, 354 MB; download and place here)
data/processed/medicine_clean.csv  # one row per product, output of preprocess.py
data/processed/*.csv / *.json      # label counts, category counts, manual-check sample, log
reports/preprocessing_report.md    # what each step did, with all counts
src/preprocess.py                  # deterministic cleaning + splits (proposal steps i–vi)
src/features.py                    # transformers fitted inside each training fold
scripts/smoke_test.py              # sanity checks + one quick model per task
```

## Reproduce
```bash
pip install -r requirements.txt
python src/preprocess.py           # ~5 s
python scripts/smoke_test.py       # ~5 min, optional
```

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
- Do not touch rows with `split == "test"` until final evaluation.

Catalogue side-effect lists are not verified clinical data; nothing here is medical advice.
