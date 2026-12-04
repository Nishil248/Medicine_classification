# Machine Learning for Medicine Catalogues

DS 9000 group project (Western University). From the Kaggle
[Indian Medicine Data](https://www.kaggle.com/datasets/mohneesh7/indian-medicine-data) catalogue we predict three
things about a medicine:

| Task | Type | Target |
|---|---|---|
| 1. Therapeutic category | single-label classification, 184 classes | `category` |
| 2. Side effects | multi-label classification, 253 labels | `side_effect_labels_frequent` |
| 3. Price | regression | `log_price` (log of 1 + price in ₹) |

The catalogue sells the same ingredient combination under many brand names with near-identical
descriptions. A random train/test split therefore leaks: the model recognises near-copies instead of
predicting for a new medicine. **Every result here is measured on medicines whose ingredient combination
never appears in training**, and we report how much a random split would overstate it.

## Results at a glance

| Task | Model | Grouped test (honest) | Random split (leaky) | Baseline |
|---|---|---|---|---|
| 1 Category | Linear SVM | **56.0% accuracy**, 77.8% top-5, macro-F1 0.542 | macro-F1 0.970 | 0.000 |
| 2 Side effects | One-vs-rest linear SVM | **micro-F1 0.593**, macro-F1 0.407 | micro-F1 0.957 | 0.340 |
| 3 Price | Ridge regression | **R² 0.459** on log price, median error ₹58 | R² 0.788 | R² 0.156 |

![A random split overstates every task](reports/figures/fig1_leakage_grouped_vs_random.png)

---

## Contents
1. [Quick start for newcomers](#1-quick-start-for-newcomers)
2. [Project structure](#2-project-structure)
3. [The ML pipeline](#3-the-ml-pipeline)
   - [3.1 Problem definition](#31-problem-definition)
   - [3.2 Data collection](#32-data-collection)
   - [3.3 Data pre-processing](#33-data-pre-processing)
   - [3.4 Train/test split and leakage control](#34-traintest-split-and-leakage-control)
   - [3.5 Feature engineering](#35-feature-engineering)
   - [3.6 Model training and selection](#36-model-training-and-selection)
   - [3.7 Final evaluation](#37-final-evaluation)
   - [3.8 Error analysis](#38-error-analysis)
   - [3.9 Analysis experiments](#39-analysis-experiments)
4. [Running the full pipeline](#4-running-the-full-pipeline)
5. [Using the models in your own code](#5-using-the-models-in-your-own-code)
6. [Data dictionary](#6-data-dictionary)
7. [Limitations](#7-limitations)
8. [Troubleshooting](#8-troubleshooting)
9. [Code quality](#9-code-quality)

---

## 1. Quick start for newcomers

**You need:** Python 3.11, Git, about 1 GB of free disk space. No GPU.

**Step 1: get the code.**
```bash
git clone https://github.com/Nishil248/Medicine_classification.git
cd Medicine_classification
```

**Step 2: create a virtual environment and install the pinned packages.**

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions every result was produced with (pandas 3.1.1, numpy 2.4.6,
scikit-learn 1.9.1, scipy 1.17.1, matplotlib 3.11.2). In VS Code, choose
**Python: Select Interpreter → .venv** so the editor uses the same environment.

**Step 3: check that everything works** (about 10 minutes):
```bash
python scripts/smoke_test.py
```
It should print `data checks passed` and one score line per task.

**Step 4 (optional): the raw data.** The cleaned dataset `data/processed/medicine_clean.csv` is already in
the repository, so every step except pre-processing runs without downloading anything. To re-run
pre-processing, download `medicine_data.csv` (354 MB) from the
[Kaggle page](https://www.kaggle.com/datasets/mohneesh7/indian-medicine-data) and place it at
`data/raw/medicine_data.csv` (this folder is git-ignored).

---

## 2. Project structure

```
Medicine_classification/
├── data/
│   ├── raw/medicine_data.csv            # Kaggle file (not committed; download it)
│   └── processed/
│       ├── medicine_clean.csv           # one row per product: the input to everything else
│       ├── side_effect_vocab.csv        # label counts and which labels are modelled
│       ├── category_counts.csv          # category counts and which categories are kept
│       ├── manual_check_sample.csv      # 100 products for the manual label check
│       └── preprocessing_log.json       # every number in the pre-processing report
├── src/
│   ├── preprocess.py                    # 3.3 + 3.4  cleaning, de-duplication, splits
│   ├── features.py                      # 3.5        feature transformers (fitted per training fold)
│   └── modeling.py                      # 3.6        candidate models, baselines, metrics
├── scripts/
│   ├── smoke_test.py                    # sanity checks + one quick model per task
│   ├── compare_features.py              # 3.5        base vs extended features
│   ├── select_models.py                 # 3.6        model selection on grouped CV
│   ├── final_eval.py                    # 3.7        one-off test evaluation (guarded)
│   ├── error_analysis.py                # 3.8        error tables + figures
│   └── analysis_experiments.py          # 3.9        CIs, ablations, leakage and top-k checks
├── reports/
│   ├── preprocessing_report.md          # what each cleaning step did, with counts
│   ├── feature_comparison.json
│   ├── model_selection.{md,json}        # every candidate, every fold
│   ├── selected_models.json             # best configuration per task
│   ├── final_results.{md,json}          # test scores
│   ├── test_predictions_task{1,2,3}.csv # per-product test predictions
│   ├── error_analysis.md
│   ├── analysis_experiments.{md,json}
│   └── figures/                         # report figures (PNG)
├── pyproject.toml                       # project metadata + ruff settings
├── requirements.txt                     # pinned runtime packages
└── requirements-dev.txt                 # + ruff for linting/formatting
```

---

## 3. The ML pipeline

```mermaid
flowchart LR
    A["Raw catalogue<br/>195,605 rows × 8 cols"] --> B["Pre-processing<br/>src/preprocess.py"]
    B --> C["Clean data + grouped splits<br/>7,494 products × 35 cols"]
    C --> D["Feature engineering<br/>src/features.py"]
    D --> E["Model selection<br/>grouped 5-fold CV<br/>scripts/select_models.py"]
    E --> F["Final evaluation<br/>test split, used once<br/>scripts/final_eval.py"]
    F --> G["Error analysis<br/>scripts/error_analysis.py"]
    F --> H["Analysis experiments<br/>scripts/analysis_experiments.py"]
```

Each stage below says what it does, how to run it, and what it produced.

### 3.1 Problem definition

| Task | Rows used | Primary metric | Why this metric |
|---|---|---|---|
| 1 Category | 6,952 | macro-F1 | every category counts equally, not just the big ones |
| 2 Side effects | 7,438 | micro-F1 (macro-F1 also reported) | pools all label decisions; macro-F1 shows rare labels |
| 3 Price | 6,064 | MAE of log price | rupee error is dominated by a few very expensive products |

Accuracy (and top-3 / top-5 accuracy) is reported for Task 1, and R², median error in ₹ and median % error
for Task 3.

### 3.2 Data collection

The raw Kaggle file has **195,605 rows × 8 columns**:

| Column | Content |
|---|---|
| `sub_category` | therapeutic category (Task 1 target) |
| `product_name` | brand name, e.g. "Dolo 650 Tablet" |
| `salt_composition` | ingredients and strengths, e.g. "Paracetamol (650mg)" |
| `product_price` | price as text, e.g. "₹33.60" |
| `product_manufactured` | manufacturer |
| `medicine_desc` | free-text description |
| `side_effects` | side-effect list (Task 2 target) |
| `drug_interactions` | drug interactions (not used) |

### 3.3 Data pre-processing

```bash
python src/preprocess.py        # ~5 s, needs data/raw/medicine_data.csv
```

| Step | Result |
|---|---|
| Remove exact duplicates | 195,605 → 7,645 rows (96% of the file was duplicated) |
| Collapse rows identical except price (median kept) | → **7,494 unique products** |
| Parse price text | ₹1.06–₹236,500; skew 24.3 → 0.84 after log, so Task 3 models log price |
| Missing values | only price (1,430 products), excluded from Task 3 only |
| Normalise text | unicode, lower-case; the product's own name replaced by "this medicine" |
| Remove side-effect sentences (`desc_no_se`) | labels appearing verbatim in the text: 64.2% → 7.5% |
| Normalise composition | 998 ingredient names → 985 base ingredients; strengths converted to mg where possible |
| Extract dosage form, merge manufacturer variants | 27 dosage forms; 986 → 982 manufacturers |
| Normalise side effects | 581 raw strings → 575 labels; **253** with ≥ 20 occurrences are modelled |
| Filter categories | **184** categories with ≥ 20 products kept; 68 smaller ones dropped |

The output has **35 columns**: 10 model inputs, 5 targets, and 20 split, quality-flag and reference columns
(see the [data dictionary](#6-data-dictionary)). Full details: `reports/preprocessing_report.md`.

### 3.4 Train/test split and leakage control

Also done by `src/preprocess.py`.

- **Grouping key:** `ingredient_group` = the sorted set of base ingredients (1,345 groups).
- **Test set:** 20% of products held out **by group** (`StratifiedGroupKFold`, stratified by category).
  No ingredient combination appears in both dev and test; this is asserted in code.
- **5 grouped CV folds** on the remaining 80%, used for every decision: features, models, hyperparameters, thresholds.
- **Random-split columns** (`rand_split`, `rand_fold`) for the leakage comparison.

Leakage rules:
- Everything learned from inputs (TF-IDF, vocabularies, scaling, encoders) sits in a scikit-learn `Pipeline`
  and is refitted on each training fold.
- Task 2 never sees side-effect text (`desc_no_se`); Task 3 uses no description text.
- The test split was evaluated **once**, after model selection was frozen.

### 3.5 Feature engineering

```bash
python scripts/compare_features.py   # ~15 min
```

`build_preprocessor(task, feature_set="base" | "extended")` in `src/features.py`.

| Feature | Base | Extended adds | Tasks |
|---|---|---|---|
| Word 1–2-gram TF-IDF of the description | ✓ | | 1, 2 |
| Multi-hot ingredients, ingredient count, log strengths | ✓ | | 2, 3 |
| Dosage form, manufacturer (frequent vs "other"), category | ✓ | | 3 |
| **Ingredient-name character n-grams** (drug-class stems like -olol, -pril, -floxacin) | | ✓ | 1, 2, 3 |
| **Strength-unit flags** (mg, mcg, IU, % w/v, % w/w, per-volume, …) | | ✓ | 1, 2, 3 |
| **Dosage form** | | ✓ | 1, 2 |
| **Manufacturer target encoding** (cross-fitted) and **manufacturer size** | | ✓ | 3 |

About 35% of test ingredients never occur in dev, so whole-ingredient indicators cannot help there; name
stems and units still can. Base vs extended (grouped CV, smoke-test models):

| Task | Metric | Base | Extended |
|---|---|---|---|
| 1 | macro-F1 ↑ | 0.414 ± 0.027 | **0.468 ± 0.032** |
| 2 | micro-F1 ↑ | 0.412 ± 0.023 | **0.445 ± 0.024** |
| 3 | MAE ₹ ↓ | 820.8 ± 458.0 | **758.0 ± 454.0** |

### 3.6 Model training and selection

```bash
python scripts/select_models.py      # ~20 min, dev rows only
```

Every candidate is scored with grouped 5-fold CV; the best per task is saved to `reports/selected_models.json`.

| Task | Baseline | Candidates | Selected | CV score |
|---|---|---|---|---|
| 1 | majority class | logistic regression, linear SVM | **Linear SVM, C = 0.3** | macro-F1 0.498 ± 0.016 |
| 2 | top-k frequent labels | one-vs-rest logistic regression / linear SVM, tuned threshold | **OvR linear SVM, C = 0.3, threshold −0.3** | micro-F1 0.547 ± 0.035 |
| 3 | category median | Ridge, random forest, LightGBM, SVD + gradient boosting | **Ridge, α = 3** | MAE log 0.843 ± 0.101 |

All candidates and folds: `reports/model_selection.md`. For price, Ridge (log MAE 0.843) beat random forest
(0.852), LightGBM (0.885) and SVD + gradient boosting (0.941): with about 4,800 dev products and sparse
one-hot features, the regularised linear model generalises best to unseen ingredient groups.

### 3.7 Final evaluation

```bash
python scripts/final_eval.py --i-am-done-tuning   # ~5 min; touches the test split
```

The selected models are refitted on all dev rows and scored once on the grouped test split, and again
on the random split for comparison. 95% intervals come from a bootstrap that resamples the 242 test
ingredient groups.

| Task | Grouped test | 95% CI |
|---|---|---|
| 1 | macro-F1 0.542, accuracy 0.560 (top-3 0.728, top-5 0.778) | macro-F1 [0.452, 0.564] |
| 2 | micro-F1 0.593 (precision 0.640, recall 0.553), macro-F1 0.407 | micro-F1 [0.528, 0.660] |
| 3 | MAE log 0.729, R² 0.459, median error ₹58 (49.7%) | R² [0.365, 0.542] |

![Selected models vs simple baselines](reports/figures/fig4_model_vs_baseline.png)

Full tables: `reports/final_results.md`.

### 3.8 Error analysis

```bash
python scripts/error_analysis.py     # seconds; reads the saved predictions
```

- **Task 1 errors come in whole ingredient groups.** 62% of test groups are entirely right and 35%
  entirely wrong; the wrong groups hold 89% of misclassified products. A few categories have almost no dev
  products under the grouped split (e.g. Thyroid Preparation: 0 dev / 39 test).
- **Task 1 confusions are mostly to categories outside the common ones.** The confusion matrix below covers
  the 15 categories with the most test ingredient groups; e.g. Bronchodilators are partly predicted as Other
  Cough Cold Preparations.

![Task 1 confusion matrix](reports/figures/fig5_task1_confusion_matrix.png)

- **Task 2: rare side effects are predicted worst.** Mean F1 rises from 0.34 (labels on < 25 dev products)
  to 0.56 (≥ 200); 50 of 202 test labels are never predicted.

![Task 2 per-label F1 vs label frequency](reports/figures/fig2_task2_f1_vs_label_frequency.png)

- **Task 3: predictions are pulled toward the middle.** The cheapest 20% are over-predicted (median
  error 174%), the priciest under-predicted; the largest misses are specialty injectables.

![Task 3 predicted vs actual price](reports/figures/fig3_price_predicted_vs_actual.png)

The residual plot shows the same pull: the median log residual falls steadily from +1.29 in the cheapest
price decile to −1.33 in the priciest.

![Task 3 residuals](reports/figures/fig6_price_residuals.png)

Full tables: `reports/error_analysis.md`.

### 3.9 Analysis experiments

```bash
python scripts/analysis_experiments.py   # ~40 min; frozen models, dev folds only
```

| Question | Answer |
|---|---|
| Does Task 1 need text, composition or both? | Both: text only 0.429, composition only 0.402, both 0.498 macro-F1 |
| Which feature block matters most? | Ingredient-name stems: −0.074 (Task 1) and +0.057 MAE log (Task 3) without them |
| Do extended features help Task 2's final model? | No: base beats extended in all 5 folds (+0.009). The feature choice was made with an untuned model and did not transfer |
| How much do side-effect sentences leak into Task 2? | Keeping them adds only +0.022 micro-F1, versus +0.36 from a random split |
| Was logistic regression under-tuned for Task 2? | With thresholds below 0.2 it reaches 0.539, still below the SVM's 0.547 |

Full tables: `reports/analysis_experiments.md`.

---

## 4. Running the full pipeline

Run from the repository root with the virtual environment active, in this order:

| # | Stage | Command | Time | Writes |
|---|---|---|---|---|
| 1 | Pre-processing + splits | `python src/preprocess.py` | 5 s | `data/processed/*`, `reports/preprocessing_report.md` |
| 2 | Sanity check (optional) | `python scripts/smoke_test.py` | 10 min | console only |
| 3 | Feature comparison | `python scripts/compare_features.py` | 15 min | `reports/feature_comparison.json` |
| 4 | Model selection | `python scripts/select_models.py` | 20 min | `reports/model_selection.*`, `reports/selected_models.json` |
| 5 | Final evaluation | `python scripts/final_eval.py --i-am-done-tuning` | 5 min | `reports/final_results.*`, `reports/test_predictions_*.csv` |
| 6 | Error analysis | `python scripts/error_analysis.py` | seconds | `reports/error_analysis.md`, `reports/figures/*.png` |
| 7 | Analysis experiments | `python scripts/analysis_experiments.py` | 40 min | `reports/analysis_experiments.*` |

The confidence-interval whiskers in figures 1 and 4 come from step 7 (experiment A); after a fresh
clone they are already in `reports/`, otherwise run step 7 and then step 6 again.
Times are for a laptop CPU. Steps 3, 4 and 7 accept task numbers to run a subset, e.g.
`python scripts/select_models.py 3`. Step 5 is guarded by a flag on purpose: changing models after
looking at test scores makes the test estimate optimistic.

---

## 5. Using the models in your own code

```python
from sklearn.pipeline import Pipeline
from src.features import load_clean, task_frame, build_preprocessor
from src.modeling import make_estimator

df = load_clean()
X, y, groups = task_frame(df, task=1)        # rows, target, ingredient groups for Task 1
dev = (X["split"] == "dev").to_numpy()

model = Pipeline([
    ("features", build_preprocessor(1, feature_set="extended")),
    ("model", make_estimator(1, "linear_svm", {"C": 0.3})),
])
model.fit(X[dev], y[dev])
print(model.predict(X[~dev].head(3)))
```

Use `fold_indices(X)` from `src/features.py` for grouped cross-validation on the dev rows.

---

## 6. Data dictionary

Columns of `data/processed/medicine_clean.csv`:

| Column | Use |
|---|---|
| `category` | Task 1 target |
| `side_effect_labels` / `side_effect_labels_frequent` | Task 2 target (all / ≥ 20 occurrences), `\|`-separated |
| `price`, `log_price` | Task 3 target (model `log_price`) |
| `desc_clean` | Task 1 text input (product name replaced by "this medicine") |
| `desc_no_se` | Task 2 text input (side-effect sentences removed) |
| `ingredients`, `ingredient_bases`, `strengths`, `composition_norm` | normalised composition |
| `n_ingredients`, `total_strength_mg`, `max_strength_mg` | numeric composition features |
| `dosage_form`, `modified_release` | extracted from the product name |
| `manufacturer`, `manufacturer_key` | raw / normalised manufacturer |
| `ingredient_group` | grouping key for the split |
| `split`, `fold` | grouped test split and CV folds (`fold = -1` for test) |
| `rand_split`, `rand_fold` | random-split counterparts |
| `task1_keep`, `task2_keep`, `task3_keep` | rows usable for each task |
| `price_missing`, `price_outlier`, `near_dup_name`, `n_price_versions` | quality flags |
| `n_side_effects`, `n_drug_interactions`, `se_label_in_desc_*` | diagnostics |

---

## 7. Limitations

- Categories and side effects come from a commercial catalogue, not verified clinical data.
  **Nothing here is medical advice.**
- Test errors are correlated within ingredient groups: 1,404 Task 1 test products behave like about 242
  independent cases, hence the wide confidence intervals.
- Some categories have almost no training products under the grouped split, which caps achievable accuracy.
- Features were chosen before models; for Task 2 that choice was slightly worse for the final model.
- Price drivers such as pack size and patent status are not in the data.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `The token '&&' is not a valid statement separator` | Windows PowerShell 5.1 has no `&&`; run the commands one per line or separate them with `;` |
| `UnicodeEncodeError: 'charmap' codec can't encode character '₹'` | Pull the latest code; all scripts now write UTF-8 |
| `FileNotFoundError: data/raw/medicine_data.csv` | Only `preprocess.py` needs the raw file; download it from Kaggle (step 4 of the quick start) |
| Scores differ in the last decimals | Install the pinned versions: `pip install -r requirements.txt` |
| A long step takes hours | Keep the laptop awake and plugged in; sleep pauses the run |
| `git diff` shows `:` and waits | It opened a pager; press `q` |

---

## 9. Code quality

All Python code is linted and formatted with [ruff](https://docs.astral.sh/ruff/); the settings are in
`pyproject.toml` (pycodestyle, pyflakes, import order, bugbear, pyupgrade, comprehensions, ruff rules).

```bash
pip install -r requirements-dev.txt   # adds ruff
ruff check src scripts                # lint: should print "All checks passed!"
ruff format --check src scripts       # formatting: should report every file already formatted
```

Reproducibility check: after a clean run of the pipeline, every file in `data/processed/` and `reports/`
matches the committed version (random-forest scores can differ in the last floating-point digit because
its trees are fitted in parallel).
