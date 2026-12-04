# Report revisions (paste-ready)

Corrections for `medicine_catalogues_report.pdf`, checked against the code and the files in `reports/`.
Every number below comes from a file in this repository; the source is given in brackets.

---

## 1. Figures: replace with the project's real figures

The current Figures 2 and 4 were redrawn from summary numbers. Figure 4 uses invented
"illustrative" points, and Figure 2 says baselines "were not reported", though they were. Use
the generated files instead:

| In report | Use this file | Caption |
|---|---|---|
| Figure 1 | `reports/figures/fig1_leakage_grouped_vs_random.png` | Grouped vs random split on the test set for all three tasks. Whiskers: 95% CI from a bootstrap over test ingredient groups. |
| Figure 2 | `reports/figures/fig4_model_vs_baseline.png` | Selected models vs simple baselines on the grouped test split (majority class; top-k frequent labels; category median). Whiskers: 95% CI. |
| Figure 3 | `reports/figures/fig2_task2_f1_vs_label_frequency.png` | Per-label side-effect F1 against the label's frequency in the development data. |
| Figure 4 | `reports/figures/fig3_price_predicted_vs_actual.png` | Predicted vs actual price for every grouped-test product (log axes). |
| **New** Figure 5 | `reports/figures/fig5_task1_confusion_matrix.png` | Task 1 confusion matrix for the 15 categories with the most test ingredient groups; cells are row percentages. |
| **New** Figure 6 | `reports/figures/fig6_price_residuals.png` | Task 3 log residuals against actual price, with the median residual per price decile. |

Text for the new figures, for the "Side-Effect and Price Analysis" section:

> Figure 5 shows the category confusion matrix for the 15 categories that span the most test
> ingredient groups. Their mean recall is 0.78, and 21 of their 24 errors are assigned to
> categories outside this set rather than to each other. One visible confusion is between
> bronchodilators and other cough-and-cold preparations. The residual plot (Figure 6) makes the
> regression-to-the-middle effect explicit: the median log residual decreases steadily from +1.29
> in the cheapest price decile to −1.33 in the most expensive.

[`reports/error_analysis.md`, sections "Task 1: confusion matrix" and "Task 3: residuals"]

---

## 2. Method: corrected feature description

Replace the paragraph that begins "Tasks 1 and 2 use word uni- and bi-gram TF–IDF features…"
with:

> Two feature sets were compared with grouped cross-validation. The base set contains word uni-
> and bi-gram TF–IDF of the normalised description for Tasks 1 and 2. Task 2 uses the description
> with side-effect sentences removed, plus multi-hot ingredient indicators, ingredient count and
> log-transformed strengths. Task 3 uses the same composition features with dosage form, frequent
> manufacturers (one-hot, rare ones grouped as "other") and category, and no description text.
> The extended set adds character 3–5-gram TF–IDF of the ingredient names, which captures shared
> drug-class stems such as *-pril*, *-olol* and *-floxacin* even for ingredients never seen in
> training. It also adds strength-unit indicators and, for Tasks 1 and 2, dosage form. For Task 3
> it adds a cross-fitted manufacturer target encoding and a manufacturer frequency encoding. All
> final models use the extended set. In Task 1 the extended additions are the only composition
> information, so "text only" and "composition only" in the ablation refer to the description
> TF–IDF and these ingredient-level features respectively.

[`src/features.py` `build_preprocessor`, `engineered_block`; `scripts/final_eval.py` line 32]

Also replace the Task 3 model sentence:

> Task 3 compares a category-median baseline, Ridge regression, random forest, LightGBM and SVD
> followed by histogram gradient boosting. Ridge with α = 3 is selected (grouped-CV log-MAE
> 0.843 ± 0.101), ahead of random forest (0.852 ± 0.086), LightGBM (0.885 ± 0.083) and SVD plus
> gradient boosting (0.941 ± 0.078). With about 4,800 development products and sparse one-hot
> features, the regularised linear model generalised best to unseen ingredient groups.

[`reports/model_selection.md`, Task 3]

---

## 3. New paragraph: deviations from the proposal

Add to the end of the Method section, or as a short subsection:

> **Deviations from the proposal.** Several planned elements were changed after the data were
> examined.
>
> *Side-effect prediction.* Classifier chains and per-label thresholds were replaced with
> one-vs-rest models and a single decision threshold tuned on the grouped folds. With 253 labels
> and many rare ones, per-label thresholds would be fitted on very few positives per fold.
>
> *Price baseline.* The proposed ingredient-group median baseline cannot be computed under the
> grouped split, because test ingredient groups never appear in training. A category median was
> used instead.
>
> *Price models.* LightGBM was evaluated as planned. Random forest and SVD plus histogram gradient
> boosting were also evaluated, and none beat Ridge.
>
> *Hyperparameter search.* Regularisation was tuned over a smaller grid (C ∈ {0.1, 0.3, 1} for the
> SVM and {3, 10} for logistic regression; α ∈ {1, 3, 10, 30} for Ridge) instead of 0.01–100.
> The n-gram range and minimum document frequency were fixed (uni- and bi-grams, min_df = 2)
> rather than tuned.
>
> *Metrics.* Hamming loss and RMSE were not reported. For Task 2, micro-, macro- and samples-F1
> with micro precision and recall are reported. For Task 3, rupee MAE and median absolute error
> are reported alongside log-MAE and R², because RMSE is dominated by a few very expensive
> products.
>
> *Analyses.* SHAP and t-SNE were not carried out. Feature ablations (Section "Additional
> Analysis") were used to assess feature importance instead. The error analysis was performed on
> the frozen models' grouped-test predictions after the test set had been scored once, not on
> validation folds; no model or threshold was changed afterwards.

*Only include the next sentence if your group actually did the manual check:* "A manual check of
100 random rows found …"

---

## 4. GenAI usage disclosure: rewrite

The current text names only ChatGPT and still contains the drafting note "The authors should
amend this statement…". Claude Code (Anthropic) was used extensively on the code. A draft for the
group to **check and adjust so it is accurate**:

> **GenAI usage disclosure.** Claude Code (Anthropic) was used as a coding assistant throughout the
> project. It wrote and debugged most of the Python code in `src/` and `scripts/`: preprocessing,
> feature pipelines, model selection, final evaluation, bootstrap confidence intervals, ablation
> experiments, error analysis and figures. It also ran the experiments, drafted the README and
> helped draft report text. ChatGPT was used to edit the report for grammar and clarity and to
> format the LaTeX document. The authors chose the research questions, dataset and evaluation
> design from the project proposal, reviewed the code and results, and are responsible for the
> final content. All reported numbers come from the code in the project repository.

Check your course's GenAI policy before submitting: some courses require a description of
specific prompts or limit which parts may be AI-generated.

---

## 5. Smaller fixes

- **Uncited references.** [4] (Kaggle dataset), [5] (GitHub repository) and [12] (scikit-learn)
  are listed but never cited. Add "[4]" after the first mention of the dataset in the Method
  section, and a sentence such as "All models were implemented with scikit-learn [12] and
  LightGBM; code and outputs are available in the project repository [5]." If you mention
  LightGBM, add its reference from the proposal: Ke et al., NeurIPS 2017.
- **Reference [1]** (Sasse et al., *Journal of Big Data*, 2025) replaced the proposal's
  Kaufman et al. (2012). Open the DOI to confirm it resolves and that the title and authors match,
  or cite Kaufman et al. instead, which you already used in the proposal.
- **Conclusion.** "The project substantially fulfils…" and "This study develops…" say the same
  thing. Keep one of them.
- **Hypothesis wording.** Two hypotheses are supported:
  - text + composition beats either alone: 0.498 vs 0.429 and 0.402
  - frequent labels beat rare ones: 0.56 vs 0.34
  
  Say "supported" in each case so the reader sees the loop closed.
