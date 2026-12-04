# Error analysis (grouped test split)

Selected models from `final_eval.py`. Training-frequency counts use dev rows only. Figures are in `reports/figures/`.

## Leakage: grouped vs random split

| task | metric | grouped | random | inflation |
|---|---|---|---|---|
| Task 1 · category | macro-F1 | 0.542 | 0.970 | 0.428 |
| Task 2 · side effects | micro-F1 | 0.593 | 0.957 | 0.364 |
| Task 3 · price | R² of log price | 0.459 | 0.788 | 0.329 |

![](figures/fig1_leakage_grouped_vs_random.png)

## Task 1: therapeutic category

154 categories in the test set; 45 get F1 = 0.

**Errors are clustered by ingredient group.** Products with the same ingredients have near-identical features, so a group is usually right or wrong as a whole: of 242 test ingredient groups, 150 (62%) are entirely correct and 85 (35%) entirely wrong; the entirely-wrong groups hold 89% of all misclassified products. Per-category F1 therefore mostly reflects whether a few ingredient groups were recognised, and the effective sample size is the number of groups, not products.

**Categories barely present in dev.** The grouped split keeps whole ingredient groups together, so 4 test categories have fewer than 5 dev products (e.g. Anti Ulcerants Prostaglandins 0 dev / 40 test, Thyroid Preparation 0 dev / 39 test, Pancreatic Enzymes 2 dev / 37 test). These are close to unlearnable from the training data.

**F1 by category size (dev products):**

| dev products per category | categories | mean_f1 |
|---|---|---|
| < 30 | 52 | 0.472 |
| 30–59 | 102 | 0.604 |

**Most frequent confusions:**

| true category | predicted as | count |
|---|---|---|
| Anti Ulcerants Prostaglandins | Other Sex Hormones And Similar Products | 40 |
| Thyroid Preparation | Drugs Used In Alcohol Dependence | 39 |
| All Other Therapeutic Products | Androgens Excluding G3 E G3 F | 36 |
| Pancreatic Enzymes | Hepatic Protectors Lipotropics | 35 |
| Respiratory Stimulants | Standard Solutions | 25 |
| Systemic Corticosteroids Plain | Eye Ear Corticosteroids | 25 |
| Broad Spectrum Penicillins | Cephalosporins | 22 |
| Antacids Antiflatulents And Carminatives | Serotonin Antagonist Antiemetics Antinauseants | 21 |
| Antidotes | Cephalosporins | 17 |
| Other Antiemetics And Antinauseants | Tetracyclines And Combinations | 16 |
| Anti Smoking Products | B Complex | 15 |
| All Other Cns Drugs | Nootropics | 15 |
| Antifibrinolytics | Non Narcotics And Anti Pyretics | 14 |
| Other Antibacterials | Macrolides And Similar Types | 14 |
| Systemic Agents For Fungal Infections | Eye Ear Anti Infectives | 14 |

**Hardest categories (test n ≥ 10):**

| category | f1 | precision | recall | test_n | dev_n |
|---|---|---|---|---|---|
| All Other Cns Drugs | 0.000 | 0.000 | 0.000 | 15 | 25 |
| All Other Therapeutic Products | 0.000 | 0.000 | 0.000 | 36 | 3 |
| Amebicides | 0.000 | 0.000 | 0.000 | 13 | 27 |
| Antacids Antiflatulents And Carminatives | 0.000 | 0.000 | 0.000 | 21 | 18 |
| Anti Depressants And Mood Stabilisers | 0.000 | 0.000 | 0.000 | 10 | 30 |
| Anti Smoking Products | 0.000 | 0.000 | 0.000 | 15 | 24 |
| Anti Ulcerants Prostaglandins | 0.000 | 0.000 | 0.000 | 40 | 0 |
| Antidotes | 0.000 | 0.000 | 0.000 | 17 | 23 |
| Antifibrinolytics | 0.000 | 0.000 | 0.000 | 14 | 26 |
| Antivertigo Products | 0.000 | 0.000 | 0.000 | 13 | 26 |

**Easiest categories (test n ≥ 10):**

| category | f1 | precision | recall | test_n | dev_n |
|---|---|---|---|---|---|
| Ace Inhibitors Combined With Diuretics | 1.000 | 1.000 | 1.000 | 21 | 18 |
| Ace Inhibitors Plain | 1.000 | 1.000 | 1.000 | 20 | 16 |
| Anabolic Hormones Systemic | 1.000 | 1.000 | 1.000 | 33 | 7 |
| Angiotensin Ii Antagonists Ace Inhibitors | 1.000 | 1.000 | 1.000 | 18 | 22 |
| Anti Ulcerants H2 Antagonists | 1.000 | 1.000 | 1.000 | 27 | 11 |
| Antigrowth Hormones | 1.000 | 1.000 | 1.000 | 29 | 11 |
| Calcium Products | 1.000 | 1.000 | 1.000 | 10 | 30 |
| Conventional Antipsychotics | 1.000 | 1.000 | 1.000 | 10 | 28 |
| Drugs For Treatment Of Lepra | 1.000 | 1.000 | 1.000 | 12 | 28 |
| Erectile Dysfunction Products | 1.000 | 1.000 | 1.000 | 21 | 19 |

## Task 2: side effects

202 labels occur in the test set; 50 are never predicted. Frequent labels drive micro-F1; the long tail of rare labels pulls macro-F1 down.

**F1 by label frequency (dev products with the label):**

| dev frequency | labels | mean_f1 | never_predicted |
|---|---|---|---|
| < 25 | 50 | 0.337 | 28 |
| 25–49 | 40 | 0.335 | 14 |
| 50–99 | 50 | 0.399 | 7 |
| 100–199 | 28 | 0.462 | 1 |
| ≥ 200 | 34 | 0.563 | 0 |

**Best-predicted labels (test n ≥ 20):**

| label | f1 | test_n | dev_n |
|---|---|---|---|
| electrolyte imbalance | 1.000 | 21 | 13 |
| glucose intolerance | 1.000 | 27 | 62 |
| increased blood lipid level | 1.000 | 21 | 30 |
| menorrhagia | 1.000 | 40 | 18 |
| uterine contractions | 1.000 | 40 | 24 |
| decreased blood pressure | 0.967 | 78 | 261 |
| dry skin | 0.898 | 22 | 92 |
| loss of appetite | 0.861 | 110 | 392 |
| taste change | 0.808 | 108 | 225 |
| heartburn | 0.797 | 62 | 174 |

**Worst-predicted labels (test n ≥ 20):**

| label | f1 | test_n | dev_n |
|---|---|---|---|
| agitation | 0.000 | 23 | 73 |
| back pain | 0.000 | 29 | 93 |
| breast enlargement | 0.000 | 54 | 12 |
| breast enlargement in male | 0.000 | 33 | 3 |
| cramps | 0.000 | 40 | 16 |
| double vision | 0.000 | 29 | 14 |
| dry cough | 0.000 | 20 | 0 |
| hallucination | 0.000 | 28 | 19 |
| increased glucose level in blood | 0.000 | 40 | 37 |
| increased risk of infection | 0.000 | 22 | 7 |

![](figures/fig2_task2_f1_vs_label_frequency.png)

## Task 3: price

**Error by price band** (mean log error > 0 = over-predicted):

| price band | products | median_price | median_pct_err | mean_log_err |
|---|---|---|---|---|
| cheapest 20% | 246 | 25.000 | 173.791 | 0.992 |
| 20–40% | 245 | 66.940 | 49.013 | 0.312 |
| 40–60% | 246 | 118.385 | 32.935 | 0.062 |
| 60–80% | 245 | 196.560 | 39.780 | -0.112 |
| priciest 20% | 246 | 633.250 | 56.355 | -0.950 |

**Error by dosage form (≥ 20 test products):**

| dosage_form | products | median_pct_err | mae_rupees |
|---|---|---|---|
| cream | 20 | 29.340 | 32.894 |
| gel | 26 | 34.248 | 327.800 |
| eye/ear drops | 52 | 46.625 | 62.414 |
| tablet | 620 | 48.716 | 294.161 |
| capsule | 100 | 51.351 | 403.287 |
| syrup | 28 | 53.098 | 64.420 |
| injection | 251 | 64.038 | 2615.802 |

**Largest rupee errors:**

| product_name | category | price | predicted_price | abs_err |
|---|---|---|---|---|
| Keytruda Injection | All Other Antineoplastics | 236500 | 16034 | 220466 |
| Sandostatin LAR 30mg Injection | Antigrowth Hormones | 70448 | 480 | 69968 |
| Xeljanz 5mg Tablet | Products For Treatment Of Rheumatoid Arthritis | 61344 | 1207 | 60137 |
| Sandostatin LAR 10mg Injection | Antigrowth Hormones | 46114 | 414 | 45700 |
| Macugen 0.3mg Infusion | Ocular Antineovascularisation Products | 39571 | 791 | 38781 |
| Vivitra 440mg Injection | All Other Antineoplastics | 53634 | 15920 | 37714 |
| Sandostatin LAR 20mg Injection | Antigrowth Hormones | 32310 | 454 | 31856 |
| Pamorelin LA 22.5mg Injection | Gonadotrophin Releasing Hormones Not Used As Cytostatics | 31409 | 1262 | 30147 |
| Enbrol 25mg Injection | Specific Anti Rheumatic Agents Systemic | 24429 | 186 | 24243 |
| Dysport 500IU Injection | Antitoxic Sera | 24624 | 607 | 24017 |

![](figures/fig3_price_predicted_vs_actual.png)

## Model vs baseline

![](figures/fig4_model_vs_baseline.png)

## Task 1: confusion matrix

Rows are the 15 test categories spanning the most ingredient groups (105 of 1404 test products); predictions outside these categories are pooled as 'other category'. Cells are row percentages, so the diagonal is per-category recall (mean 0.783 over these rows). 21 of their 24 errors go to a category outside the top 15.

![](figures/fig5_task1_confusion_matrix.png)

## Task 3: residuals

Median log residual per price decile, cheapest to priciest: +1.29, +0.55, +0.33, +0.14, +0.11, +0.02, -0.04, -0.27, -0.42, -1.33.

![](figures/fig6_price_residuals.png)
