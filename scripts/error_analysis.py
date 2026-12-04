"""Error analysis and report figures for the final (grouped-split) test predictions.

Reads reports/final_results.json and reports/test_predictions_task{1,2,3}.csv written by
final_eval.py; does not refit anything. Training-frequency counts come from dev rows only.
Writes reports/error_analysis.md and reports/figures/*.png.

    python scripts/error_analysis.py
"""

import json
import sys
from itertools import pairwise
from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

sys.stdout.reconfigure(encoding="utf-8")
ROOT = FilePath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import load_clean, split_list, task_frame
from src.modeling import label_binarizer

REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
FIGS.mkdir(exist_ok=True)

# Reference palette (dataviz skill, light mode): series 1 blue, series 2 orange; recessive chrome.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
    }
)


def rounded_bar(ax, x, h, w, color, r_px=4):
    """One path: square at the baseline, ~4px (at 200 dpi) rounded corners at the data end.
    Call after the axes limits are final; the radius is converted to data units per axis
    so the corners stay circular."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    r_disp = r_px * ax.figure.dpi / 200
    rx, ry = min(r_disp / abs(x1 - x0), w / 2), min(r_disp / abs(y1 - y0), h)
    L, R = x - w / 2, x + w / 2
    verts = [(L, 0), (L, h - ry), (L, h), (L + rx, h), (R - rx, h), (R, h), (R, h - ry), (R, 0), (L, 0)]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE3,
        Path.CURVE3,
        Path.LINETO,
        Path.CURVE3,
        Path.CURVE3,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, linewidth=0))


def save(fig, name):
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", (FIGS / name).relative_to(ROOT))


def md_table(df, floatfmt=".3f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append(
            "| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in r) + " |"
        )
    return "\n".join(lines)


df = load_clean()
final = json.loads((REPORTS / "final_results.json").read_text(encoding="utf-8"))
# 95% cluster-bootstrap intervals from `analysis_experiments.py A`; figures omit whiskers until it has run.
_ae = REPORTS / "analysis_experiments.json"
CI = json.loads(_ae.read_text(encoding="utf-8")).get("A", {}) if _ae.exists() else {}


def ci_whisker(ax, x, task, key):
    """Draw the 95% CI of a grouped-test score as a whisker; return the top of the mark."""
    c = CI.get(f"task{task}", {}).get(key)
    if not c:
        return None
    p = c["point"]
    ax.errorbar(
        x,
        p,
        yerr=[[p - c["ci_low"]], [c["ci_high"] - p]],
        fmt="none",
        ecolor=INK,
        elinewidth=1.2,
        capsize=4,
        zorder=5,
    )
    return c["ci_high"]


md = [
    "# Error analysis (grouped test split)",
    "",
    "Selected models from `final_eval.py`. Training-frequency counts use dev rows only. "
    "Figures are in `reports/figures/`.",
    "",
]

# ---------------------------------------------------------------------------
# Figure 1: grouped vs random split (leakage), one panel per task
# ---------------------------------------------------------------------------
panels = [
    (1, "macro_f1", "Task 1 · category", "macro-F1"),
    (2, "micro_f1", "Task 2 · side effects", "micro-F1"),
    (3, "r2_log", "Task 3 · price", "R² of log price"),
]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
for ax, (t, key, title, metric) in zip(axes, panels, strict=True):
    rows = {r["split"]: r for r in final[f"task{t}"] if r["role"] == "selected"}
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, 1.6)
    for i, (split, color) in enumerate((("grouped", BLUE), ("random", ORANGE))):
        v = rows[split][key]
        rounded_bar(ax, i, v, 0.62, color)
        top = ci_whisker(ax, i, t, key) if split == "grouped" else None
        ax.text(i, (top or v) + 0.025, f"{v:.2f}", ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks([0, 1], ["Grouped", "Random"])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{title}\n", linespacing=1.1)
    ax.text(0, 1.03, metric, transform=ax.transAxes, color=INK2, fontsize=9)
fig.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
    labels=["Grouped split (test ingredients unseen in training)", "Random split (leaky)"],
    loc="lower left",
    bbox_to_anchor=(0.11, 0.97),
    ncol=2,
)
fig.suptitle(
    "A random split overstates every task",
    x=0.01,
    ha="left",
    y=1.17,
    color=INK,
    fontsize=13,
    fontweight="bold",
)
if CI:
    fig.text(
        0.01, -0.06, "Whiskers: 95% CI, bootstrap over test ingredient groups.", color=INK2, fontsize=8.5
    )
save(fig, "fig1_leakage_grouped_vs_random.png")

leak = pd.DataFrame(
    [
        {
            "task": title,
            "metric": ylabel,
            "grouped": next(
                r[key] for r in final[f"task{t}"] if r["role"] == "selected" and r["split"] == "grouped"
            ),
            "random": next(
                r[key] for r in final[f"task{t}"] if r["role"] == "selected" and r["split"] == "random"
            ),
        }
        for t, key, title, ylabel in panels
    ]
)
leak["inflation"] = leak["random"] - leak["grouped"]
md += [
    "## Leakage: grouped vs random split",
    "",
    md_table(leak),
    "",
    "![](figures/fig1_leakage_grouped_vs_random.png)",
    "",
]

# ---------------------------------------------------------------------------
# Task 1: per-category F1 vs training size, confused pairs
# ---------------------------------------------------------------------------
X1, _, _ = task_frame(df, 1)
dev_counts = X1.loc[X1.split == "dev", "category"].value_counts()
p1 = pd.read_csv(REPORTS / "test_predictions_task1.csv")
cats = sorted(set(p1.category) | set(p1.predicted_category))
prec, rec, f1, sup = precision_recall_fscore_support(
    p1.category, p1.predicted_category, labels=cats, zero_division=0
)
per_cat = pd.DataFrame({"category": cats, "f1": f1, "precision": prec, "recall": rec, "test_n": sup})
per_cat["dev_n"] = per_cat.category.map(dev_counts).fillna(0).astype(int)
per_cat = per_cat[per_cat.test_n > 0]

cm = confusion_matrix(p1.category, p1.predicted_category, labels=cats)
np.fill_diagonal(cm, 0)
pairs = [(cats[i], cats[j], int(cm[i, j])) for i, j in zip(*np.nonzero(cm), strict=True)]
pairs = pd.DataFrame(pairs, columns=["true category", "predicted as", "count"]).sort_values(
    "count", ascending=False
)

size_bins = pd.cut(
    per_cat.dev_n, [0, 30, 60, 120, 10_000], labels=["< 30", "30–59", "60–119", "≥ 120"], right=False
)
by_size = (
    per_cat.groupby(size_bins, observed=True)
    .agg(categories=("f1", "size"), mean_f1=("f1", "mean"))
    .reset_index()
)
by_size = by_size.rename(columns={"dev_n": "dev products per category"})

# Errors come in whole ingredient groups: products sharing ingredients get the same features.
grp = p1.groupby("ingredient_group").correct.agg(["size", "mean"])
all_right, all_wrong = (grp["mean"] == 1), (grp["mean"] == 0)
wrong_in_dead_groups = grp.loc[all_wrong, "size"].sum() / (~p1.correct).sum()
thin = per_cat[per_cat.dev_n < 5]
md += [
    "## Task 1: therapeutic category",
    "",
    f"{len(per_cat)} categories in the test set; {int((per_cat.f1 == 0).sum())} get F1 = 0.",
    "",
    "**Errors are clustered by ingredient group.** Products with the same ingredients have near-identical "
    f"features, so a group is usually right or wrong as a whole: of {len(grp)} test ingredient groups, "
    f"{int(all_right.sum())} ({all_right.mean():.0%}) are entirely correct and {int(all_wrong.sum())} "
    f"({all_wrong.mean():.0%}) entirely wrong; the entirely-wrong groups hold {wrong_in_dead_groups:.0%} of "
    "all misclassified products. Per-category F1 therefore mostly reflects whether a few ingredient groups "
    "were recognised, and the effective sample size is the number of groups, not products.",
    "",
    f"**Categories barely present in dev.** The grouped split keeps whole ingredient groups together, so "
    f"{len(thin)} test categories have fewer than 5 dev products (e.g. "
    + ", ".join(
        f"{r.category} {r.dev_n} dev / {r.test_n} test" for r in thin.nlargest(3, "test_n").itertuples()
    )
    + "). These are close to unlearnable from the training data.",
    "",
    "**F1 by category size (dev products):**",
    "",
    md_table(by_size),
    "",
    "**Most frequent confusions:**",
    "",
    md_table(pairs.head(15)),
    "",
    "**Hardest categories (test n ≥ 10):**",
    "",
    md_table(
        per_cat[per_cat.test_n >= 10].nsmallest(10, "f1")[
            ["category", "f1", "precision", "recall", "test_n", "dev_n"]
        ]
    ),
    "",
    "**Easiest categories (test n ≥ 10):**",
    "",
    md_table(
        per_cat[per_cat.test_n >= 10].nlargest(10, "f1")[
            ["category", "f1", "precision", "recall", "test_n", "dev_n"]
        ]
    ),
    "",
]

# ---------------------------------------------------------------------------
# Task 2: per-label F1 vs label frequency
# ---------------------------------------------------------------------------
X2, _, _ = task_frame(df, 2)
mlb = label_binarizer(df)
Ydev = mlb.transform(X2.loc[X2.split == "dev", "side_effect_labels_frequent"].map(split_list))
p2 = pd.read_csv(REPORTS / "test_predictions_task2.csv").fillna("")
Yt = mlb.transform(p2.true_labels.map(split_list))
Yp = mlb.transform(p2.predicted_labels.map(split_list))
per_label = pd.DataFrame(
    {
        "label": mlb.classes_,
        "dev_n": Ydev.sum(0),
        "test_n": Yt.sum(0),
        "predicted_n": Yp.sum(0),
        "f1": f1_score(Yt, Yp, average=None, zero_division=0),
    }
)
per_label = per_label[per_label.test_n > 0]
lab_bins = pd.cut(
    per_label.dev_n,
    [0, 25, 50, 100, 200, 100_000],
    labels=["< 25", "25–49", "50–99", "100–199", "≥ 200"],
    right=False,
)
by_freq = (
    per_label.groupby(lab_bins, observed=True)
    .agg(
        labels=("f1", "size"),
        mean_f1=("f1", "mean"),
        never_predicted=("predicted_n", lambda s: int((s == 0).sum())),
    )
    .reset_index()
)
md += [
    "## Task 2: side effects",
    "",
    f"{len(per_label)} labels occur in the test set; {int((per_label.predicted_n == 0).sum())} are never predicted. "
    "Frequent labels drive micro-F1; the long tail of rare labels pulls macro-F1 down.",
    "",
    "**F1 by label frequency (dev products with the label):**",
    "",
    md_table(by_freq.rename(columns={"dev_n": "dev frequency"})),
    "",
    "**Best-predicted labels (test n ≥ 20):**",
    "",
    md_table(per_label[per_label.test_n >= 20].nlargest(10, "f1")[["label", "f1", "test_n", "dev_n"]]),
    "",
    "**Worst-predicted labels (test n ≥ 20):**",
    "",
    md_table(per_label[per_label.test_n >= 20].nsmallest(10, "f1")[["label", "f1", "test_n", "dev_n"]]),
    "",
]

# Figure 2: Task 2 per-label F1 vs training frequency, with the per-bucket mean
fig, ax = plt.subplots(figsize=(7, 3.8))
data = per_label[per_label.dev_n > 0]
ax.scatter(
    data.dev_n,
    data.f1,
    s=16,
    color=BLUE,
    alpha=0.6,
    linewidths=0.6,
    edgecolors=SURFACE,
    label="one side-effect label",
)
edges = [1, 25, 50, 100, 200, data.dev_n.max() + 1]
mids = [np.sqrt(lo * hi) for lo, hi in pairwise(edges)]
means = [data[(data.dev_n >= lo) & (data.dev_n < hi)].f1.mean() for lo, hi in pairwise(edges)]
ax.plot(mids, means, color=INK, linewidth=2, marker="o", markersize=5, label="mean F1 per frequency bucket")
ax.set_xscale("log")
ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("Dev products listing the side effect (log scale)")
ax.set_ylabel("F1 on grouped test split")
ax.set_title(
    f"Task 2 · per-label F1 (micro-F1 {final['task2'][0]['micro_f1']:.2f}, "
    f"macro-F1 {final['task2'][0]['macro_f1']:.2f})"
)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
fig.suptitle(
    "Rare side effects are predicted worst",
    x=0.01,
    ha="left",
    y=1.03,
    color=INK,
    fontsize=12.5,
    fontweight="bold",
)
save(fig, "fig2_task2_f1_vs_label_frequency.png")
md += ["![](figures/fig2_task2_f1_vs_label_frequency.png)", ""]

# ---------------------------------------------------------------------------
# Task 3: predicted vs actual price, error by dosage form, worst errors
# ---------------------------------------------------------------------------
X3, _, _ = task_frame(df, 3)
test3 = X3[X3.split == "test"].reset_index(drop=True)
p3 = pd.read_csv(REPORTS / "test_predictions_task3.csv")
assert len(p3) == len(test3) and (p3.product_name.to_numpy() == test3.product_name.to_numpy()).all()
p3["dosage_form"], p3["manufacturer"] = test3.dosage_form, test3.manufacturer
p3["abs_err"] = (p3.predicted_price - p3.price).abs()
p3["pct_err"] = p3.abs_err / p3.price * 100
p3["log_err"] = np.log1p(p3.predicted_price) - np.log1p(p3.price)

fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.scatter(p3.price, p3.predicted_price, s=12, color=BLUE, alpha=0.45, linewidths=0)
lo, hi = 1, max(p3.price.max(), p3.predicted_price.max()) * 1.3
ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.2, linestyle="--")
ax.annotate(
    "perfect prediction",
    (2, 2),
    xytext=(10, -2),
    textcoords="offset points",
    color=INK2,
    fontsize=9,
    rotation=45,
    rotation_mode="anchor",
    ha="left",
    va="top",
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("Actual price (₹, log scale)")
ax.set_ylabel("Predicted price (₹, log scale)")
r = next(r for r in final["task3"] if r["role"] == "selected" and r["split"] == "grouped")
MODEL_NAME = {"ridge": "Ridge", "lightgbm": "LightGBM", "random_forest": "Random forest"}
ax.set_title(
    f"Task 3 · {MODEL_NAME.get(r['model'], r['model'])} on grouped test split (R² log = {r['r2_log']:.2f})"
)
fig.suptitle(
    "Price predictions are pulled toward the middle",
    x=0.01,
    ha="left",
    y=1.02,
    color=INK,
    fontsize=12.5,
    fontweight="bold",
)
save(fig, "fig3_price_predicted_vs_actual.png")

band = pd.qcut(p3.price, 5, labels=["cheapest 20%", "20–40%", "40–60%", "60–80%", "priciest 20%"])
by_band = (
    p3.groupby(band, observed=True)
    .agg(
        products=("price", "size"),
        median_price=("price", "median"),
        median_pct_err=("pct_err", "median"),
        mean_log_err=("log_err", "mean"),
    )
    .reset_index()
)
by_form = (
    p3.groupby("dosage_form")
    .agg(products=("price", "size"), median_pct_err=("pct_err", "median"), mae_rupees=("abs_err", "mean"))
    .reset_index()
)
by_form = by_form[by_form.products >= 20].sort_values("median_pct_err")
md += [
    "## Task 3: price",
    "",
    "**Error by price band** (mean log error > 0 = over-predicted):",
    "",
    md_table(by_band.rename(columns={"price": "price band"})),
    "",
    "**Error by dosage form (≥ 20 test products):**",
    "",
    md_table(by_form),
    "",
    "**Largest rupee errors:**",
    "",
    md_table(
        p3.nlargest(10, "abs_err")[["product_name", "category", "price", "predicted_price", "abs_err"]], ".0f"
    ),
    "",
    "![](figures/fig3_price_predicted_vs_actual.png)",
    "",
]

# Figure 4: model vs baseline on the grouped test split
panels4 = [
    (1, "macro_f1", "Task 1 · macro-F1 ↑"),
    (2, "micro_f1", "Task 2 · micro-F1 ↑"),
    (3, "mae_log", "Task 3 · MAE log price ↓"),
]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, (t, key, title) in zip(axes, panels4, strict=True):
    rows = {r["role"]: r for r in final[f"task{t}"] if r["split"] == "grouped"}
    vals = [rows["baseline"][key], rows["selected"][key]]
    ax.set_ylim(0, max(vals) * 1.25 if t == 3 else 0.75)
    ax.set_xlim(-0.6, 1.6)
    for i, (v, color) in enumerate(zip(vals, (AXIS, BLUE), strict=True)):
        rounded_bar(ax, i, v, 0.62, color)
        top = ci_whisker(ax, i, t, key) if i == 1 else None
        ax.text(i, (top or v) + ax.get_ylim()[1] * 0.02, f"{v:.3f}", ha="center", va="bottom", color=INK)
    ax.set_xticks(
        [0, 1],
        [rows["baseline"]["model"].replace("_", " "), rows["selected"]["model"].replace("_", " ")],
        fontsize=8.5,
    )
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
fig.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=AXIS), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
    labels=["Baseline", "Selected model"],
    loc="lower right",
    bbox_to_anchor=(0.99, -0.1),
    ncol=2,
)
fig.suptitle(
    "Selected models vs simple baselines (grouped test split)",
    x=0.01,
    ha="left",
    y=1.05,
    color=INK,
    fontsize=13,
    fontweight="bold",
)
if CI:
    fig.text(
        0.01, -0.06, "Whiskers: 95% CI, bootstrap over test ingredient groups.", color=INK2, fontsize=8.5
    )
save(fig, "fig4_model_vs_baseline.png")
md += ["## Model vs baseline", "", "![](figures/fig4_model_vs_baseline.png)", ""]

# ---------------------------------------------------------------------------
# Figure 5: Task 1 confusion matrix (categories spanning the most ingredient groups)
# ---------------------------------------------------------------------------
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
TOP_N = 15
# Rank by number of distinct test ingredient groups: most large categories hold a single group, which
# is all right or all wrong (see above), so they show nothing about which categories get confused.
top = (
    p1.groupby("category").ingredient_group.nunique().sort_values(ascending=False, kind="stable").head(TOP_N)
).index.tolist()
sub = p1[p1.category.isin(top)]
pred_top = sub.predicted_category.where(sub.predicted_category.isin(top), "other category")
cm_labels = [*top, "other category"]
cm5 = confusion_matrix(sub.category, pred_top, labels=cm_labels)[:TOP_N]  # rows: true top-N only
cm5_norm = cm5 / cm5.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(9.2, 7.4))
ax.grid(False)
ax.pcolormesh(cm5_norm, cmap=SEQ_BLUE, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=1.5)
for i in range(cm5.shape[0]):
    for j in range(cm5.shape[1]):
        if cm5_norm[i, j] >= 0.05:
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{cm5_norm[i, j] * 100:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color=SURFACE if cm5_norm[i, j] >= 0.55 else INK,
            )
short = [lab if len(lab) <= 34 else lab[:32] + "…" for lab in cm_labels]
ax.set_xticks(np.arange(len(cm_labels)) + 0.5, short, rotation=60, ha="right", fontsize=7.5)
ax.set_yticks(
    np.arange(TOP_N) + 0.5,
    [f"{lab} (n={n})" for lab, n in zip(short[:TOP_N], cm5.sum(1), strict=True)],
    fontsize=7.5,
)
ax.invert_yaxis()
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Predicted category")
ax.set_ylabel("True category")
ax.set_title(f"Task 1 · {TOP_N} categories with the most test ingredient groups; cell = % of row")
fig.suptitle(
    "Confusion matrix of the category classifier (grouped test split)",
    x=0.01,
    ha="left",
    y=0.95,
    color=INK,
    fontsize=12.5,
    fontweight="bold",
)
save(fig, "fig5_task1_confusion_matrix.png")
diag5 = np.diag(cm5_norm[:, :TOP_N])
errors5 = cm5.sum() - np.trace(cm5[:, :TOP_N])
md += [
    "## Task 1: confusion matrix",
    "",
    f"Rows are the {TOP_N} test categories spanning the most ingredient groups ({len(sub)} of {len(p1)} test products); "
    "predictions outside these categories are pooled as 'other category'. Cells are row percentages, "
    f"so the diagonal is per-category recall (mean {diag5.mean():.3f} over these rows). "
    f"{cm5[:, TOP_N].sum()} of their {errors5} errors go to a category outside the top {TOP_N}.",
    "",
    "![](figures/fig5_task1_confusion_matrix.png)",
    "",
]

# ---------------------------------------------------------------------------
# Figure 6: Task 3 residuals (log scale) against actual price
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(p3.price, p3.log_err, s=12, color=BLUE, alpha=0.4, linewidths=0, label="Test product")
edges = np.quantile(p3.price, np.linspace(0, 1, 11))
mids, meds = [], []
for a, b in pairwise(edges):
    m = (p3.price >= a) & (p3.price <= b)
    mids.append(float(np.exp(np.log(p3.price[m]).median())))
    meds.append(float(p3.log_err[m].median()))
ax.plot(
    mids, meds, color=ORANGE, linewidth=2, marker="o", markersize=5, label="Median residual per price decile"
)
ax.axhline(0, color=INK2, linewidth=1.2, linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Actual price (₹, log scale)")
ax.set_ylabel("Residual: log(1+pred) − log(1+actual)")
ax.set_title("Task 3 · residuals on grouped test split (> 0 = over-predicted)")
ax.legend(loc="lower left")
fig.suptitle(
    "Cheap products are over-predicted, expensive ones under-predicted",
    x=0.01,
    ha="left",
    y=1.02,
    color=INK,
    fontsize=12.5,
    fontweight="bold",
)
save(fig, "fig6_price_residuals.png")
md += [
    "## Task 3: residuals",
    "",
    "Median log residual per price decile, cheapest to priciest: "
    + ", ".join(f"{v:+.2f}" for v in meds)
    + ".",
    "",
    "![](figures/fig6_price_residuals.png)",
    "",
]

(REPORTS / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")
print("saved reports/error_analysis.md")
