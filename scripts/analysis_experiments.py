"""Analysis experiments run after the final models were frozen.

None of these change the selected models. Experiments B-D train on dev rows only
(grouped 5-fold CV); experiment A reuses the saved test predictions without refitting.

  A. Cluster-bootstrap 95% CIs for the grouped test scores, resampling ingredient groups
     (errors are correlated within a group, so resampling products would understate
     uncertainty).
  B. Feature ablation with each task's selected model: drop one feature block at a time.
     For task 1 this includes text-only vs composition-only.
  C. Task 2 leakage check: train on the full description (side-effect sentences kept)
     instead of `desc_no_se`.
  D. Task 2 logistic regression with the threshold grid extended below 0.2, where the
     original grid's optimum sat at its edge.
  E. Task 1 top-k accuracy (k = 1, 3, 5) of the frozen selected model on CV and on the
     grouped test split (a new metric for the same model; nothing is retuned).

Writes reports/analysis_experiments.json and reports/analysis_experiments.md.

    python scripts/analysis_experiments.py            # all (~30-40 min)
    python scripts/analysis_experiments.py A C        # selected experiments
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_preprocessor, fold_indices, load_clean, split_list, task_frame
from src.modeling import PRIMARY, ThresholdedOvR, label_binarizer, make_estimator, metrics

REPORTS = ROOT / "reports"
OUT_JSON = REPORTS / "analysis_experiments.json"
SVM_THRESHOLDS = [-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0]
SELECTED = json.loads((REPORTS / "selected_models.json").read_text(encoding="utf-8"))
df = load_clean()


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Shared CV runner
# ---------------------------------------------------------------------------
def dev_data(task):
    X, y, _ = task_frame(df, task, grouped=True)
    dev = (X["split"] == "dev").to_numpy()
    Xd = X[dev].reset_index(drop=True)
    if task == 2:
        yd = label_binarizer(df).transform(Xd["side_effect_labels_frequent"].map(split_list))
    else:
        yd = np.asarray(y)[dev]
    return X, Xd, yd


def cv(task, make_pre, make_model, thresholds=None):
    """Mean/SD of every metric over the grouped dev folds. For thresholded task-2 models,
    every threshold is scored from one fit per fold and the best mean is reported."""
    X, Xd, yd = dev_data(task)
    per_t = {}
    for tr, va in fold_indices(X):
        pre = make_pre()
        Ftr = pre.fit_transform(Xd.iloc[tr], yd[tr] if task == 3 else None)
        Fva = pre.transform(Xd.iloc[va])
        m = make_model().fit(Ftr, yd[tr])
        if isinstance(m, ThresholdedOvR):
            S = m.scores(Fva)
            for t in thresholds:
                per_t.setdefault(t, []).append(metrics(task, yd[va], m.predict_from_scores(S, t)))
        else:
            per_t.setdefault(None, []).append(metrics(task, yd[va], m.predict(Fva)))
    sign = 1 if task in (1, 2) else -1
    best_t = max(per_t, key=lambda t: sign * np.mean([f[PRIMARY[task]] for f in per_t[t]]))
    folds = per_t[best_t]
    out = {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}
    out.update({f"{k}_std": float(np.std([f[k] for f in folds])) for k in folds[0]})
    out["folds"] = [f[PRIMARY[task]] for f in folds]
    if best_t is not None:
        out["threshold"] = best_t
        out["threshold_curve"] = {
            str(t): float(np.mean([f[PRIMARY[task]] for f in v])) for t, v in per_t.items()
        }
    return out


def selected_model(task):
    s = SELECTED[f"task{task}"]
    return lambda: make_estimator(task, s["model"], s["params"])


def without(task, *names, text_col=None):
    def make():
        pre = build_preprocessor(task, feature_set="extended")
        pre.transformers = [
            (n, clone(t), c if not (n == "text" and text_col) else text_col)
            for n, t, c in pre.transformers
            if n not in names
        ]
        return pre

    return make


# ---------------------------------------------------------------------------
# A. Cluster bootstrap CIs on the saved grouped test predictions
# ---------------------------------------------------------------------------
def exp_a(n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    mlb = label_binarizer(df)
    preds = {t: pd.read_csv(REPORTS / f"test_predictions_task{t}.csv").fillna("") for t in (1, 2, 3)}
    out = {}
    for t, p in preds.items():
        if t == 1:
            yt, yp = p.category.to_numpy(), p.predicted_category.to_numpy()
        elif t == 2:
            yt, yp = (
                mlb.transform(p.true_labels.map(split_list)),
                mlb.transform(p.predicted_labels.map(split_list)),
            )
        else:
            yt, yp = np.log1p(p.price.to_numpy()), np.log1p(p.predicted_price.to_numpy())
        groups = p.ingredient_group.to_numpy()
        uniq = np.unique(groups)
        idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
        point = metrics(t, yt, yp)
        keys = {
            1: ["macro_f1", "accuracy"],
            2: ["micro_f1", "macro_f1"],
            3: ["mae_log", "r2_log", "median_pct_error"],
        }[t]
        samples = {k: [] for k in keys}
        for _ in range(n_boot):
            idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
            m = metrics(t, yt[idx], yp[idx])
            for k in keys:
                samples[k].append(m[k])
        out[f"task{t}"] = {
            "n_products": len(yt),
            "n_groups": len(uniq),
            **{
                k: {
                    "point": float(point[k]),
                    "ci_low": float(np.percentile(v, 2.5)),
                    "ci_high": float(np.percentile(v, 97.5)),
                }
                for k, v in samples.items()
            },
        }
        log(
            f"A task {t}: "
            + ", ".join(
                f"{k} {point[k]:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
                for k, v in samples.items()
            )
        )
    return out


# ---------------------------------------------------------------------------
# B. Feature ablation with the selected model
# ---------------------------------------------------------------------------
ABLATIONS = {
    1: [
        ("all extended features", ()),
        ("text only (base)", ("ingredient_stems", "strength_units", "dosage_form")),
        ("composition only (no text)", ("text",)),
        ("- ingredient stems", ("ingredient_stems",)),
        ("- strength units", ("strength_units",)),
        ("- dosage form", ("dosage_form",)),
    ],
    2: [
        ("all extended features", ()),
        ("base", ("ingredient_stems", "strength_units", "dosage_form")),
        ("- text", ("text",)),
        ("- ingredient stems", ("ingredient_stems",)),
        ("- strength units", ("strength_units",)),
        ("- dosage form", ("dosage_form",)),
    ],
    3: [
        ("all extended features", ()),
        ("base", ("ingredient_stems", "strength_units", "manufacturer_te", "manufacturer_size")),
        ("- ingredient stems", ("ingredient_stems",)),
        ("- strength units", ("strength_units",)),
        ("- manufacturer target encoding", ("manufacturer_te",)),
        ("- manufacturer size", ("manufacturer_size",)),
        ("- category", ("category",)),
    ],
}


def exp_b():
    out = {}
    for t, rows in ABLATIONS.items():
        out[f"task{t}"] = []
        for label, drop in rows:
            t0 = time.time()
            r = cv(t, without(t, *drop), selected_model(t), SVM_THRESHOLDS if t == 2 else None)
            out[f"task{t}"].append({"features": label, "dropped": list(drop), **r})
            log(
                f"B task {t} {label:34s} {PRIMARY[t]} {r[PRIMARY[t]]:.4f} ± {r[PRIMARY[t] + '_std']:.4f} "
                f"({time.time() - t0:.0f}s)"
            )
    return out


# ---------------------------------------------------------------------------
# C. Task 2 with side-effect sentences left in the description
# ---------------------------------------------------------------------------
def exp_c():
    out = {}
    for label, col in (("desc_no_se (used)", None), ("desc_clean (side-effect text kept)", "desc_clean")):
        t0 = time.time()
        r = cv(2, without(2, text_col=col), selected_model(2), SVM_THRESHOLDS)
        out[label] = r
        log(
            f"C {label:36s} micro_f1 {r['micro_f1']:.4f} ± {r['micro_f1_std']:.4f} "
            f"macro_f1 {r['macro_f1']:.4f} ({time.time() - t0:.0f}s)"
        )
    return out


# ---------------------------------------------------------------------------
# D. Task 2 logistic regression with an extended threshold grid
# ---------------------------------------------------------------------------
def exp_d():
    out = {}
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    for C in (1, 4):
        t0 = time.time()
        r = cv(2, without(2), lambda C=C: ThresholdedOvR(LogisticRegression(C=C, max_iter=1000)), thresholds)
        out[f"C={C}"] = r
        log(
            f"D ovr_logreg C={C} best threshold {r['threshold']} micro_f1 {r['micro_f1']:.4f} ± "
            f"{r['micro_f1_std']:.4f} curve {r['threshold_curve']} ({time.time() - t0:.0f}s)"
        )
    return out


# ---------------------------------------------------------------------------
# E. Task 1 top-k accuracy of the frozen selected model (CV and grouped test)
# ---------------------------------------------------------------------------
def topk(model, F, y, ks=(1, 3, 5)):
    order = np.argsort(-model.decision_function(F), axis=1)
    ranked = model.classes_[order]
    return {f"top{k}": float(np.mean([y[i] in ranked[i, :k] for i in range(len(y))])) for k in ks}


def exp_e():
    X, Xd, yd = dev_data(1)
    folds = []
    for tr, va in fold_indices(X):
        pre = build_preprocessor(1, feature_set="extended")
        m = selected_model(1)().fit(pre.fit_transform(Xd.iloc[tr]), yd[tr])
        folds.append(topk(m, pre.transform(Xd.iloc[va]), yd[va]))
    cv_res = {
        k: {"mean": float(np.mean([f[k] for f in folds])), "std": float(np.std([f[k] for f in folds]))}
        for k in folds[0]
    }
    # Frozen model refitted on all dev rows, as in final_eval.py; a new metric, no retuning.
    test = (X["split"] == "test").to_numpy()
    pre = build_preprocessor(1, feature_set="extended")
    m = selected_model(1)().fit(pre.fit_transform(Xd), yd)
    test_res = topk(m, pre.transform(X[test]), np.asarray(X.loc[test, "category"]))
    log(
        "E task 1 "
        + ", ".join(
            f"{k}: CV {cv_res[k]['mean']:.3f} ± {cv_res[k]['std']:.3f}, test {test_res[k]:.3f}"
            for k in cv_res
        )
    )
    return {"cv": cv_res, "test": test_res}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_md(res):
    md = [
        "# Analysis experiments",
        "",
        "Run after the final models were frozen; none of them changed the selected models. "
        "B–D use grouped 5-fold CV on dev rows only; A resamples the saved grouped test predictions.",
        "",
    ]
    if "A" in res:
        md += [
            "## A. 95% confidence intervals for the grouped test scores",
            "",
            "Cluster bootstrap over ingredient groups (1,000 resamples).",
            "",
            "| task | products | groups | metric | test | 95% CI |",
            "|---|---|---|---|---|---|",
        ]
        for t, r in res["A"].items():
            for k, v in r.items():
                if isinstance(v, dict):
                    md.append(
                        f"| {t} | {r['n_products']} | {r['n_groups']} | {k} | {v['point']:.3f} | "
                        f"[{v['ci_low']:.3f}, {v['ci_high']:.3f}] |"
                    )
        md.append("")
    if "B" in res:
        md += ["## B. Feature ablation (selected model, grouped CV)", ""]
        for t, rows in res["B"].items():
            key = PRIMARY[int(t[-1])]
            ref = rows[0][key]
            md += [f"### {t}", "", f"| features | {key} | Δ vs all | folds |", "|---|---|---|---|"]
            for r in rows:
                md.append(
                    f"| {r['features']} | {r[key]:.3f} ± {r[key + '_std']:.3f} | {r[key] - ref:+.3f} | "
                    + ", ".join(f"{f:.3f}" for f in r["folds"])
                    + " |"
                )
            md.append("")
    if "C" in res:
        md += [
            "## C. Task 2 with side-effect sentences kept in the description",
            "",
            "| text input | micro_f1 | macro_f1 | threshold |",
            "|---|---|---|---|",
        ]
        for label, r in res["C"].items():
            md.append(
                f"| {label} | {r['micro_f1']:.3f} ± {r['micro_f1_std']:.3f} | "
                f"{r['macro_f1']:.3f} ± {r['macro_f1_std']:.3f} | {r['threshold']} |"
            )
        md.append("")
    if "D" in res:
        md += [
            "## D. Task 2 logistic regression, extended threshold grid",
            "",
            "| setting | best threshold | micro_f1 | threshold curve (mean micro_f1) |",
            "|---|---|---|---|",
        ]
        for label, r in res["D"].items():
            curve = ", ".join(f"{t}: {v:.3f}" for t, v in r["threshold_curve"].items())
            md.append(
                f"| {label} | {r['threshold']} | {r['micro_f1']:.3f} ± {r['micro_f1_std']:.3f} | {curve} |"
            )
        md.append("")
    if "E" in res:
        md += [
            "## E. Task 1 top-k accuracy (frozen selected model)",
            "",
            "| k | grouped CV | grouped test |",
            "|---|---|---|",
        ]
        for k, v in res["E"]["cv"].items():
            md.append(f"| {k} | {v['mean']:.3f} ± {v['std']:.3f} | {res['E']['test'][k]:.3f} |")
        md.append("")
    (REPORTS / "analysis_experiments.md").write_text("\n".join(md), encoding="utf-8")


def main(which):
    res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    for name, fn in (("A", exp_a), ("C", exp_c), ("D", exp_d), ("B", exp_b), ("E", exp_e)):
        if name in which:
            res[name] = fn()
            OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")  # save after each experiment
    write_md(res)
    log("saved reports/analysis_experiments.{json,md}")


if __name__ == "__main__":
    main({a.upper() for a in sys.argv[1:]} or {"A", "B", "C", "D", "E"})
