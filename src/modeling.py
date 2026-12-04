"""
Candidate models, baselines and metrics for the three tasks.

Used by scripts/select_models.py (grouped CV on dev rows) and scripts/final_eval.py
(one-off test evaluation). Features always come from
`build_preprocessor(task, feature_set=...)`, fitted on the training rows only.

Primary metrics (used for model selection):
  Task 1  macro-F1 over categories
  Task 2  micro-F1 over the frequent side-effect labels
  Task 3  MAE of log(1 + price); MAE in rupees is reported alongside but is dominated
          by a handful of very expensive products, so it is a poor selection criterion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from src.features import split_list

PRIMARY = {1: "macro_f1", 2: "micro_f1", 3: "mae_log"}
HIGHER_IS_BETTER = {1: True, 2: True, 3: False}


# ----------------------------------------------------------------------------
# Label space for task 2
# ----------------------------------------------------------------------------
def label_binarizer(df: pd.DataFrame) -> MultiLabelBinarizer:
    """Fixed label space: the frequent side-effect labels chosen in preprocessing from
    label counts only. Using a fixed space means a label that never occurs in a training
    fold still counts as missed in validation, instead of being silently dropped."""
    labels = sorted(
        {lab for s in df.loc[df.task2_keep, "side_effect_labels_frequent"] for lab in split_list(s)}
    )
    return MultiLabelBinarizer(classes=labels).fit([labels])


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
class TopKLabels(BaseEstimator):
    """Task 2 baseline: predict the k most frequent training labels for every product,
    k = median number of labels per training product."""

    def fit(self, X, Y):
        Y = np.asarray(Y)
        self.k_ = max(1, int(np.median(Y.sum(1))))
        self.top_ = np.argsort(-Y.sum(0))[: self.k_]
        self.n_labels_ = Y.shape[1]
        return self

    def predict(self, X):
        out = np.zeros((X.shape[0], self.n_labels_), dtype=int)
        out[:, self.top_] = 1
        return out


class GroupMedianRegressor(BaseEstimator, RegressorMixin):
    """Task 3 baseline: median log-price of the product's category in the training rows
    (global median for categories not seen in training). Needs the raw `category`
    column, so it is passed the raw frame instead of the feature matrix."""

    def fit(self, frame, y):
        s = pd.Series(np.asarray(y), index=frame.index)
        self.medians_ = s.groupby(frame["category"]).median().to_dict()
        self.global_ = float(np.median(y))
        return self

    def predict(self, frame):
        return frame["category"].map(self.medians_).fillna(self.global_).to_numpy(dtype=float)


# ----------------------------------------------------------------------------
# Thresholded multi-label wrapper for task 2
# ----------------------------------------------------------------------------
class ThresholdedOvR(BaseEstimator, ClassifierMixin):
    """One-vs-rest classifier with a global decision threshold and a top-1 fallback
    (every catalogue product lists at least one side effect, so an empty prediction is
    always wrong). Columns with no positive training example are predicted as 0."""

    def __init__(self, estimator, threshold: float = 0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, Y):
        Y = np.asarray(Y)
        self.active_ = Y.sum(0) > 0
        self.n_labels_ = Y.shape[1]
        self.ovr_ = OneVsRestClassifier(clone(self.estimator), n_jobs=-1).fit(X, Y[:, self.active_])
        return self

    def scores(self, X):
        """Probability (or decision value) for every label; -inf for inactive labels."""
        est = self.ovr_
        s = (
            est.predict_proba(X)
            if hasattr(est, "predict_proba") and hasattr(self.estimator, "predict_proba")
            else est.decision_function(X)
        )
        full = np.full((X.shape[0], self.n_labels_), -np.inf)
        full[:, self.active_] = s
        return full

    def predict_from_scores(self, S, threshold=None):
        t = self.threshold if threshold is None else threshold
        pred = (S >= t).astype(int)
        empty = pred.sum(1) == 0
        pred[empty, S[empty].argmax(1)] = 1
        return pred

    def predict(self, X):
        return self.predict_from_scores(self.scores(X))


# ----------------------------------------------------------------------------
# Candidate grids. Each entry: (name, params-for-report, estimator factory, extra)
# For task 2, `thresholds` are scored from one fit per fold (the threshold does not
# change the fitted model), so they cost nothing extra.
# ----------------------------------------------------------------------------
def candidates(task: int):
    if task == 1:
        c = [("majority", {}, lambda: DummyClassifier(strategy="most_frequent"))]
        for C in (3, 10):
            c.append(
                (
                    "logreg",
                    {"C": C},
                    lambda C=C: LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
                )
            )
        for C in (0.1, 0.3, 1.0):
            c.append(
                ("linear_svm", {"C": C}, lambda C=C: LinearSVC(C=C, class_weight="balanced", max_iter=5000))
            )
        return c
    if task == 2:
        c = [("top_k_frequent", {}, lambda: TopKLabels())]
        for C in (1, 4):
            c.append(
                (
                    "ovr_logreg",
                    {"C": C, "thresholds": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]},
                    lambda C=C: ThresholdedOvR(LogisticRegression(C=C, max_iter=1000)),
                )
            )
        for C in (0.1, 0.3):
            c.append(
                (
                    "ovr_linear_svm",
                    {"C": C, "thresholds": [-0.6, -0.5, -0.4, -0.3, -0.2, 0.0]},
                    lambda C=C: ThresholdedOvR(LinearSVC(C=C, max_iter=5000)),
                )
            )
        return c
    if task == 3:
        c = [("category_median", {}, lambda: GroupMedianRegressor())]
        for a in (1, 3, 10, 30):
            c.append(("ridge", {"alpha": a}, lambda a=a: Ridge(alpha=a)))
        c.append(
            (
                "random_forest",
                {"n_estimators": 300, "max_features": 0.2, "min_samples_leaf": 2},
                lambda: RandomForestRegressor(
                    n_estimators=300, max_features=0.2, min_samples_leaf=2, n_jobs=-1, random_state=0
                ),
            )
        )
        c.append(
            (
                "svd_hist_gbm",
                {"svd": 150, "learning_rate": 0.05, "max_iter": 500},
                lambda: make_pipeline(
                    TruncatedSVD(150, random_state=0),
                    HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, random_state=0),
                ),
            )
        )
        # LightGBM works on the sparse feature matrix directly (no SVD step needed).
        for n_est, lr in ((600, 0.05), (1500, 0.02)):
            c.append(
                (
                    "lightgbm",
                    {"n_estimators": n_est, "learning_rate": lr, "num_leaves": 31},
                    lambda n_est=n_est, lr=lr: LGBMRegressor(
                        n_estimators=n_est,
                        learning_rate=lr,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.5,
                        reg_lambda=1.0,
                        random_state=0,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                )
            )
        return c
    raise ValueError(task)


def make_estimator(task: int, name: str, params: dict):
    """Rebuild a candidate from its report entry (used by final_eval)."""
    for n, p, factory in candidates(task):
        if n == name and {k: v for k, v in p.items() if k != "thresholds"} == {
            k: v for k, v in params.items() if k != "threshold"
        }:
            est = factory()
            if "threshold" in params:
                est.set_params(threshold=params["threshold"])
            return est
    raise KeyError(f"no candidate {name} {params} for task {task}")


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def metrics(task: int, y_true, y_pred) -> dict:
    if task == 1:
        return {
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
        }
    if task == 2:
        kw = {"zero_division": 0}
        # Macro-F1 over labels that occur in this evaluation set. Labels with no true and no
        # predicted instance have undefined F1; zero_division=0 would score them 0 and
        # deflate the average by the share of labels absent from the set.
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        present = np.flatnonzero(y_true.sum(0) > 0)
        return {
            "micro_f1": f1_score(y_true, y_pred, average="micro", **kw),
            "macro_f1": f1_score(y_true, y_pred, average="macro", labels=present, **kw),
            "samples_f1": f1_score(y_true, y_pred, average="samples", **kw),
            "micro_precision": precision_score(y_true, y_pred, average="micro", **kw),
            "micro_recall": recall_score(y_true, y_pred, average="micro", **kw),
        }
    p_true, p_pred = np.expm1(y_true), np.expm1(y_pred)
    return {
        "mae_log": mean_absolute_error(y_true, y_pred),
        "r2_log": r2_score(y_true, y_pred),
        "mae_rupees": mean_absolute_error(p_true, p_pred),
        "median_ae_rupees": median_absolute_error(p_true, p_pred),
        "median_pct_error": float(np.median(np.abs(p_pred - p_true) / p_true) * 100),
    }
