"""Sanity checks for the processed data and feature pipelines.

Not the project's experiments: it fits one quick model per task on the 5
grouped dev folds (and the random folds) only to show that the pipeline runs
end to end without leakage errors. Run from the repo root:

    python scripts/smoke_test.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which lacks ₹
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_preprocessor, fit_label_binarizer, fold_indices, load_clean, task_frame

df = load_clean()

# ---- data checks -------------------------------------------------------------
assert df["product_name"].notna().all()
assert not (
    set(df.loc[df.split == "dev", "ingredient_group"]) & set(df.loc[df.split == "test", "ingredient_group"])
)
assert (df.loc[df.split == "dev", "fold"] >= 0).all() and (df.loc[df.split == "test", "fold"] == -1).all()
for f in range(5):  # groups never straddle dev folds
    a = set(df.loc[df.fold == f, "ingredient_group"])
    b = set(df.loc[(df.fold != f) & (df.split == "dev"), "ingredient_group"])
    assert not a & b, f"group leak in fold {f}"
print("data checks passed")


def cv(task, grouped):
    X, y, _ = task_frame(df, task, grouped=grouped)
    dev_mask = (X["split"] == "dev").to_numpy()
    Xd = X[dev_mask].reset_index(drop=True)
    yd = y[dev_mask] if not hasattr(y, "iloc") else y[dev_mask].reset_index(drop=True)
    scores = []
    for tr, va in fold_indices(X):
        pre = build_preprocessor(task)
        if task == 1:
            m = Pipeline(
                [("f", pre), ("m", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))]
            )
            m.fit(Xd.iloc[tr], yd[tr])
            scores.append(f1_score(yd[va], m.predict(Xd.iloc[va]), average="macro"))
        elif task == 2:
            mlb = fit_label_binarizer(yd.iloc[tr])
            Ytr, Yva = mlb.transform(yd.iloc[tr]), mlb.transform(yd.iloc[va])
            keep = Ytr.sum(0) > 0
            m = Pipeline(
                [("f", pre), ("m", OneVsRestClassifier(LogisticRegression(C=1, max_iter=1000), n_jobs=-1))]
            )
            m.fit(Xd.iloc[tr], Ytr[:, keep])
            scores.append(f1_score(Yva[:, keep], m.predict(Xd.iloc[va]), average="micro", zero_division=0))
        else:
            m = Pipeline([("f", pre), ("m", Ridge(alpha=1.0))])
            m.fit(Xd.iloc[tr], yd[tr])
            pred = m.predict(Xd.iloc[va])
            scores.append(mean_absolute_error(np.expm1(yd[va]), np.expm1(pred)))
    return np.mean(scores), np.std(scores)


names = {1: "Task 1 macro-F1 (LogReg)", 2: "Task 2 micro-F1 (OvR LogReg)", 3: "Task 3 MAE ₹ (Ridge)"}
for t in (1, 2, 3):
    g, r = cv(t, True), cv(t, False)
    print(f"{names[t]:32s} grouped {g[0]:.3f} ± {g[1]:.3f} | random {r[0]:.3f} ± {r[1]:.3f}")
