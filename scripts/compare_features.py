"""Feature-engineering ablation: 'base' vs 'extended' feature sets on the grouped dev folds.

Same models as smoke_test.py so the numbers are comparable; only the features change.
Never touches the test split. Run from the repo root:

    python scripts/compare_features.py            # all tasks
    python scripts/compare_features.py 1 3        # selected tasks
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", message="unknown class")  # rare labels absent from a training fold
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_preprocessor, fit_label_binarizer, fold_indices, load_clean, task_frame

METRIC = {1: "macro-F1", 2: "micro-F1", 3: "MAE ₹"}


def cv(df, task, feature_set):
    X, y, _ = task_frame(df, task, grouped=True)
    dev = (X["split"] == "dev").to_numpy()
    Xd = X[dev].reset_index(drop=True)
    yd = y[dev] if not hasattr(y, "iloc") else y[dev].reset_index(drop=True)
    scores = []
    for tr, va in fold_indices(X):
        pre = build_preprocessor(task, feature_set=feature_set)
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
            scores.append(mean_absolute_error(np.expm1(yd[va]), np.expm1(m.predict(Xd.iloc[va]))))
    return [float(s) for s in scores]


def main(tasks):
    df = load_clean()
    results = {}
    for t in tasks:
        for fs in ("base", "extended"):
            t0 = time.time()
            s = cv(df, t, fs)
            results[f"task{t}_{fs}"] = {"metric": METRIC[t], "folds": s, "mean": np.mean(s), "std": np.std(s)}
            print(
                f"Task {t} {METRIC[t]:9s} {fs:9s} {np.mean(s):9.3f} ± {np.std(s):.3f}   ({time.time() - t0:.0f}s)"
            )
    out = ROOT / "reports" / "feature_comparison.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1, 2, 3])
