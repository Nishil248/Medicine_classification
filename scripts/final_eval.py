"""ONE-OFF final evaluation on the held-out test split.

Run this only after model selection is finished (reports/selected_models.json). Looking
at test scores and then changing models or features makes the test estimate optimistic,
so treat the numbers this writes as final.

For each task the selected model (and the task's baseline, for context) is refitted on
all dev rows and scored on the test rows, for both:
  - the grouped split (the honest estimate: test ingredient groups never seen in dev)
  - the random split (same model, random product-level split; the leakage comparison)

Writes reports/final_results.json, reports/final_results.md and per-product grouped
test predictions in reports/test_predictions_task{1,2,3}.csv.

    python scripts/final_eval.py --i-am-done-tuning
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_preprocessor, load_clean, split_list, task_frame
from src.modeling import PRIMARY, GroupMedianRegressor, candidates, label_binarizer, make_estimator, metrics

FEATURE_SET = "extended"


def fit_predict(df, task, est, grouped):
    X, y, _ = task_frame(df, task, grouped=grouped)
    dev, test = (X["split"] == "dev").to_numpy(), (X["split"] == "test").to_numpy()
    if task == 2:
        mlb = label_binarizer(df)
        y = mlb.transform(X["side_effect_labels_frequent"].map(split_list))
    y = np.asarray(y)
    if isinstance(est, GroupMedianRegressor):
        est.fit(X[dev], y[dev])
        pred = est.predict(X[test])
    else:
        pre = build_preprocessor(task, feature_set=FEATURE_SET)
        Fdev = pre.fit_transform(X[dev], y[dev] if task == 3 else None)
        est.fit(Fdev, y[dev])
        pred = est.predict(pre.transform(X[test]))
    return X[test], y[test], pred


def save_predictions(task, Xt, yt, pred, df):
    cols = ["product_name", "category", "ingredient_group"]
    out = Xt[cols].copy()
    if task == 1:
        out["predicted_category"], out["correct"] = pred, pred == yt
    elif task == 2:
        classes = label_binarizer(df).classes_
        out["true_labels"] = ["|".join(classes[r.astype(bool)]) for r in yt]
        out["predicted_labels"] = ["|".join(classes[r.astype(bool)]) for r in np.asarray(pred)]
    else:
        out["price"], out["predicted_price"] = np.expm1(yt).round(2), np.expm1(pred).round(2)
    out.to_csv(ROOT / "reports" / f"test_predictions_task{task}.csv", index=False)


def main():
    if "--i-am-done-tuning" not in sys.argv:
        sys.exit(__doc__)
    selected = json.loads((ROOT / "reports" / "selected_models.json").read_text(encoding="utf-8"))
    df = load_clean()
    results, md = (
        {},
        [
            "# Final test results",
            "",
            "Selected models refitted on all dev rows, scored once on the test split.",
            "",
        ],
    )
    for task in (1, 2, 3):
        sel = selected[f"task{task}"]
        base_name, base_params, _ = candidates(task)[0]
        md += [f"## Task {task}: {sel['model']} {json.dumps(sel['params'])}", ""]
        rows = []
        for label, name, params in (
            ("selected", sel["model"], sel["params"]),
            ("baseline", base_name, base_params),
        ):
            for grouped in (True, False):
                Xt, yt, pred = fit_predict(df, task, make_estimator(task, name, params), grouped)
                m = {k: float(v) for k, v in metrics(task, yt, pred).items()}
                rows.append(
                    {
                        "role": label,
                        "model": name,
                        "params": params,
                        "split": "grouped" if grouped else "random",
                        "n_test": len(yt),
                        **m,
                    }
                )
                if label == "selected" and grouped:
                    save_predictions(task, Xt, yt, pred, df)
                print(
                    f"Task {task} {label:8s} {name:16s} {rows[-1]['split']:7s} "
                    f"{PRIMARY[task]} {m[PRIMARY[task]]:.4f}"
                )
        keys = [PRIMARY[task]] + [
            k for k in rows[0] if k not in ("role", "model", "params", "split", "n_test", PRIMARY[task])
        ]
        md += ["| model | split | n_test | " + " | ".join(keys) + " |", "|---|---|---|" + "---|" * len(keys)]
        for r in rows:
            md.append(
                f"| {r['role']}: {r['model']} | {r['split']} | {r['n_test']} | "
                + " | ".join(f"{r[k]:.3f}" if abs(r[k]) < 100 else f"{r[k]:.0f}" for k in keys)
                + " |"
            )
        md += [
            "",
            f"CV estimate for the selected model ({PRIMARY[task]}): "
            f"{sel['cv'][PRIMARY[task]]:.3f} ± {sel['cv'][PRIMARY[task] + '_std']:.3f}",
            "",
        ]
        results[f"task{task}"] = rows
    (ROOT / "reports" / "final_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (ROOT / "reports" / "final_results.md").write_text("\n".join(md), encoding="utf-8")
    print("saved reports/final_results.md")


if __name__ == "__main__":
    main()
