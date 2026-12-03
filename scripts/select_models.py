"""Model selection on the grouped dev folds (extended features). Never touches test rows.

For each task, every candidate in src/modeling.candidates() is scored with grouped 5-fold
CV. The preprocessor is fitted once per fold on that fold's training rows and shared by
all candidates. Writes:
  reports/model_selection.json   every candidate, every fold, every metric
  reports/model_selection.md     summary table
  reports/selected_models.json   best configuration per task (read by final_eval.py)

    python scripts/select_models.py          # all tasks (~25-40 min on a laptop)
    python scripts/select_models.py 3        # one task
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sklearn.exceptions import ConvergenceWarning

from src.features import build_preprocessor, fold_indices, load_clean, split_list, task_frame
from src.modeling import (
    HIGHER_IS_BETTER,
    PRIMARY,
    GroupMedianRegressor,
    ThresholdedOvR,
    candidates,
    label_binarizer,
    metrics,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
FEATURE_SET = "extended"


def fold_data(df, task):
    X, y, _ = task_frame(df, task, grouped=True)
    dev = (X["split"] == "dev").to_numpy()
    Xd = X[dev].reset_index(drop=True)
    if task == 2:
        yd = label_binarizer(df).transform(Xd["side_effect_labels_frequent"].map(split_list))
    else:
        yd = np.asarray(y)[dev]
    folds = []
    for tr, va in fold_indices(X):
        pre = build_preprocessor(task, feature_set=FEATURE_SET)
        Ftr = pre.fit_transform(Xd.iloc[tr], yd[tr] if task == 3 else None)
        Fva = pre.transform(Xd.iloc[va])
        folds.append(
            {"tr": tr, "va": va, "Ftr": Ftr, "Fva": Fva, "raw_tr": Xd.iloc[tr], "raw_va": Xd.iloc[va]}
        )
    return yd, folds


def run_task(df, task):
    t0 = time.time()
    yd, folds = fold_data(df, task)
    print(
        f"\n=== Task {task}: features built for {len(folds)} folds ({time.time() - t0:.0f}s), "
        f"{folds[0]['Ftr'].shape[1]} features ==="
    )
    rows = []
    for name, params, factory in candidates(task):
        t1 = time.time()
        thresholds = params.get("thresholds")
        per_setting = {}  # threshold (or None) -> list of fold metric dicts
        for f in folds:
            est = factory()
            if isinstance(est, GroupMedianRegressor):
                est.fit(f["raw_tr"], yd[f["tr"]])
                preds = {None: est.predict(f["raw_va"])}
            else:
                est.fit(f["Ftr"], yd[f["tr"]])
                if isinstance(est, ThresholdedOvR):
                    S = est.scores(f["Fva"])
                    preds = {t: est.predict_from_scores(S, t) for t in thresholds}
                else:
                    preds = {None: est.predict(f["Fva"])}
            for t, p in preds.items():
                per_setting.setdefault(t, []).append(metrics(task, yd[f["va"]], p))
        for t, fold_metrics in per_setting.items():
            p = {k: v for k, v in params.items() if k != "thresholds"}
            if t is not None:
                p["threshold"] = t
            summary = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
            summary.update({f"{k}_std": float(np.std([m[k] for m in fold_metrics])) for k in fold_metrics[0]})
            rows.append({"task": task, "model": name, "params": p, "folds": fold_metrics, **summary})
        best_here = max(
            (
                r
                for r in rows
                if r["model"] == name
                and r["params"].items() >= {k: v for k, v in params.items() if k != "thresholds"}.items()
            ),
            key=lambda r: r[PRIMARY[task]] * (1 if HIGHER_IS_BETTER[task] else -1),
        )
        print(
            f"  {name:16s} {json.dumps(best_here['params']):48s} {PRIMARY[task]} "
            f"{best_here[PRIMARY[task]]:.4f} ± {best_here[PRIMARY[task] + '_std']:.4f}  ({time.time() - t1:.0f}s)"
        )
    return rows


def write_reports(all_rows):
    out = ROOT / "reports"
    (out / "model_selection.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    selected = {}
    md = [
        "# Model selection (grouped 5-fold CV on dev rows, extended features)",
        "",
        "Best setting of each model family; selection metric in bold. Test rows not used.",
        "",
    ]
    for task in sorted({r["task"] for r in all_rows}):
        rows = [r for r in all_rows if r["task"] == task]
        sign = 1 if HIGHER_IS_BETTER[task] else -1
        best_per_model = {}
        for r in rows:
            b = best_per_model.get(r["model"])
            if b is None or sign * r[PRIMARY[task]] > sign * b[PRIMARY[task]]:
                best_per_model[r["model"]] = r
        ranked = sorted(best_per_model.values(), key=lambda r: -sign * r[PRIMARY[task]])
        best = ranked[0]
        selected[f"task{task}"] = {
            "model": best["model"],
            "params": best["params"],
            "cv": {k: v for k, v in best.items() if k not in ("folds", "params", "model", "task")},
        }
        keys = [PRIMARY[task]] + [k for k in rows[0]["folds"][0] if k != PRIMARY[task]]
        md += [
            f"## Task {task}",
            "",
            "| model | params | " + " | ".join(keys) + " |",
            "|---|---|" + "---|" * len(keys),
        ]
        for r in ranked:
            cells = [
                f"{r[k]:.3f} ± {r[k + '_std']:.3f}"
                if abs(r[k]) < 100
                else f"{r[k]:.0f} ± {r[k + '_std']:.0f}"
                for k in keys
            ]
            cells[0] = f"**{cells[0]}**"
            md.append(f"| {r['model']} | {json.dumps(r['params'])} | " + " | ".join(cells) + " |")
        md.append("")
    (out / "model_selection.md").write_text("\n".join(md), encoding="utf-8")
    sel_path = out / "selected_models.json"
    previous = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
    previous.update(selected)
    sel_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    print("\nselected:", json.dumps({k: (v["model"], v["params"]) for k, v in selected.items()}))


def main(tasks):
    df = load_clean()
    all_rows = []
    for t in tasks:
        all_rows += run_task(df, t)
    sel = ROOT / "reports" / "model_selection.json"
    if sel.exists() and set(tasks) != {1, 2, 3}:  # keep rows of tasks not re-run
        all_rows = [
            r for r in json.loads(sel.read_text(encoding="utf-8")) if r["task"] not in tasks
        ] + all_rows
    write_reports(all_rows)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1, 2, 3])
