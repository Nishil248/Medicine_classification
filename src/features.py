"""
Feature transformers that must be fitted inside each training fold.

`src/preprocess.py` only does deterministic row-level cleaning. Anything that
learns from the data (vocabularies, frequency cut-offs, scaling, TF-IDF) is
here as a scikit-learn transformer, so putting it in a Pipeline means it is
re-fitted on the training part of every fold and never sees validation/test rows.

Typical use:

    from src.features import load_clean, task_frame, build_preprocessor

    df = load_clean()
    X, y, groups = task_frame(df, task=1)          # Task 1 rows, target, groups
    pre = build_preprocessor(task=1)
    model = Pipeline([("features", pre), ("clf", LogisticRegression(...))])
    cross_val_score(model, X[X.split == "dev"], ..., cv=PredefinedSplit(X.fold))

Leakage rules from the proposal are enforced by `build_preprocessor`:
  - Task 2 never uses side-effect text: it uses `desc_no_se`, not `desc_clean`.
  - Task 3 never uses descriptions.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MultiLabelBinarizer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

LIST_SEP = "|"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "medicine_clean.csv"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_clean(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=True)
    for col in ["ingredients", "ingredient_bases", "side_effect_labels", "side_effect_labels_frequent"]:
        df[col] = df[col].fillna("")
    for col in ["desc_clean", "desc_no_se"]:
        df[col] = df[col].fillna("")
    return df


def split_list(s: str) -> list[str]:
    return [x for x in str(s).split(LIST_SEP) if x] if isinstance(s, str) else []


def task_frame(df: pd.DataFrame, task: int, grouped: bool = True):
    """Rows, target and groups for one task.

    Returns X (all columns, incl. split/fold), y, groups. With grouped=False the
    random-split columns are copied into `split`/`fold`, so the same code runs
    the random-split comparison.
    """
    keep = {1: "task1_keep", 2: "task2_keep", 3: "task3_keep"}[task]
    X = df[df[keep]].copy()
    if not grouped:
        X["split"], X["fold"] = X["rand_split"], X["rand_fold"]
    if task == 1:
        y = X["category"].to_numpy()
    elif task == 2:
        y = X["side_effect_labels_frequent"].map(
            split_list
        )  # list per row; binarise with LabelBinarizer below
    else:
        y = X["log_price"].to_numpy()
    return X, y, X["ingredient_group"].to_numpy()


def fit_label_binarizer(y_train_lists) -> MultiLabelBinarizer:
    """Fit on training rows only; labels unseen in training are ignored at transform time."""
    return MultiLabelBinarizer(sparse_output=False).fit(y_train_lists)


# ----------------------------------------------------------------------------
# Transformers
# ----------------------------------------------------------------------------
class FrequentCategoryGrouper(BaseEstimator, TransformerMixin):
    """Keep categories seen at least `min_count` times in the training fold,
    map the rest (and unseen ones) to 'other'. Used for manufacturers."""

    def __init__(self, min_count: int = 20, other: str = "other"):
        self.min_count = min_count
        self.other = other

    def fit(self, X, y=None):
        col = _as_series(X)
        counts = col.value_counts()
        self.keep_ = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        col = _as_series(X)
        return col.where(col.isin(self.keep_), self.other).to_frame()

    def get_feature_names_out(self, input_features=None):
        # Must match the column name transform() emits, or a following encoder's
        # get_feature_names_out() raises "input_features is not equal to feature_names_in_".
        return np.asarray(input_features if input_features is not None else ["grouped"], dtype=object)


class MultiHotList(BaseEstimator, TransformerMixin):
    """Multi-hot encode a '|'-separated list column (e.g. normalised ingredients).
    Items with fewer than `min_count` occurrences in the training fold are
    dropped; with grouped splits most test ingredients are unseen, which is the
    point of the grouped evaluation."""

    def __init__(self, min_count: int = 1):
        self.min_count = min_count

    def fit(self, X, y=None):
        lists = _as_series(X).map(split_list)
        counts = Counter(i for items in lists for i in items)
        self.vocab_ = sorted(i for i, c in counts.items() if c >= self.min_count)
        self.index_ = {v: k for k, v in enumerate(self.vocab_)}
        return self

    def transform(self, X):
        lists = _as_series(X).map(split_list)
        rows, cols = [], []
        for r, items in enumerate(lists):
            for i in items:
                if i in self.index_:
                    rows.append(r)
                    cols.append(self.index_[i])
        data = np.ones(len(rows), dtype=np.float32)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(lists), len(self.vocab_)))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"ing={v}" for v in self.vocab_])


def _as_series(X) -> pd.Series:
    if isinstance(X, pd.DataFrame):
        return X.iloc[:, 0].astype(str)
    if isinstance(X, pd.Series):
        return X.astype(str)
    return pd.Series(np.asarray(X).ravel()).astype(str)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """log(1 + count of the value in the training fold); unseen values get 0.
    For manufacturers this is portfolio size, a proxy for large vs small brands."""

    def fit(self, X, y=None):
        self.counts_ = _as_series(X).value_counts().to_dict()
        return self

    def transform(self, X):
        col = _as_series(X)
        return np.log1p(col.map(self.counts_).fillna(0).to_numpy(dtype=float)).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["log_count"])


def _log1p(x):
    return np.log1p(np.asarray(x, dtype=float))


# Strength units, collapsed to a small fixed set. Deterministic per row (no fitting).
# Units say a lot that the drug name does not: % w/w -> cream/ointment, % w/v -> drops,
# iu -> insulin/vitamins/vaccines, spores -> probiotics, "/ml" -> liquids.
UNIT_GROUPS = [
    "mg",
    "mcg",
    "g",
    "iu",
    "pct_wv",
    "pct_ww",
    "pct",
    "per_volume",
    "spores",
    "other_unit",
    "no_strength",
]
_UNIT_RE = re.compile(r"=\s*[\d.]+\s*([a-z%/]+)")


def _unit_group(u: str) -> str:
    if "spores" in u:
        return "spores"
    if u.startswith("%"):
        return {"%w/v": "pct_wv", "%w/w": "pct_ww"}.get(u, "pct")
    if "/" in u:
        return "per_volume"
    if "iu" in u or u in {"unit", "au", "cu", "lf", "ccid"}:
        return "iu"
    return u if u in {"mg", "mcg", "g"} else "other_unit"


def _strength_units(X) -> np.ndarray:
    col = _as_series(X)
    out = np.zeros((len(col), len(UNIT_GROUPS)), dtype=np.float32)
    idx = {g: i for i, g in enumerate(UNIT_GROUPS)}
    for r, s in enumerate(col):
        units = _UNIT_RE.findall(s.lower()) if s and s != "nan" else []
        for u in units or ["no_strength"]:
            out[r, idx["no_strength" if u == "no_strength" else _unit_group(u)]] = 1.0
    return out


def strength_units():
    return FunctionTransformer(
        _strength_units, feature_names_out=lambda *_: np.array([f"unit={g}" for g in UNIT_GROUPS])
    )


def _ingredients_as_text(X):
    return _as_series(X).str.replace(LIST_SEP, " ", regex=False).replace("nan", "")


def ingredient_stems(min_df: int = 2):
    """Character n-grams of the base ingredient names. Drug names share class stems
    (-olol beta blockers, -pril ACE inhibitors, -floxacin quinolones, -azole antifungals,
    -statin, -cillin, ...), so this still works for ingredients never seen in training,
    which is most of what the grouped split tests."""
    return make_pipeline(
        FunctionTransformer(_ingredients_as_text, feature_names_out="one-to-one"),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True),
    )


# ----------------------------------------------------------------------------
# Per-task preprocessors
# ----------------------------------------------------------------------------
def text_tfidf(analyzer: str = "word", ngram_range=(1, 2), min_df: int = 2, max_features: int | None = 50000):
    if analyzer == "word":
        return TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
    # character n-gram alternative from the proposal
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=max_features, sublinear_tf=True
    )


def composition_block(min_ingredient_count: int = 1):
    numeric = make_pipeline(
        FunctionTransformer(_log1p, feature_names_out="one-to-one"),
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    return [
        ("ingredients", MultiHotList(min_count=min_ingredient_count), ["ingredient_bases"]),
        ("n_ingredients", make_pipeline(StandardScaler()), ["n_ingredients"]),
        ("strength", numeric, ["total_strength_mg", "max_strength_mg"]),
    ]


def product_block(min_manufacturer_count: int = 20):
    return [
        (
            "dosage_form",
            OneHotEncoder(handle_unknown="ignore", min_frequency=5),
            ["dosage_form", "modified_release"],
        ),
        (
            "manufacturer",
            make_pipeline(
                FrequentCategoryGrouper(min_manufacturer_count), OneHotEncoder(handle_unknown="ignore")
            ),
            ["manufacturer_key"],
        ),
    ]


def engineered_block(task: int):
    """Extra features for feature_set='extended'. All stateless or fitted on the training fold."""
    blocks = [
        ("ingredient_stems", ingredient_stems(), ["ingredient_bases"]),
        ("strength_units", strength_units(), ["strengths"]),
    ]
    if task in (1, 2):  # task 3 already has dosage form in product_block
        blocks.append(
            (
                "dosage_form",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                ["dosage_form", "modified_release"],
            )
        )
    if task == 3:
        # Brand premium: mean log-price per manufacturer. TargetEncoder cross-fits inside
        # fit_transform, so a training row never sees its own target.
        blocks += [
            (
                "manufacturer_te",
                make_pipeline(
                    TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=0)),
                    StandardScaler(),
                ),
                ["manufacturer_key"],
            ),
            ("manufacturer_size", make_pipeline(FrequencyEncoder(), StandardScaler()), ["manufacturer_key"]),
        ]
    return blocks


def build_preprocessor(
    task: int,
    analyzer: str = "word",
    ngram_range=(1, 2),
    min_df: int = 2,
    min_manufacturer_count: int = 20,
    feature_set: str = "base",
) -> ColumnTransformer:
    """ColumnTransformer for one task. Every part is fitted on the training fold only.

    Task 1 (category):   TF-IDF of `desc_clean`.
    Task 2 (side effects): TF-IDF of `desc_no_se` + composition features.
    Task 3 (price):      composition + dosage form + manufacturer + category (no description).

    feature_set='extended' adds `engineered_block(task)`: ingredient-name character
    n-grams, strength units, dosage form (tasks 1-2) and manufacturer target/frequency
    encoding (task 3). 'base' reproduces the original features exactly.
    """
    if task == 1:
        blocks = [("text", text_tfidf(analyzer, ngram_range, min_df), "desc_clean")]
    elif task == 2:
        blocks = [("text", text_tfidf(analyzer, ngram_range, min_df), "desc_no_se"), *composition_block()]
    elif task == 3:
        blocks = (
            composition_block()
            + product_block(min_manufacturer_count)
            + [
                ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=5), ["category"]),
            ]
        )
    else:
        raise ValueError("task must be 1, 2 or 3")
    if feature_set == "extended":
        blocks += engineered_block(task)
    elif feature_set != "base":
        raise ValueError("feature_set must be 'base' or 'extended'")
    return ColumnTransformer(blocks, remainder="drop", sparse_threshold=1.0)


def fold_indices(X: pd.DataFrame):
    """(train_idx, val_idx) pairs over the dev rows of X, using the precomputed
    `fold` column (positional indices into X[X.split == 'dev'])."""
    dev = X[X["split"] == "dev"].reset_index(drop=True)
    for k in sorted(dev["fold"].unique()):
        yield np.flatnonzero(dev["fold"] != k), np.flatnonzero(dev["fold"] == k)
