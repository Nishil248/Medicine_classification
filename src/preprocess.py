"""
Pre-processing for the Indian Medicine Data project (DS 9000).

Implements the pre-processing plan in the proposal:
  (i)   remove exact duplicates and flag near-duplicates
  (ii)  quantify missing values (rows are kept; each task drops what it needs)
  (iii) convert product price from text to numbers and flag outliers
  (iv)  normalise text, ingredient names and strength units ("500mg" vs "500 mg")
  (v)   parse side effects into labels and merge spelling variants
  (vi)  flag very small categories so Task 1 can drop them
and builds the evaluation splits:
  - 20% test set held out by normalised ingredient composition (no group in both)
  - 5 grouped CV fold ids on the remaining 80% (development set)
  - random-split equivalents, for the grouped-vs-random leakage comparison

Every step here is row-level and deterministic, except the label-space
thresholds (category size, side-effect label frequency), which use label
counts only. Anything that is
*fitted* (TF-IDF, manufacturer grouping, ingredient vocabulary) lives in
src/features.py and must be fitted inside each training fold.

Usage:
    python src/preprocess.py --input data/raw/medicine_data.csv --out data/processed
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold, train_test_split

SEED = 42
# StratifiedGroupKFold warns about categories with < 5 products; they are dropped for Task 1 anyway.
warnings.filterwarnings("ignore", message="The least populated class")
MIN_CATEGORY_SIZE = 20  # proposal (vi): categories smaller than this are dropped for Task 1
MIN_LABEL_FREQ = 20  # proposal (v): model side-effect labels occurring at least 20 times
TEST_SIZE = 0.20
N_FOLDS = 5
LIST_SEP = "|"  # separator for list-valued columns in the CSV output

RAW_COLUMNS = [
    "sub_category",
    "product_name",
    "salt_composition",
    "product_price",
    "product_manufactured",
    "medicine_desc",
    "side_effects",
    "drug_interactions",
]


# ----------------------------------------------------------------------------
# Generic text helpers
# ----------------------------------------------------------------------------
def clean_unicode(s: str) -> str:
    """NFKC-normalise, straighten quotes, collapse whitespace."""
    if not isinstance(s, str):
        return s
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(text: str) -> list[str]:
    # The raw descriptions often glue paragraphs together ("mellitus.Human ..."),
    # so first insert the missing space after a full stop followed by a capital.
    text = re.sub(r"\.(?=[A-Z])", ". ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ----------------------------------------------------------------------------
# (iii) price
# ----------------------------------------------------------------------------
def parse_price(s) -> float:
    if not isinstance(s, str):
        return np.nan
    s = s.replace("₹", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------------------
# (iv) ingredients and strengths
# ----------------------------------------------------------------------------
# Salt / ester suffixes stripped to obtain the base molecule. Used only for the
# *grouping* key, which makes the grouped split stricter (e.g. "Metformin" and
# "Metformin Hydrochloride" end up in the same group).
SALT_SUFFIXES = [
    "hydrochloride",
    "hcl",
    "dihydrochloride",
    "hydrobromide",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "sulphate",
    "sulfate",
    "maleate",
    "fumarate",
    "tartrate",
    "bitartrate",
    "succinate",
    "citrate",
    "acetate",
    "mesylate",
    "besylate",
    "besilate",
    "phosphate",
    "nitrate",
    "bromide",
    "chloride",
    "oxalate",
    "propionate",
    "dipropionate",
    "valerate",
    "furoate",
    "proxetil",
    "axetil",
    "trihydrate",
    "monohydrate",
    "dihydrate",
    "hydrate",
    "anhydrous",
    "micronized",
    "micronised",
    "lactate",
    "gluconate",
    "embonate",
    "pamoate",
    "malate",
    "mononitrate",
    "dinitrate",
    "disodium",
    "trisodium",
    "hyclate",
    "estolate",
    "stearate",
    "ethylsuccinate",
    "pivoxil",
    "cilexetil",
    "medoxomil",
    "olamine",
    "tromethamine",
    "meglumine",
    "sesquihydrate",
]
SALT_RE = re.compile(r"\b(" + "|".join(SALT_SUFFIXES) + r")\b")

UNIT_MAP = {
    "gm": "g",
    "gms": "g",
    "grams": "g",
    "gram": "g",
    "mgs": "mg",
    "mcgs": "mcg",
    "µg": "mcg",
    "ug": "mcg",
    "iu": "iu",
    "i.u.": "iu",
    "units": "unit",
    "unit": "unit",
    "ml": "ml",
    "l": "l",
    "miu": "miu",
}
MASS_TO_MG = {"mg": 1.0, "g": 1000.0, "mcg": 0.001}


def normalise_ingredient_name(name: str) -> str:
    name = clean_unicode(name).lower()
    name = re.sub(r"[^a-z0-9\s\-/&.]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def base_ingredient(name: str) -> str:
    base = SALT_RE.sub(" ", name)
    base = re.sub(r"\s+", " ", base).strip()
    return base or name


def normalise_strength(raw: str) -> str:
    """'500 mg' -> '500mg', '20mg/5ml' -> '20mg/5ml', '66.67% w/v' -> '66.67%w/v', '0.5 GM' -> '0.5g'."""
    s = clean_unicode(raw).lower().replace(" ", "")
    s = s.replace("i.u.", "iu")

    def _unit(m):
        num, unit = m.group(1), m.group(2)
        num = num.rstrip("0").rstrip(".") if "." in num else num
        return num + UNIT_MAP.get(unit, unit)

    return re.sub(r"(\d+(?:\.\d+)?)([a-zµ]+)", _unit, s)


def strength_in_mg(norm_strength: str) -> float:
    """Mass strength in mg for simple '<num><mass-unit>' strengths, NaN otherwise
    (concentrations such as 20mg/5ml or 5%w/v are kept only as strings)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(mg|g|mcg)", norm_strength)
    if not m:
        return np.nan
    return float(m.group(1)) * MASS_TO_MG[m.group(2)]


def parse_composition(comp: str) -> list[dict]:
    """'Amoxycillin (500mg) + Clavulanic Acid (125mg)' -> list of ingredient dicts."""
    out = []
    for part in re.split(r"\s\+\s", clean_unicode(comp)):
        part = part.strip()
        if not part:
            continue
        parens = re.findall(r"\(([^()]*)\)", part)
        # strength = last parenthetical that contains a digit; other parentheticals
        # (e.g. "Vitamin B6 (Pyridoxine)") stay part of the name
        strength_raw = next((p for p in reversed(parens) if re.search(r"\d", p)), "")
        name = part
        if strength_raw:
            idx = name.rfind("(" + strength_raw + ")")
            name = (name[:idx] + name[idx + len(strength_raw) + 2 :]).strip()
        name = re.sub(r"\(\s*na\s*\)", " ", name, flags=re.I)  # "(NA)" = strength not available
        name_norm = normalise_ingredient_name(name)
        strength = normalise_strength(strength_raw) if strength_raw else ""
        out.append(
            {
                "name": name_norm,
                "base": base_ingredient(name_norm),
                "strength": strength,
                "strength_mg": strength_in_mg(strength) if strength else np.nan,
            }
        )
    return out


# ----------------------------------------------------------------------------
# (iv) dosage form from product name
# ----------------------------------------------------------------------------
# Order matters: the first match wins, so more specific forms come first.
DOSAGE_FORMS = [
    ("eye/ear drops", r"\b(eye|ear|ophthalmic|opthalmic|otic)\b.*\bdrops?\b|\bdrops?\b.*\b(eye|ear)\b"),
    ("nasal spray", r"\bnasal\b|\bnasal spray\b"),
    ("inhaler", r"\b(inhaler|rotacap|respule|respules|nebuli[sz]er|nebuli[sz]ing|transcap|redicap)s?\b"),
    ("vaccine", r"\bvaccine\b"),
    ("infusion", r"\binfusion\b"),
    (
        "injection",
        r"\b(injection|inj|vial|cartridge|penfill|prefilled|pfs|flexpen|flextouch|kwikpen|solostar|"
        r"dispopen|autopen|refill?|pen|ampoule)s?\b",
    ),
    ("dry syrup", r"\bdry syrup\b"),
    ("syrup", r"\b(syrup|linctus|elixir|tonic)\b"),
    ("suspension", r"\b(suspension|susp)\b"),
    ("oral drops", r"\b(oral drops?|drops?)\b"),
    ("oral solution", r"\b(oral solution|oral liquid|liquid|solution|emulsion)\b"),
    ("capsule", r"\b(capsule|cap|softgel|soft gelatin|soflet|tabcap)s?\b"),
    ("tablet", r"\b(tablet|tab|caplet)s?\b"),
    ("granules/powder/sachet", r"\b(granules?|powder|sachet|dry powder|pellets?)\b"),
    ("oral paste/paint", r"\b(paste|paint|mouthwash|gargle)\b"),
    ("oral strip", r"\b(strip|film)s?\b"),
    ("cream", r"\bcream\b"),
    ("ointment", r"\bointment\b"),
    ("gel", r"\bgel\b"),
    ("lotion", r"\blotion\b"),
    ("spray", r"\bspray\b"),
    ("shampoo/soap", r"\b(shampoo|soap|wash|cleanser)\b"),
    ("suppository/pessary", r"\b(suppositor(y|ies)|pessar(y|ies)|vaginal tablet|enema)\b"),
    ("patch", r"\bpatch\b"),
    ("lozenge/gum", r"\b(lozenges?|chewing gums?|gums?)\b"),
    ("kit", r"\b(kit|combikit|combipack)\b"),
]
DOSAGE_RE = [(form, re.compile(rx)) for form, rx in DOSAGE_FORMS]

RELEASE_RE = re.compile(r"\b(sr|er|xr|xl|cr|mr|pr|la|od|dr|ec|retard|depot)\b")


def dosage_form(product_name: str) -> str:
    name = clean_unicode(product_name).lower()
    for form, rx in DOSAGE_RE:
        if rx.search(name):
            return form
    return "other"


# ----------------------------------------------------------------------------
# (iv) manufacturer
# ----------------------------------------------------------------------------
MFR_SUFFIX_RE = re.compile(
    r"\b(pvt|private|ltd|limited|llp|inc|co|company|corporation|corp|india|"
    r"pharmaceuticals?|pharma|laboratories|laboratory|labs?|healthcare|lifesciences?)\b\.?"
)


def normalise_manufacturer(name: str) -> str:
    """Key used to merge spellings of the same manufacturer
    ('Sun Pharmaceutical Industries Ltd' and 'Sun Pharmaceutical Industries Limited')."""
    s = clean_unicode(name).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = MFR_SUFFIX_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or clean_unicode(name).lower()


# ----------------------------------------------------------------------------
# (v) side effects
# ----------------------------------------------------------------------------
# Spelling / phrasing variants found by inspecting the 580 distinct labels.
# Only true variants are merged; antonyms (increased/decreased X) are kept apart.
SIDE_EFFECT_VARIANTS = {
    "injection site reactions": "injection site reaction",
    "hot flushes": "hot flashes",
    "abnormal liver function": "abnormal liver function tests",
    "hypoglycaemia in combination with insulin or sulphonylurea": "hypoglycemia",
    "decreased haemoglobin level in blood": "decreased hemoglobin level in blood",
    "pulmonary haemorrhage": "pulmonary hemorrhage",
    "dry mouth": "dryness in mouth",
    "stomach pain/epigastric pain": "stomach pain",
    "abdominal cramp": "abdominal cramps",
    "stomach cramp": "stomach cramps",
}
# British -> American spellings applied token-wise before the variant map
BRIT_AMER = [
    (r"diarrhoea", "diarrhea"),
    (r"oedema", "edema"),
    (r"anaemia", "anemia"),
    (r"haem", "hem"),
    (r"oesophag", "esophag"),
    (r"hypoglycaemia", "hypoglycemia"),
    (r"hyperglycaemia", "hyperglycemia"),
    (r"leukaemia", "leukemia"),
    (r"colour", "color"),
    (r"sulph", "sulf"),
]


def normalise_side_effect(label: str) -> str:
    s = clean_unicode(label).lower()
    s = re.sub(r"\([^)]*\)", " ", s)  # drop lay explanations in brackets
    s = re.sub(r"[^a-z0-9\s/\-']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = SIDE_EFFECT_VARIANTS.get(s, s)
    for a, b in BRIT_AMER:
        s = re.sub(a, b, s)
    return SIDE_EFFECT_VARIANTS.get(s, s)


def parse_side_effects(raw: str) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    parts = re.split(r",(?![^()]*\))", raw)  # commas outside brackets
    labels = [normalise_side_effect(p) for p in parts if p.strip()]
    return sorted({lab for lab in labels if lab})


# ----------------------------------------------------------------------------
# (iv) description text, with leakage controls
# ----------------------------------------------------------------------------
SE_SENTENCE_RE = re.compile(
    r"side[\s-]?effects?|adverse|may cause|can cause|could cause|may experience|may lead to|"
    r"common(ly)? (reported|seen)",
    re.I,
)


def clean_description(desc: str, product_name: str) -> tuple[str, str]:
    """Returns (desc_clean, desc_no_se).

    desc_clean  - lower-cased description with the product's own name replaced by
                  'this medicine' (so TF-IDF does not memorise brand names).
                  Use for Task 1.
    desc_no_se  - desc_clean with every sentence that talks about side effects
                  removed. Use for Task 2 so side-effect text is never an input.
    """
    desc = clean_unicode(desc)
    name = clean_unicode(product_name)
    if name:
        desc = re.sub(re.escape(name), "this medicine", desc, flags=re.I)
    sents = split_sentences(desc)
    clean = " ".join(sents).lower()
    no_se = " ".join(s for s in sents if not SE_SENTENCE_RE.search(s)).lower()
    return clean, no_se


def n_interactions(raw: str) -> int:
    try:
        return len(json.loads(raw).get("drug", []))
    except Exception:
        return 0


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def join(xs) -> str:
    return LIST_SEP.join(xs)


def run(input_path: Path, out_dir: Path, report_path: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    log: dict = {}

    raw = pd.read_csv(input_path)
    assert list(raw.columns) == RAW_COLUMNS, f"unexpected columns: {list(raw.columns)}"
    log["raw_rows"] = len(raw)
    log["raw_missing"] = raw.isna().sum().to_dict()

    # ---- (i) exact duplicates ------------------------------------------------
    df = raw.drop_duplicates().reset_index(drop=True)
    log["exact_duplicates_removed"] = len(raw) - len(df)
    log["rows_after_exact_dedup"] = len(df)

    # ---- (iii) price -------------------------------------------------------------
    df["price"] = df["product_price"].map(parse_price)

    # ---- (i) near-duplicates -----------------------------------------------------
    # Rows that are identical in every column except price are the same product
    # scraped at different times: collapse them to one row with the median price.
    key_cols = [c for c in RAW_COLUMNS if c != "product_price"]
    n_before = len(df)
    df = (
        df.groupby(key_cols, sort=False, dropna=False)
        .agg(price=("price", "median"), n_price_versions=("price", "size"))
        .reset_index()
    )
    log["price_only_duplicates_collapsed"] = n_before - len(df)
    # Remaining rows that share a product name but differ in composition,
    # manufacturer or interactions are flagged, not removed.
    df["near_dup_name"] = df["product_name"].duplicated(keep=False)
    log["rows_flagged_same_name_different_fields"] = int(df["near_dup_name"].sum())

    # ---- (ii) missing values --------------------------------------------------------
    def empty_like(s):
        return s.isna() | s.astype(str).str.strip().isin(["", "nan", "[]"])

    log["missing_after_dedup"] = {
        "price": int(df["price"].isna().sum()),
        **{c: int(empty_like(df[c]).sum()) for c in key_cols},
        "side_effects_empty": int((df["side_effects"].fillna("").str.strip() == "").sum()),
        "drug_interactions_empty_json": int((df["drug_interactions"].map(n_interactions) == 0).sum()),
    }
    df["price_missing"] = df["price"].isna()

    # ---- (iii) price outliers (flag only; Task 3 models log1p(price)) -----------------
    df["log_price"] = np.log1p(df["price"])
    q1, q3 = df["log_price"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["price_outlier"] = (df["log_price"] < lo) | (df["log_price"] > hi) | (df["price"] <= 0)
    log["price"] = {
        "min": float(df["price"].min()),
        "median": float(df["price"].median()),
        "mean": float(df["price"].mean()),
        "max": float(df["price"].max()),
        "skew_raw": float(df["price"].skew()),
        "skew_log1p": float(df["log_price"].skew()),
        "iqr_bounds_rupees": [float(np.expm1(lo)), float(np.expm1(hi))],
        "outliers_flagged": int(df["price_outlier"].sum()),
        "non_positive": int((df["price"] <= 0).sum()),
    }

    # ---- (iv) text, ingredients, strengths, dosage form, manufacturer -----------------
    df["category"] = df["sub_category"].map(clean_unicode)
    df["product_name_clean"] = df["product_name"].map(clean_unicode)

    descs = [clean_description(d, n) for d, n in zip(df["medicine_desc"], df["product_name"], strict=True)]
    df["desc_clean"] = [d[0] for d in descs]
    df["desc_no_se"] = [d[1] for d in descs]

    comps = df["salt_composition"].map(parse_composition)
    df["ingredients"] = comps.map(lambda c: join(sorted({i["name"] for i in c})))
    df["ingredient_bases"] = comps.map(lambda c: join(sorted({i["base"] for i in c})))
    df["strengths"] = comps.map(lambda c: join(f"{i['name']}={i['strength']}" for i in c))
    df["composition_norm"] = comps.map(
        lambda c: " + ".join(sorted(f"{i['name']} {i['strength']}".strip() for i in c))
    )
    df["n_ingredients"] = comps.map(len)
    df["total_strength_mg"] = comps.map(
        lambda c: (
            np.nansum([i["strength_mg"] for i in c])
            if any(not np.isnan(i["strength_mg"]) for i in c)
            else np.nan
        )
    )
    df["max_strength_mg"] = comps.map(
        lambda c: (
            np.nanmax([i["strength_mg"] for i in c])
            if any(not np.isnan(i["strength_mg"]) for i in c)
            else np.nan
        )
    )
    # Grouping key for the grouped split: the set of base ingredients, ignoring
    # strength and salt form, so brand variants of the same drug share a group.
    df["ingredient_group"] = df["ingredient_bases"].str.replace(LIST_SEP, " + ", regex=False)

    df["dosage_form"] = df["product_name"].map(dosage_form)
    df["modified_release"] = df["product_name"].str.lower().map(lambda s: bool(RELEASE_RE.search(s)))

    df["manufacturer"] = df["product_manufactured"].map(clean_unicode)
    df["manufacturer_key"] = df["product_manufactured"].map(normalise_manufacturer)
    df["n_drug_interactions"] = df["drug_interactions"].map(n_interactions)

    raw_names = Counter(i["name"] for c in comps for i in c)
    log["ingredients"] = {
        "distinct_compositions_raw": int(raw["salt_composition"].nunique()),
        "distinct_compositions_normalised": int(df["composition_norm"].nunique()),
        "distinct_ingredient_names": len(raw_names),
        "distinct_base_ingredients": len({b for s in df["ingredient_bases"] for b in s.split(LIST_SEP)}),
        "ingredient_groups": int(df["ingredient_group"].nunique()),
        "n_ingredients_distribution": df["n_ingredients"].value_counts().sort_index().to_dict(),
        "strength_mg_parsed_share": float(
            comps.map(lambda c: all(not np.isnan(i["strength_mg"]) for i in c)).mean()
        ),
    }
    log["dosage_forms"] = df["dosage_form"].value_counts().to_dict()
    log["manufacturers"] = {
        "raw": int(df["product_manufactured"].nunique()),
        "after_normalisation": int(df["manufacturer_key"].nunique()),
    }

    # ---- (v) side effects ---------------------------------------------------------------
    se_raw = Counter(
        p.strip() for x in df["side_effects"] for p in re.split(r",(?![^()]*\))", str(x)) if p.strip()
    )
    df["side_effect_labels"] = df["side_effects"].map(lambda s: join(parse_side_effects(s)))
    df["n_side_effects"] = df["side_effect_labels"].map(lambda s: len(s.split(LIST_SEP)) if s else 0)

    # residual leakage check: how often a row's own label still appears verbatim
    # in the side-effect-free description (single-word labels like "nausea")
    def _residual(row):
        labels = [lab for lab in row.side_effect_labels.split(LIST_SEP) if lab]
        return sum(lab in row.desc_no_se for lab in labels) / len(labels) if labels else 0.0

    df["se_label_in_desc_no_se"] = df.apply(_residual, axis=1)
    df["se_label_in_desc_clean"] = df.apply(
        lambda r: (
            sum(lab in r.desc_clean for lab in r.side_effect_labels.split(LIST_SEP) if lab)
            / max(r.n_side_effects, 1)
        ),
        axis=1,
    )

    # ---- splits ---------------------------------------------------------------------------
    # StratifiedGroupKFold keeps whole ingredient groups together while keeping the
    # category mix similar on both sides; one of 5 folds (~20%) becomes the test set.
    # A plain GroupShuffleSplit left ~50 categories with no test products at all.
    sgkf = StratifiedGroupKFold(n_splits=round(1 / TEST_SIZE), shuffle=True, random_state=SEED)
    _dev_idx, test_idx = next(sgkf.split(df, df["category"], groups=df["ingredient_group"]))
    df["split"] = "dev"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1
    dev = df.index[df["split"] == "dev"]
    inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(
        inner.split(dev, df.loc[dev, "category"], groups=df.loc[dev, "ingredient_group"])
    ):
        df.loc[dev[va], "fold"] = k

    # random-split counterparts for the leakage comparison
    r_dev, r_test = train_test_split(df.index, test_size=TEST_SIZE, random_state=SEED)
    df["rand_split"] = "dev"
    df.loc[r_test, "rand_split"] = "test"
    df["rand_fold"] = -1
    r_dev = df.index[df["rand_split"] == "dev"]
    for k, (_, va) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(r_dev)):
        df.loc[r_dev[va], "rand_fold"] = k

    assert not set(df.loc[df.split == "dev", "ingredient_group"]) & set(
        df.loc[df.split == "test", "ingredient_group"]
    )
    log["splits"] = {
        "grouped_test_rows": int((df.split == "test").sum()),
        "grouped_test_share": float((df.split == "test").mean()),
        "grouped_fold_sizes": df.loc[df.fold >= 0, "fold"].value_counts().sort_index().to_dict(),
        "random_test_rows": int((df.rand_split == "test").sum()),
    }

    # ---- (vi) small categories, (v) frequent labels --------------------------------------------
    # These thresholds define the label space of Tasks 1-2. They use label counts only
    # (no input features), on the full de-duplicated data, as in the proposal.
    cat_counts_dev = df.loc[df.split == "dev", "category"].value_counts()
    cat_counts_all = df["category"].value_counts()
    keep_cats = set(cat_counts_all[cat_counts_all >= MIN_CATEGORY_SIZE].index)
    df["task1_keep"] = df["category"].isin(keep_cats)
    log["categories"] = {
        "total": int(cat_counts_all.size),
        "kept_for_task1": len(keep_cats),
        "dropped": int(cat_counts_all.size - len(keep_cats)),
        "rows_kept_for_task1": int(df["task1_keep"].sum()),
        "rows_dropped_for_task1": int((~df["task1_keep"]).sum()),
        "kept_categories_missing_from_test": len(keep_cats - set(df.loc[df.split == "test", "category"])),
        "rows_per_category_after_dedup": cat_counts_all.describe().round(1).to_dict(),
        "raw_rows_per_category_max": int(raw["sub_category"].value_counts().max()),
    }

    se_dev = Counter(
        lab for s in df.loc[df.split == "dev", "side_effect_labels"] for lab in s.split(LIST_SEP) if lab
    )
    se_all = Counter(lab for s in df["side_effect_labels"] for lab in s.split(LIST_SEP) if lab)
    frequent = {lab for lab, c in se_all.items() if c >= MIN_LABEL_FREQ}
    df["side_effect_labels_frequent"] = df["side_effect_labels"].map(
        lambda s: join(lab for lab in s.split(LIST_SEP) if lab in frequent)
    )
    df["task2_keep"] = df["side_effect_labels_frequent"] != ""
    log["side_effects"] = {
        "distinct_raw_strings": len(se_raw),
        "distinct_after_normalisation": len(se_all),
        "labels_with_freq_ge_20": len(frequent),
        "mean_labels_per_row": float(df["n_side_effects"].mean()),
        "rows_with_no_frequent_label": int((~df["task2_keep"]).sum()),
        "label_mention_rate_desc_clean": float(df["se_label_in_desc_clean"].mean()),
        "label_mention_rate_desc_no_se": float(df["se_label_in_desc_no_se"].mean()),
    }
    df["task3_keep"] = ~df["price_missing"]

    # ---- write outputs ----------------------------------------------------------------------
    out_cols = [
        # identifiers / targets
        "product_name_clean",
        "category",
        "price",
        "log_price",
        "side_effect_labels",
        "side_effect_labels_frequent",
        # inputs
        "desc_clean",
        "desc_no_se",
        "composition_norm",
        "ingredients",
        "ingredient_bases",
        "strengths",
        "n_ingredients",
        "total_strength_mg",
        "max_strength_mg",
        "dosage_form",
        "modified_release",
        "manufacturer",
        "manufacturer_key",
        "n_drug_interactions",
        # grouping / splits
        "ingredient_group",
        "split",
        "fold",
        "rand_split",
        "rand_fold",
        # task masks and quality flags
        "task1_keep",
        "task2_keep",
        "task3_keep",
        "price_missing",
        "price_outlier",
        "near_dup_name",
        "n_price_versions",
        "n_side_effects",
        "se_label_in_desc_clean",
        "se_label_in_desc_no_se",
    ]
    clean = df[out_cols].rename(columns={"product_name_clean": "product_name"})
    clean.to_csv(out_dir / "medicine_clean.csv", index=False)

    pd.DataFrame(
        [(lab, se_all[lab], se_dev.get(lab, 0), lab in frequent) for lab in se_all],
        columns=["label", "count_all", "count_dev", "modelled"],
    ).sort_values(["count_all", "label"], ascending=[False, True]).to_csv(
        out_dir / "side_effect_vocab.csv", index=False
    )

    pd.DataFrame(
        {
            "category": cat_counts_all.index,
            "count_all": cat_counts_all.values,
            "count_dev": [int(cat_counts_dev.get(c, 0)) for c in cat_counts_all.index],
            "kept_for_task1": [c in keep_cats for c in cat_counts_all.index],
        }
    ).to_csv(out_dir / "category_counts.csv", index=False)

    # 100 random rows for the manual label check promised in the proposal (risk ii)
    clean.sample(100, random_state=SEED)[
        [
            "product_name",
            "category",
            "composition_norm",
            "ingredient_group",
            "dosage_form",
            "price",
            "side_effect_labels",
        ]
    ].assign(check_ok="", notes="").to_csv(out_dir / "manual_check_sample.csv", index=False)

    with open(out_dir / "preprocessing_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_report(log, report_path)
    return clean


def write_report(log: dict, path: Path) -> None:
    L = log
    c, s, p, i, sp = L["categories"], L["side_effects"], L["price"], L["ingredients"], L["splits"]
    md = f"""# Pre-processing report

Generated by `src/preprocess.py`. All numbers are reproducible with `SEED = {SEED}`.

## (i) Duplicates
| Step | Rows |
|---|---|
| Raw file | {L["raw_rows"]:,} |
| Exact duplicates removed | {L["exact_duplicates_removed"]:,} |
| After exact de-duplication | {L["rows_after_exact_dedup"]:,} |
| Rows identical except price, collapsed (median price kept) | {L["price_only_duplicates_collapsed"]:,} |
| **Final rows** | **{L["rows_after_exact_dedup"] - L["price_only_duplicates_collapsed"]:,}** |

A further {L["rows_flagged_same_name_different_fields"]} rows share a product name with another row but differ in
composition, manufacturer or interactions; they are kept and flagged (`near_dup_name`).
The raw file repeats each product many times (largest category: {c["raw_rows_per_category_max"]:,} raw rows);
after de-duplication categories hold at most {c["rows_per_category_after_dedup"]["max"]:.0f} products, which
suggests the catalogue was scraped with a per-category cap.

## (ii) Missing values (after de-duplication)
{chr(10).join(f"- `{k}`: {v:,}" for k, v in L["missing_after_dedup"].items())}

Only price has missing values. Rows are kept; Task 3 uses `task3_keep` (price present).
Drug interactions are an empty list for most products and are not used by any task.

## (iii) Price
- Parsed from text (`₹1,234.50` → 1234.5). Min ₹{p["min"]:.2f}, median ₹{p["median"]:.2f}, mean ₹{p["mean"]:.2f}, max ₹{p["max"]:,.2f}.
- Skewness {p["skew_raw"]:.1f} on the raw scale vs {p["skew_log1p"]:.2f} after `log1p`, which supports the log target.
- {p["outliers_flagged"]} rows flagged as outliers (1.5×IQR on log price, i.e. outside ₹{p["iqr_bounds_rupees"][0]:.2f}–₹{p["iqr_bounds_rupees"][1]:,.2f});
  flagged, not removed. {p["non_positive"]} non-positive prices.

## (iv) Normalisation
- Text: NFKC unicode, straight quotes, missing spaces after full stops restored, lower-cased.
  The product's own name is replaced by "this medicine" in descriptions so TF-IDF cannot memorise brand names.
- `desc_no_se` drops every sentence that talks about side effects (for Task 2 inputs).
  Share of a row's labels that still appear verbatim in the text: {s["label_mention_rate_desc_clean"]:.1%} in `desc_clean`
  → {s["label_mention_rate_desc_no_se"]:.1%} in `desc_no_se`. The remainder is mostly generic words (e.g. "nausea" in
  dosing advice); worth reporting as residual leakage.
- Ingredients: {i["distinct_compositions_raw"]:,} raw composition strings → {i["distinct_compositions_normalised"]:,} normalised;
  {i["distinct_ingredient_names"]:,} ingredient names, {i["distinct_base_ingredients"]:,} after stripping salt forms
  (hydrochloride, sodium, proxetil, …). Strengths normalised (`500 mg`→`500mg`, `0.5 GM`→`0.5g`);
  {i["strength_mg_parsed_share"]:.1%} of products have every strength convertible to mg (concentrations such as
  `20mg/5ml` or `5%w/v` are kept as strings).
- Ingredient count distribution: {i["n_ingredients_distribution"]}
- Grouping key `ingredient_group` = sorted set of base ingredients → **{i["ingredient_groups"]:,} groups**.
- Dosage form from the product name with regular expressions: {L["dosage_forms"]}
- Manufacturers: {L["manufacturers"]["raw"]} names → {L["manufacturers"]["after_normalisation"]} after merging suffix variants
  (Ltd/Limited/Pvt …). Frequent-vs-"other" grouping is done in `features.py` inside each training fold.

## (v) Side effects
- Split on commas outside brackets, bracketed lay explanations removed, British→American spelling,
  and a small curated variant map (e.g. *injection site reactions* → *injection site reaction*, *hot flushes* → *hot flashes*).
  Antonym pairs (increased/decreased X) are deliberately kept separate.
- {s["distinct_raw_strings"]} raw strings → {s["distinct_after_normalisation"]} labels; mean {s["mean_labels_per_row"]:.1f} labels per product.
- **{s["labels_with_freq_ge_20"]} labels occur ≥ {MIN_LABEL_FREQ} times** and are modelled
  (`side_effect_labels_frequent`). {s["rows_with_no_frequent_label"]} products have none of them (`task2_keep = False`).

## (vi) Categories
- {c["total"]} categories; {c["kept_for_task1"]} have ≥ {MIN_CATEGORY_SIZE} products and are kept for Task 1,
  {c["dropped"]} are dropped ({c["rows_dropped_for_task1"]} rows). Dropping was chosen over merging into an "other"
  class because the small categories are pharmacologically unrelated, so a merged class would be incoherent.
- {c["kept_categories_missing_from_test"]} kept categories have no products in the grouped test set (each has only 1–5
  ingredient groups, so a grouped split cannot always place it on both sides); report this when interpreting per-class test scores.

## Splits
- Test set: {sp["grouped_test_rows"]:,} rows ({sp["grouped_test_share"]:.1%}), held out by `ingredient_group`
  (`StratifiedGroupKFold`, one of 5 folds, stratified by category) — no group appears in both dev and test (asserted).
- Development folds (`StratifiedGroupKFold`, 5 — use as GroupKFold-style CV folds): {sp["grouped_fold_sizes"]}
- Random-split counterparts: `rand_split` / `rand_fold` ({sp["random_test_rows"]:,} test rows).
- Category-size and label-frequency thresholds use label counts only (no input features). Everything fitted on
  inputs (TF-IDF, manufacturer grouping, ingredient vocabulary, scaling) is in `src/features.py` and is fitted
  inside each training fold.

## Output files (`data/processed/`)
- `medicine_clean.csv` — one row per product; list columns use `{LIST_SEP}` as separator.
- `side_effect_vocab.csv`, `category_counts.csv` — label/category counts and whether each is modelled.
- `manual_check_sample.csv` — 100 random rows for the manual label check (proposal, risk ii).
- `preprocessing_log.json` — every number in this report.
"""
    path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/medicine_data.csv", type=Path)
    ap.add_argument("--out", default="data/processed", type=Path)
    ap.add_argument("--report", default="reports/preprocessing_report.md", type=Path)
    a = ap.parse_args()
    if not a.input.exists():
        sys.exit(
            f"Raw data not found at {a.input}.\n"
            "Download medicine_data.csv from https://www.kaggle.com/datasets/mohneesh7/indian-medicine-data\n"
            "and place it there. Only this step needs it: data/processed/ is already in the repository,\n"
            "so every script in scripts/ runs without the raw file."
        )
    out = run(a.input, a.out, a.report)
    print(f"wrote {len(out):,} rows to {a.out / 'medicine_clean.csv'}")
