"""Turning raw columns into model-ready numbers, with suggestions the user can accept or change."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.data import is_numeric, looks_like_code, looks_like_date


def suggest(df: pd.DataFrame, target: str, report: dict, timing: dict | None = None) -> dict:
    """Default Prep choices, each with a reason shown to the user."""
    drop, reasons = [], {}
    for col, why in ((timing or {}).get("unavailable") or {}).items():  # not known when the prediction is made
        if col in df.columns and col != target:
            drop.append(col)
            point = (timing.get("point") or "").strip()
            reasons[col] = (f"Not known yet {point[0].lower() + point[1:]}. " if point else "Not known yet. ") + why
    for sev, col, msg in report["issues"]:
        if col == target or col in drop or col not in df.columns:
            continue
        if sev == "high" or "same value" in msg or "carry over" in msg or "mostly empty" in msg:
            drop.append(col)
            reasons[col] = msg
    for c in df.columns:  # a calendar year never repeats in the future, so the model cannot use it on new cases
        if (c != target and c not in drop and "year" in c.lower() and is_numeric(df[c])
                and df[c].nunique() <= 30 and df[c].dropna().between(1900, 2100).all()):
            drop.append(c)
            reasons[c] = ("A calendar year. Every future case will have a later year than anything the model learned "
                          "from, so it can't use it. Other date details, like the month, can still capture seasons.")
    for c in df.columns:  # dates stored as text would become one category per day
        if c != target and c not in drop and looks_like_date(df[c]):
            drop.append(c)
            reasons[c] = ("A date. Every day would be its own category, which can't carry over to future dates. "
                          "Glassbox still uses it to put the cases in time order.")
    as_category = [
        c for c in df.columns
        if c != target and c not in drop and is_numeric(df[c])
        and looks_like_code(c)
    ]
    # recorded after the outcome: never use these to order rows for a time-based split either
    after = list((timing or {}).get("unavailable") or {}) + list(report.get("leakage", []))
    return {"drop": drop, "drop_reasons": reasons, "as_category": as_category, "max_categories": 15,
            "not_for_ordering": after}


def split_columns(df: pd.DataFrame, target: str, cfg: dict):
    feats = [c for c in df.columns if c != target and c not in cfg["drop"]]
    num = [c for c in feats if is_numeric(df[c]) and c not in cfg["as_category"]]
    cat = [c for c in feats if c not in num]
    return feats, num, cat


def to_frame(df: pd.DataFrame, target: str, cfg: dict) -> pd.DataFrame:
    """Raw feature frame with code-like numbers cast to text so they are treated as categories."""
    feats, num, cat = split_columns(df, target, cfg)
    X = df[feats].copy()
    for c in num:  # one numeric dtype everywhere, so what-if probes can hold any value
        X[c] = X[c].astype("float64")
    for c in cat:  # missing becomes its own category: "no agent" can itself be informative
        col = X[c]
        if is_numeric(col) and (col.dropna() % 1 == 0).all():
            col = col.astype("Int64")  # agent 19.0 -> "19"
        X[c] = col.astype("string").fillna("(missing)").astype(object)
    return X


def build_preprocessor(df: pd.DataFrame, target: str, cfg: dict) -> ColumnTransformer:
    """Numbers: fill gaps with the median, then standardise. Categories: one-hot encode the most common values."""
    _, num, cat = split_columns(df, target, cfg)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=cfg["max_categories"],
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])
