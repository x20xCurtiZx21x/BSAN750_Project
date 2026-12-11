"""Loading data and the plain-English data health check, including a leakage detector."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEMO = {
    "name": "Hotel bookings (Portugal, 2015–2017)",
    "file": DATA_DIR / "hotel_bookings.csv.gz",
    "target": "Cancelled",
    "positive": "Yes",
    "question": "Which bookings are likely to be cancelled, and should the hotel ask for a deposit or overbook?",
}

# The raw file uses database-style names (is_canceled, adr, ...). The app shows plain-English names and values.
DEMO_COLUMNS = {
    "hotel": "Hotel",
    "is_canceled": "Cancelled",
    "lead_time": "Days booked in advance",
    "arrival_date_year": "Arrival year",
    "arrival_date_month": "Arrival month",
    "arrival_date_week_number": "Arrival week of year",
    "arrival_date_day_of_month": "Arrival day of month",
    "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Weeknights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "meal": "Meal plan",
    "country": "Country",
    "market_segment": "Market segment",
    "distribution_channel": "Booking channel",
    "is_repeated_guest": "Returning guest",
    "previous_cancellations": "Guest's past cancellations",
    "previous_bookings_not_canceled": "Guest's past completed bookings",
    "reserved_room_type": "Room type booked",
    "assigned_room_type": "Room type given",
    "booking_changes": "Changes to the booking",
    "deposit_type": "Deposit",
    "agent": "Travel agent ID",
    "company": "Company ID",
    "days_in_waiting_list": "Days on waiting list",
    "customer_type": "Booking type",
    "adr": "Price per night in EUR",
    "required_car_parking_spaces": "Parking spaces",
    "total_of_special_requests": "Special requests",
    "reservation_status": "Booking status",
    "reservation_status_date": "Booking status date",
}
DEMO_VALUES = {  # one-to-one relabelling, so no two groups are merged
    "Cancelled": {0: "No", 1: "Yes"},
    "Returning guest": {0: "No", 1: "Yes"},
    "Meal plan": {"BB": "Breakfast", "HB": "Half board", "FB": "Full board", "SC": "No meals",
                  "Undefined": "Not specified"},
    "Market segment": {"Online TA": "Online travel agent", "Offline TA/TO": "Travel agent or tour operator",
                       "Complementary": "Complimentary", "Undefined": "Not specified"},
    "Booking channel": {"TA/TO": "Travel agent or tour operator", "GDS": "Global booking system",
                        "Undefined": "Not specified"},
    "Booking type": {"Transient": "Individual", "Transient-Party": "Linked to other bookings",
                     "Contract": "Contract", "Group": "Group"},
    "Booking status": {"Canceled": "Cancelled", "Check-Out": "Stayed", "No-Show": "No-show"},
}

MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                         "September", "October", "November", "December"], 1)}
LEAKAGE_AUC = 0.95   # a single column this predictive is "too good to be true"
ID_UNIQUE_RATIO = 0.9


@st.cache_data(show_spinner="Loading the example…")
def load_demo() -> pd.DataFrame:
    df = pd.read_csv(DEMO["file"]).rename(columns=DEMO_COLUMNS)
    for col, mapping in DEMO_VALUES.items():
        df[col] = df[col].map(lambda v, m=mapping: m.get(v, v))
    return df


def load_upload(file) -> pd.DataFrame:
    """Read a CSV whatever its separator (, ; tab |) or encoding (UTF-8, Excel's Windows encoding)."""
    raw = file.read() if hasattr(file, "read") else Path(file).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    import csv
    from io import StringIO
    try:
        sep = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    # skipinitialspace: a cell holding only spaces becomes missing instead of turning a number column into text
    df = pd.read_csv(StringIO(text), sep=sep, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


YES_WORDS = ("1", "1.0", "true", "yes", "y", "ja", "si", "sí", "won", "churn", "churned", "default", "fraud",
             "canceled", "cancelled", "positive", "bad")


def default_positive(values: list):
    """Guess which outcome value means 'yes': a yes-like word, else the rarer value."""
    for v in values:
        if str(v).strip().lower() in YES_WORDS:
            return v
    return values[-1]


TARGET_HINTS = ("target", "label", "outcome", "y", "class", "churn", "churned", "default", "fraud", "cancel",
                "canceled", "cancelled", "is", "status", "response", "converted", "won", "left", "attrition")


def guess_target(df: pd.DataFrame):
    """The most likely outcome column: a yes/no column whose name sounds like an outcome, else the last yes/no one."""
    binary = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
    if not binary:
        return df.columns[-1]
    named = [c for c in binary if set(name_tokens(c)) & set(TARGET_HINTS) - {"is"}]
    return (named or binary)[-1]


def labelled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows where the outcome is known. Rows without an outcome cannot be used to learn or to test."""
    return df[df[target].notna()]


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def binary_target(df: pd.DataFrame, target: str, positive) -> pd.Series:
    return (df[target] == positive).astype(int)


def single_feature_auc(x: pd.Series, y: pd.Series) -> float:
    """How well one column on its own separates the classes (0.5 = useless, 1.0 = perfect)."""
    if x.nunique(dropna=True) <= 1:
        return 0.5
    if is_numeric(x):
        score = x.fillna(x.median())
    else:  # categorical: score each category by its positive rate, learned on the *other* half of the rows
        cat = x.astype("string").fillna("(missing)")  # (in-sample rates would make any ID column look perfect)
        half = np.arange(len(cat)) % 2 == 0
        score = pd.Series(float(y.mean()), index=cat.index)
        for fit, apply in ((half, ~half), (~half, half)):
            rates = y[fit].groupby(cat[fit]).mean()
            score[apply] = cat[apply].map(rates).astype(float).fillna(float(y[fit].mean())).to_numpy()
    try:
        auc = roc_auc_score(y, score)
    except ValueError:
        return 0.5
    return float(max(auc, 1 - auc))


def health_report(df: pd.DataFrame, target: str, positive, sample: int = 20000, seed: int = 0) -> dict:
    """Everything the Data check page shows, computed once and stored in session state."""
    unlabelled = int(df[target].isna().sum())
    df = labelled(df, target)
    y_full = binary_target(df, target, positive)
    d = df.sample(min(sample, len(df)), random_state=seed) if len(df) > sample else df
    y = binary_target(d, target, positive)
    features = [c for c in df.columns if c != target]

    profile = []
    for c in features:
        s = df[c]
        profile.append({
            "column": c,
            "type": "number" if is_numeric(s) else "category",
            "missing %": round(100 * s.isna().mean(), 1),
            "unique values": int(s.nunique(dropna=True)),
            "example": str(s.dropna().iloc[0]) if s.notna().any() else "",
        })
    profile = pd.DataFrame(profile)

    issues = []  # (severity, column, message)
    auc = {c: single_feature_auc(d[c], y) for c in features}
    for c in features:
        s = df[c]
        miss = s.isna().mean()
        if auc[c] >= LEAKAGE_AUC:
            issues.append(("high", c, f"On its own it predicts the answer almost perfectly (ranking score {auc[c]:.2f} out of 1). It is "
                                      "probably filled in *after* the outcome (data leakage), so it is left out."))
        if miss > 0.6:
            issues.append(("medium", c, f"{miss:.0%} of rows are blank here. A mostly empty column rarely helps, so it is left out."))
        elif miss > 0:
            issues.append(("low", c, f"{miss:.1%} of rows are blank. Glassbox fills these in."))
        if s.nunique(dropna=True) <= 1:
            issues.append(("medium", c, "Every row has the same value, so it can't help tell cases apart."))
        elif not is_numeric(s) and s.nunique() / max(1, s.notna().sum()) > ID_UNIQUE_RATIO:
            issues.append(("medium", c, "Almost every row has a different value, like an ID number or a comment. That can't carry over "
                                        "to new cases, so it is left out."))
        elif (is_numeric(s) and looks_like_code(c) and s.nunique() / max(1, s.notna().sum()) > ID_UNIQUE_RATIO):
            issues.append(("medium", c, "A different number on almost every row, and the name says it is an ID. An ID can't "
                                        "carry over to new cases, so it is left out."))

    # columns derived from a leaky column (e.g. Booking status -> Booking status date) leak too
    leaky = [c for c in features if auc[c] >= LEAKAGE_AUC]
    for c in features:
        if c not in leaky and any(c != l and c.lower().startswith(l.lower()) for l in leaky):
            src = next(l for l in leaky if c.lower().startswith(l.lower()))
            leaky.append(c)
            issues.append(("high", c, f"Looks like it comes from `{src}`, which gives the answer away, so it probably "
                                      "does too. It is left out."))

    # a large group with a 0% or 100% rate is often a value recorded at (or after) the outcome
    suspects = {}
    if 0.05 < float(y_full.mean()) < 0.95:
        for c in features:
            if c in leaky or (is_numeric(df[c]) and df[c].nunique() > 50):
                continue
            g = df[c].astype("string").fillna("(missing)")
            t = y_full.groupby(g).agg(["mean", "size"])
            t = t[(t["size"] >= 0.005 * len(df)) & ((t["mean"] == 0) | (t["mean"] == 1))]
            if len(t):
                v, row = t["size"].idxmax(), t.loc[t["size"].idxmax()]
                share = "All" if row["mean"] == 1 else "None"
                suspects[c] = (f"{share} of the {int(row['size']):,} rows where `{c}` is {v} have {target} = "
                               f"{positive}. A big group that always (or never) has the outcome often means the value "
                               "is recorded at or after it.")
                issues.append(("medium", c, suspects[c]))

    dup = int(df.duplicated().sum())
    if dup / len(df) > 0.01:
        issues.append(("medium", "(all columns)", f"{dup:,} rows ({dup / len(df):.0%}) are exact copies of another row. They "
                       "may be genuine (identical group bookings, say), but a copy that ends up in both the learning "
                       "data and the test set makes the model look better than it is. Glassbox removes them."))

    pos_rate = float(y_full.mean())
    if pos_rate < 0.1 or pos_rate > 0.9:
        issues.append(("medium", target, f"Only {min(pos_rate, 1 - pos_rate):.1%} of rows have the rarer answer. A model "
                                         "that always guessed the common answer would look accurate but be useless, "
                                         "so Glassbox judges models on how well they rank and catch cases instead."))

    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda t: order[t[0]])
    return {
        "unlabelled": unlabelled,
        "rows": len(df),
        "cols": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "missing_cells_pct": round(100 * df.isna().mean().mean(), 2),
        "positive_rate": pos_rate,
        "profile": profile,
        "issues": issues,
        "single_auc": dict(sorted(auc.items(), key=lambda kv: -kv[1])),
        "leakage": leaky,
        "timing_suspects": suspects,
    }


CODE_HINTS = ("id", "agent", "company", "code", "zip", "postal", "zipcode", "postcode")


def name_tokens(name: str) -> list[str]:
    """'customerID' / 'zip_code' / 'Agent Nr' -> ['customer', 'id'] / ['zip', 'code'] / ['agent', 'nr']"""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def looks_like_code(name: str) -> bool:
    """Numbers that are really labels (agent #9 is not 'more' than agent #3)."""
    return any(t in CODE_HINTS for t in name_tokens(name))


def looks_like_date(s: pd.Series) -> bool:
    """Text values that are calendar dates (checked on a sample)."""
    if is_numeric(s):
        return False
    sample = s.dropna().astype(str).head(300)
    if len(sample) < 20:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pd.to_datetime(sample, errors="coerce")
    return bool(t.notna().mean() >= 0.95 and t.dt.year.min() > 1900)


def time_key(df: pd.DataFrame, exclude=()):
    """A date for each row, used for the 'train on the past, test on the future' split. None if there isn't one."""
    cols = set(df.columns)
    for y, mo, d in (("Arrival year", "Arrival month", "Arrival day of month"),
                     ("arrival_date_year", "arrival_date_month", "arrival_date_day_of_month")):
        if {y, mo, d} <= cols:
            m = df[mo]
            month = m if is_numeric(m) else m.astype(str).str.strip().str.capitalize().map(MONTHS)
            t = pd.to_datetime(pd.DataFrame({"year": df[y], "month": month, "day": df[d]}), errors="coerce")
            if t.notna().mean() > 0.95:
                return t.rename("arrival date")
    def as_date(values: pd.Series) -> pd.Series:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(values, errors="coerce")

    # columns named like dates first, then any text column whose values look like dates
    candidates = [c for c in df.columns if c not in exclude and not is_numeric(df[c])]
    candidates.sort(key=lambda c: not any(w in c.lower() for w in ("date", "datum", "time", "day", "created")))
    for c in candidates:
        if not looks_like_date(df[c]):
            continue
        t = as_date(df[c])
        # a real calendar date: mostly parseable, plausible years, more than a handful of distinct days
        if t.notna().mean() > 0.95 and t.dt.year.min() > 1900 and t.nunique() > 10:
            return t.rename(c)
    return None


def rate_by(df: pd.DataFrame, col: str, target: str, positive, bins: int = 6, top: int = 12) -> pd.DataFrame:
    """Rate of the answer by category, or by range for numbers, for the explore chart.
    Rows come back in a natural order: number ranges from low to high, categories from highest rate to lowest."""
    y = binary_target(df, target, positive)
    s = df[col]
    if is_numeric(s) and s.nunique() > top:
        v = s.dropna()
        biggest = float(v.abs().max()) if len(v) else 0.0
        dec = 0 if biggest >= 10 else 1 if biggest >= 1 else 2  # same precision for every range
        fmt = lambda x: f"{x:,.{dec}f}"  # noqa: E731
        groups = pd.Series("(missing)", index=s.index, dtype=object)
        order = []
        rest = v
        mode = v.mode().iloc[0]
        if (v == mode).mean() >= 0.25:  # a spike (e.g. most guests have 0 past cancellations) gets its own bar
            groups[v.index[v == mode]] = fmt(mode)
            order.append((float(mode), fmt(mode)))
            rest = v[v != mode]
        if rest.nunique() > 1:
            cuts = pd.qcut(rest, q=min(bins, rest.nunique()), duplicates="drop")
            lo_ = float(rest.min())
            for iv in cuts.cat.categories:
                label = f"{fmt(max(iv.left, lo_))} to {fmt(iv.right)}"
                order.append((float(iv.left), label))
            labels = cuts.map(lambda iv: f"{fmt(max(iv.left, lo_))} to {fmt(iv.right)}").astype(object)
            groups[rest.index] = labels.to_numpy()
        elif len(rest):
            groups[rest.index] = fmt(rest.iloc[0])
            order.append((float(rest.iloc[0]), fmt(rest.iloc[0])))
        out = pd.DataFrame({"group": groups, "y": y}).groupby("group")["y"].agg(["mean", "size"])
        out = out.rename(columns={"mean": "rate", "size": "rows"}).reset_index()
        rank = {label: i for i, (_, label) in enumerate(sorted(order))}
        out["order"] = out["group"].map(rank).fillna(len(rank))
        return out.sort_values("order").drop(columns="order").reset_index(drop=True)
    if is_numeric(s):  # 2 children, not 2.0
        groups = s.map(lambda x: "(missing)" if pd.isna(x) else f"{int(x)}" if float(x).is_integer() else f"{x:g}")
    else:
        groups = s.astype("string").fillna("(missing)")
    keep = groups.value_counts().index[:top]
    groups = groups.where(groups.isin(keep), "(other)")
    out = pd.DataFrame({"group": groups.astype(object), "y": y}).groupby("group")["y"].agg(["mean", "size"])
    out = out.rename(columns={"mean": "rate", "size": "rows"}).reset_index()
    if is_numeric(s):  # few distinct numbers (children, nights): keep them in number order
        out["_n"] = pd.to_numeric(out["group"], errors="coerce")
        return out.sort_values("_n", na_position="last").drop(columns="_n").reset_index(drop=True)
    return out.sort_values("rate", ascending=False).reset_index(drop=True)
