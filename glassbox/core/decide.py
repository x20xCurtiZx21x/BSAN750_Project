"""Turn probabilities into a business decision: pick the cutoff that maximises expected value."""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_table(y_true, proba, gain_tp, cost_fp, cost_fn, gain_tn=0.0) -> pd.DataFrame:
    """Expected value of acting on every row scored at or above each threshold."""
    y = np.asarray(y_true)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        act = proba >= t
        tp = int(np.sum(act & (y == 1))); fp = int(np.sum(act & (y == 0)))
        fn = int(np.sum(~act & (y == 1))); tn = int(np.sum(~act & (y == 0)))
        value = tp * gain_tp - fp * cost_fp - fn * cost_fn + tn * gain_tn
        rows.append({"threshold": t, "flagged": tp + fp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "value": value, "value per 1,000": 1000 * value / len(y)})
    return pd.DataFrame(rows)


def baselines(y_true, gain_tp, cost_fp, cost_fn, gain_tn=0.0) -> dict:
    """What happens if you act on nobody, or on everybody."""
    y = np.asarray(y_true)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    nobody = -pos * cost_fn + neg * gain_tn
    everybody = pos * gain_tp - neg * cost_fp
    return {"act on nobody": 1000 * nobody / len(y), "act on everybody": 1000 * everybody / len(y)}


def row_at(tab: pd.DataFrame, threshold: float) -> pd.Series:
    """The row of a threshold table closest to a given cutoff."""
    return tab.loc[(tab["threshold"] - threshold).abs().idxmin()]


def best_row(tab: pd.DataFrame) -> pd.Series:
    return tab.loc[tab["value"].idxmax()]


def break_even(gain_tp, cost_fp, cost_fn) -> float | None:
    """Acting on a case with probability p is worth p*(gain_tp + cost_fn) - (1-p)*cost_fp.
    That is positive once p > cost_fp / (cost_fp + gain_tp + cost_fn), if the probabilities are accurate."""
    total = cost_fp + gain_tp + cost_fn
    return cost_fp / total if total > 0 else None


def sensitivity(y_true, proba, gain_tp, cost_fp, cost_fn) -> pd.DataFrame:
    """Best cutoff when each assumption is halved or doubled, one at a time."""
    base = {"gain_tp": gain_tp, "cost_fp": cost_fp, "cost_fn": cost_fn}
    labels = {"gain_tp": "Value of a catch", "cost_fp": "Cost of a false alarm", "cost_fn": "Cost of a miss"}
    rows = []
    for key, label in labels.items():
        for f in (0.5, 2.0):
            args = dict(base)
            args[key] = base[key] * f
            b = best_row(threshold_table(y_true, proba, **args))
            rows.append({"assumption": f"{label} ×{f:g} (${args[key]:,.0f})", "best cutoff": float(b["threshold"]),
                         "value per 1,000": float(b["value per 1,000"])})
    return pd.DataFrame(rows)


def recommended(lab: dict, gain_tp, cost_fp, cost_fn, name: str | None = None) -> float:
    """The action threshold chosen in validation (out-of-fold predictions), never on the test set."""
    r = lab["results"][name or lab["chosen"]]
    return float(best_row(threshold_table(lab["y_train"].to_numpy(), r["oof"], gain_tp, cost_fp, cost_fn))["threshold"])


# What acting on a flagged case means and what each outcome is worth. The AI coach suggests this for each dataset
# (scenario()); without it, these neutral starting values are used and the user types their own.
GENERIC = {"yes_word": "", "case_noun": "case", "action": "act on it", "gain": 50.0, "fp": 20.0, "fn": 50.0,
           "gain_example": "", "fp_example": "", "fn_example": "",
           "reaction": "someone you contact may behave differently because of it", "source": "default"}


def _clean_scenario(raw: dict) -> dict:
    """Keep only sensible values from the AI's suggestion; anything missing or odd falls back to GENERIC."""
    out = dict(GENERIC, source="ai")
    for k in ("yes_word", "case_noun", "action", "gain_example", "fp_example", "fn_example", "reaction"):
        v = " ".join(str(raw.get(k) or "").split()).strip(" .")
        if v and len(v) <= (30 if k in ("yes_word", "case_noun") else 140):
            out[k] = v[0].lower() + v[1:] if k in ("yes_word", "case_noun", "action") and v[1:2].islower() else v
    for k in ("gain", "fp", "fn"):
        try:
            v = float(str(raw.get(k)).replace("$", "").replace(",", ""))
            if 0 <= v <= 1e7:
                out[k] = round(v)
        except (TypeError, ValueError):
            pass
    return out


def scenario(create: bool = True) -> dict:
    """The decision setting for the current dataset and target, asked from the AI coach once and then remembered.
    With create=False it never calls the AI: it returns what is known so far, or the neutral defaults."""
    import streamlit as st

    from core import llm

    s = st.session_state
    key = f"scenario::{s.get('dataset_name')}::{s.get('target')}::{s.get('positive')}"
    if key in s:
        return s[key]
    if not (create and s.get("target") and s.get("df") is not None and llm.available()):
        return dict(GENERIC)
    with st.spinner("The AI coach is thinking about how you'd use the predictions…"):
        try:
            s[key] = _clean_scenario(llm.suggest_scenario(s.df, s.target, s.positive, s.get("dataset_name") or ""))
        except Exception as e:  # noqa: BLE001 - fall back to neutral defaults and say why
            s[key] = dict(GENERIC, error=llm.friendly_error(e))
    return s[key]


def current_costs() -> tuple[float, float, float]:
    """The amounts typed in step 5, or the suggested starting values if step 5 hasn't been shown yet."""
    import streamlit as st

    sc = scenario(create=False)
    s = st.session_state
    return (float(s.get("cost_gain", sc["gain"])), float(s.get("cost_fp", sc["fp"])),
            float(s.get("cost_fn", sc["fn"])))
