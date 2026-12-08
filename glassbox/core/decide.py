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
