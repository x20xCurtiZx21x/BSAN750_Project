"""Model zoo, cross-validated tuning and selection, and a final check on an untouched test set."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from core.data import binary_target, labelled, time_key
from core.prep import build_preprocessor, to_frame

# name -> (factory, tuned hyperparameter, values to try, what it means in plain English)
ZOO = {
    "Logistic regression": (
        lambda: LogisticRegression(max_iter=2000),
        "C", [0.01, 0.1, 1, 10],
        "Gives each detail a weight and adds them up. The easiest to explain, and a strong baseline. "
        "C controls how freely the weights can grow: smaller C = simpler model.",
    ),
    "Random forest": (
        lambda: RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=0),
        "max_depth", [6, 12, 20, None],
        "Hundreds of yes/no question trees vote together. Picks up combinations of details on its own. "
        "max_depth limits how many questions each tree may ask (None = no limit); deeper trees can memorise.",
    ),
    "Gradient boosting": (
        lambda: HistGradientBoostingClassifier(random_state=0),
        "max_depth", [3, 6, 10, None],
        "Builds question trees one after another, each fixing the mistakes of the last. Often the most accurate on "
        "spreadsheet data. max_depth controls how complex each tree is (None = limited only by its 31 leaves).",
    ),
    "Neural network": (
        lambda: MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=0),
        "alpha", [1e-4, 1e-3, 1e-2, 1e-1],
        "Layers of simple units that learn their own combinations of details. Flexible, but the hardest to explain. "
        "alpha keeps it from getting too wiggly: bigger alpha = smoother, simpler model.",
    ),
}


def make_split(df, target, positive, cfg, sample, test_size, split="random", dedupe=True, seed=0):
    """Hold out a test set that is not touched again until the final check.

    split="random": a stratified random share. split="time": train on the earliest rows, test on the latest,
    which is closer to how the model would be used (scoring future cases)."""
    d = labelled(df, target)
    info = {"rows_available": len(d), "unlabelled_dropped": len(df) - len(d), "duplicates_removed": 0, "split": split}
    df = d
    if dedupe:
        d = d.drop_duplicates()
        info["duplicates_removed"] = len(df) - len(d)
    if len(d) > sample:
        d = d.sample(sample, random_state=seed)
    X = to_frame(d, target, cfg)
    y = binary_target(d, target, positive)
    if split == "time":
        t = time_key(d, exclude=cfg.get("not_for_ordering", []))
        order = t.sort_values(kind="stable").index
        n_test = int(round(len(d) * test_size))
        tr, te = order[:-n_test], order[-n_test:]
        X_train, X_test, y_train, y_test = X.loc[tr], X.loc[te], y.loc[tr], y.loc[te]
        info["time_column"] = t.name
        info["train_period"] = (str(t.loc[tr].min().date()), str(t.loc[tr].max().date()))
        info["test_period"] = (str(t.loc[te].min().date()), str(t.loc[te].max().date()))
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    # test rows that look exactly like a training row (after dropping columns, distinct bookings can coincide)
    h = lambda frame: pd.util.hash_pandas_object(frame.astype(str), index=False)  # noqa: E731
    info["test_rows_matching_train"] = int(h(X_test).isin(set(h(X_train))).sum())
    info["n_train"], info["n_test"] = len(X_train), len(X_test)
    return X_train, X_test, y_train, y_test, info


MIN_PER_CLASS = 15  # fewer cases than this per outcome and the scores are mostly noise


def readiness(df, target, positive, cfg, dedupe=True) -> str | None:
    """Why the data cannot be modelled yet, or None if it can."""
    from core.prep import split_columns
    feats, _, _ = split_columns(df, target, cfg)
    if not feats:
        return "Every column is left out. Keep at least one in step 2, Choose the inputs."
    d = labelled(df, target)
    d = d.drop_duplicates() if dedupe else d
    y = binary_target(d, target, positive)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if min(n_pos, n_neg) < MIN_PER_CLASS:
        return (f"There are only {n_pos:,} “{positive}” cases and {n_neg:,} others. Glassbox needs at least "
                f"{MIN_PER_CLASS} of each to learn from some and fairly test on others. Try a bigger file.")
    return None


def metrics(y, p, threshold=0.5) -> dict:
    pred = (p >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "ROC AUC": roc_auc_score(y, p),
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "roc": (fpr, tpr),
    }


def train(df, target, positive, cfg, names, sample=20000, test_size=0.25, split="random", dedupe=True,
          tune=True, cv=3, progress=None) -> dict:
    """Train each model on the training rows only.

    Every choice is made from cross-validation inside the training rows: the hyperparameter, which model is best,
    and (on the Decide page) the cutoff, using out-of-fold predictions. The test rows are only scored, and their
    labels are only used for the final check of the chosen model."""
    X_train, X_test, y_train, y_test, info = make_split(df, target, positive, cfg, sample, test_size, split, dedupe)
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=0)
    results = {}
    steps = 2 * len(names)
    for i, name in enumerate(names):
        factory, param, grid, _ = ZOO[name]
        pipe = Pipeline([("prep", build_preprocessor(df, target, cfg)), ("model", factory())])
        t0 = time.time()
        if progress:
            progress(2 * i / steps, f"{name}: cross-validating{' and tuning' if tune else ''}…")
        if tune:
            search = GridSearchCV(pipe, {f"model__{param}": grid}, cv=folds, scoring="roc_auc",
                                  return_train_score=True, n_jobs=1)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best = search.best_params_[f"model__{param}"]
            cvr = search.cv_results_
            cv_auc, cv_std = float(search.best_score_), float(cvr["std_test_score"][search.best_index_])
            curve = pd.DataFrame({"value": [str(v) for v in grid], "train AUC": cvr["mean_train_score"],
                                  "validation AUC": cvr["mean_test_score"]})
        else:
            scores = cross_validate(pipe, X_train, y_train, cv=folds, scoring="roc_auc")["test_score"]
            cv_auc, cv_std = float(scores.mean()), float(scores.std())
            model = clone(pipe).fit(X_train, y_train)
            best = model.named_steps["model"].get_params()[param]
            curve = None
        if progress:
            progress((2 * i + 1) / steps, f"{name}: out-of-fold predictions…")
        # each training row scored by a model that did not see it: used to compare models and to pick the cutoff
        oof = cross_val_predict(clone(model), X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        results[name] = {
            "model": model, "param": param, "best": best, "curve": curve,
            "cv_auc": cv_auc, "cv_std": cv_std,
            "oof": oof, "val": metrics(y_train, oof),
            "seconds": time.time() - t0,
        }
    best_name = max(results, key=lambda n: results[n]["cv_auc"])
    lab = {"results": results, "best": best_name, "chosen": None, "X_train": X_train, "X_test": X_test,
           "y_train": y_train, "y_test": y_test, "base_rate": float(y_train.mean()), "split_info": info,
           "settings": {"sample": sample, "test_size": test_size, "split": split, "dedupe": dedupe,
                        "tune": tune, "cv": cv}}
    choose(lab, best_name)
    if progress:
        progress(1.0, "Done")
    return lab


def choose(lab: dict, name: str) -> dict:
    """Carry one model forward and run its final check on the test set."""
    r = lab["results"][name]
    if "test" not in r:
        proba = r["model"].predict_proba(lab["X_test"])[:, 1]
        r["test"] = metrics(lab["y_test"], proba)
        r["test_proba"] = proba
    if lab["chosen"] != name:
        for other_name, other in lab["results"].items():
            if other_name != name:
                other.pop("test_proba", None)
                other.pop("test", None)
        lab.pop("importance", None)
    lab["chosen"] = name
    return r["test"]


def confusion(y, p, threshold) -> dict:
    y = np.asarray(y)
    act = p >= threshold
    return {"TP": int(np.sum(act & (y == 1))), "FP": int(np.sum(act & (y == 0))),
            "FN": int(np.sum(~act & (y == 1))), "TN": int(np.sum(~act & (y == 0)))}


def tuning_story(name, r) -> str:
    """Plain-English summary of what tuning found."""
    c = r["curve"]
    if c is None:
        return f"Trained with its standard setting ({r['param']} = {r['best']})."
    i = int(np.argmax(c["validation AUC"]))
    gap = float(c["train AUC"].iloc[i] - c["validation AUC"].iloc[i])
    text = (f"Tried {r['param']} = {', '.join(c['value'])}. The best practice score "
            f"({c['validation AUC'].iloc[i]:.3f}) came with {r['param']} = {c['value'].iloc[i]}. ")
    if gap > 0.05:
        text += (f"It scores {gap:.2f} higher on cases it learned from than on unseen ones, so it partly "
                 "**memorises** (overfitting). A simpler setting or more data would help.")
    elif gap < 0.01:
        text += "It scores about the same on seen and unseen cases, so there is no sign of memorising."
    else:
        text += f"The small gap between seen and unseen cases ({gap:.3f}) is normal."
    if c["value"].iloc[i] == "None":
        text += f" The best choice is **no limit** on {r['param']}; the practice rounds keep that honest."
    elif 0 < i == len(c) - 1:
        text += f" That is the **largest value tried**, so an even larger {r['param']} might do better still."
    elif i == 0 and len(c) > 1:
        text += f" That is the **smallest value tried**, so an even smaller {r['param']} might do better still."
    return text


_TRAINED: "OrderedDict[tuple, dict]" = OrderedDict()  # finished runs, newest last (a plain cache: Streamlit's own
_LOCK = threading.Lock()                              # cache would replay the progress bar and fail on a re-run)


def train_cached(df, target, positive, cfg, names, progress=None, **settings) -> dict:
    """train(), remembered: the same data and settings come back instantly (handy when re-running a demo).
    Each call gets its own copy of the bookkeeping, so one session's choices never leak into another's."""
    import json
    settings = {"sample": 20000, "test_size": 0.25, "split": "random", "dedupe": True, "tune": True, **settings}
    key = (len(df), tuple(map(str, df.columns)), int(pd.util.hash_pandas_object(df, index=False).sum()), str(target),
           str(positive), json.dumps(cfg, sort_keys=True, default=str), tuple(names),
           json.dumps(settings, sort_keys=True))
    with _LOCK:
        lab = _TRAINED.get(key)
    if lab is None:
        lab = train(df, target, positive, cfg, list(names), progress=progress, **settings)
        with _LOCK:
            _TRAINED[key] = lab
            while len(_TRAINED) > 6:
                _TRAINED.popitem(last=False)
    lab = dict(lab)
    lab["results"] = {name: dict(result) for name, result in lab["results"].items()}
    lab = {k: v for k, v in lab.items() if not str(k).startswith("importance")}
    choose(lab, lab["best"])
    return lab
