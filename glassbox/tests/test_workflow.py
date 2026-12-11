"""Focused checks of the full Glassbox workflow, without the web interface.

Run from the glassbox folder:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from core import data, decide, explain, models, prep

FAST = ["Logistic regression", "Gradient boosting"]


@pytest.fixture(scope="module")
def demo():
    df = data.load_demo()
    report = data.health_report(df, "Cancelled", "Yes")
    late = {**report["timing_suspects"], "Room type given": "", "Changes to the booking": "", "Special requests": "",
            "Days on waiting list": ""}
    timing = {"point": "", "unavailable": {c: w for c, w in late.items() if c in df.columns}}
    cfg = prep.suggest(df, "is_canceled", report, timing)
    return df, report, cfg


@pytest.fixture(scope="module")
def upload():
    """A made-up CSV like a user might bring: integer counts, a date column, a code column and missing values."""
    rng = np.random.default_rng(1)
    n = 3000
    visits = rng.integers(0, 12, n)
    tenure = rng.integers(1, 60, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    p = 1 / (1 + np.exp(-(-1.5 + 0.25 * visits - 0.03 * tenure + (plan == "basic") * 0.8)))
    df = pd.DataFrame({
        "signup_date": pd.date_range("2022-01-01", periods=n, freq="6h").astype(str),
        "visits": visits, "tenure_months": tenure, "plan": plan,
        "region_code": rng.integers(1, 9, n),
        "spend": np.where(rng.random(n) < 0.05, np.nan, rng.gamma(2, 30, n)),
        "churned": np.where(rng.random(n) < p, "yes", "no"),
    })
    report = data.health_report(df, "churned", "yes")
    cfg = prep.suggest(df, "churned", report, {"point": "At renewal", "unavailable": {}})
    return df, report, cfg


def test_data_check_finds_leakage_and_timing_problems(demo):
    df, report, cfg = demo
    assert {"Booking status", "Booking status date"} <= set(report["leakage"])
    assert "Parking spaces" in report["timing_suspects"]
    for c in ["Booking status", "Room type given", "Changes to the booking", "Parking spaces", "Arrival year"]:
        assert c in cfg["drop"], c


@pytest.mark.parametrize("split", ["random", "time"])
def test_choices_never_use_test_labels(demo, split):
    df, _, cfg = demo
    lab = models.train(df, "Cancelled", "Yes", cfg, FAST, sample=4000, split=split, tune=False)
    info = lab["split_info"]
    assert info["duplicates_removed"] == 31994
    assert info["n_train"] + info["n_test"] == 4000
    assert not set(lab["X_train"].index) & set(lab["X_test"].index)
    # the best model is the best on cross-validation, whatever the test says
    assert lab["best"] == max(lab["results"], key=lambda n: lab["results"][n]["cv_auc"])
    # out-of-fold predictions cover exactly the training rows
    r = lab["results"][lab["chosen"]]
    assert len(r["oof"]) == len(lab["y_train"])
    if split == "time":
        assert info["time_column"] == "arrival date"
        assert info["train_period"][0] >= "2015-07-01" and info["test_period"][1] <= "2017-08-31"
        assert info["train_period"][1] <= info["test_period"][0]


def test_only_training_winner_receives_final_evaluation(upload, monkeypatch):
    df, _, cfg = upload
    X_train, X_test, y_train, y_test, info = models.make_split(df, "churned", "yes", cfg, 800, 0.25)
    predict = models.Pipeline.predict_proba
    score = models.metrics

    for labels in (y_test, 1 - y_test):
        events = []

        def track_predictions(self, X, **kwargs):
            if X is X_test:
                events.append(("predict", self))
            return predict(self, X, **kwargs)

        def track_metrics(y, probabilities):
            events.append(("final" if y is labels else "practice", None))
            return score(y, probabilities)

        monkeypatch.setattr(models, "make_split", lambda *args: (X_train, X_test, y_train, labels, info))
        monkeypatch.setattr(models.Pipeline, "predict_proba", track_predictions)
        monkeypatch.setattr(models, "metrics", track_metrics)
        lab = models.train(df, "churned", "yes", cfg, FAST, tune=False)
        winner = lab["chosen"]
        result = lab["results"][winner]

        assert winner == models.recommend(lab["results"])  # chosen from validation only
        assert events == [("practice", None)] * len(FAST) + [("predict", result["model"]), ("final", None)]
        assert [name for name, r in lab["results"].items() if "test_proba" in r or "test" in r] == [winner]

        if labels is y_test:
            original_winner = winner
            original_auc = result["test"]["ROC AUC"]
        else:
            assert winner == original_winner
            assert result["test"]["ROC AUC"] == pytest.approx(1 - original_auc)


def test_recommendation_prefers_simpler_model_when_tied():
    res = {"Logistic regression": {"cv_auc": 0.900, "cv_std": 0.004},
           "Gradient boosting": {"cv_auc": 0.903, "cv_std": 0.004},
           "Neural network": {"cv_auc": 0.904, "cv_std": 0.004}}
    assert models.recommend(res) == "Logistic regression"  # all within the wobble: simplest wins
    res["Gradient boosting"]["cv_auc"] = 0.95
    assert models.recommend(res) == "Gradient boosting"    # a clear lead wins
    trees = {"Random forest": {"cv_auc": 0.745, "cv_std": 0.006}, "Gradient boosting": {"cv_auc": 0.741, "cv_std": 0.006},
             "Logistic regression": {"cv_auc": 0.727, "cv_std": 0.006}}
    assert models.recommend(trees) == "Random forest"      # equally complex: the higher score wins


def test_quick_look_only_uses_training_cases(upload, monkeypatch):
    df, _, cfg = upload
    seen = []
    real = models.cross_validate
    monkeypatch.setattr(models, "cross_validate", lambda pipe, X, y, **kw: (seen.append(set(X.index)), real(pipe, X, y, **kw))[1])
    q = models.quick_look(df, "churned", "yes", cfg, sample=2000, test_size=0.25)
    _, X_test, _, _, _ = models.make_split(df, "churned", "yes", cfg, 2000, 0.25)
    assert q["pick"] in models.ZOO and all(not (s & set(X_test.index)) for s in seen)


def test_switching_model_keeps_only_current_holdout_results(upload):
    df, _, cfg = upload
    lab = models.train(df, "churned", "yes", cfg, FAST, sample=800, tune=False)
    original = lab["chosen"]
    alternate = next(name for name in FAST if name != original)
    for name in (original, alternate, original):
        models.choose(lab, name)
        assert lab["chosen"] == name
        for candidate, result in lab["results"].items():
            assert ("test_proba" in result) == (candidate == name)


def test_cutoff_comes_from_validation(demo):
    df, _, cfg = demo
    lab = models.train(df, "Cancelled", "Yes", cfg, FAST, sample=4000, tune=False)
    r = lab["results"][lab["chosen"]]
    costs = dict(gain_tp=60, cost_fp=25, cost_fn=90)
    val = decide.threshold_table(lab["y_train"].to_numpy(), r["oof"], **costs)
    cut = float(decide.best_row(val)["threshold"])
    assert 0.05 <= cut <= 0.95
    assert decide.break_even(**costs) == pytest.approx(25 / 175)
    sens = decide.sensitivity(lab["y_train"].to_numpy(), r["oof"], **costs)
    assert len(sens) == 6


def test_what_if_works_on_many_cases(demo):
    df, _, cfg = demo
    lab = models.train(df, "Cancelled", "Yes", cfg, FAST, sample=3000, tune=False)
    X_train = lab["X_train"].copy()
    for c in X_train.columns:  # integer columns used to crash the what-if search
        if pd.api.types.is_numeric_dtype(X_train[c]) and explain.whole_numbers(X_train[c]):
            X_train[c] = X_train[c].astype("int64")
    ref = explain.typical_values(X_train)
    for name in FAST:
        model = lab["results"][name]["model"]
        for i in range(0, len(lab["X_test"]), 37):
            row = lab["X_test"].iloc[[i]]
            contrib = explain.contributions(model, row, ref)
            w = explain.what_if(model, row, X_train, list(contrib["feature"].head(6)))
            explain.walkthrough(model, row, ref, lab["base_rate"], contrib, w)
            f = w["feature"] if w else None
            if f and pd.api.types.is_numeric_dtype(X_train[f]) and explain.whole_numbers(X_train[f]):
                assert float(w["to"]).is_integer()  # never suggests 2.5 children


def test_uploaded_csv_runs_end_to_end(upload):
    df, report, cfg = upload
    assert data.time_key(df) is not None
    for split in ["random", "time"]:
        lab = models.train(df, "churned", "yes", cfg, FAST, sample=len(df), split=split, tune=True)
        r = lab["results"][lab["chosen"]]
        assert 0.5 < r["cv_auc"] < 1 and 0.5 < r["test"]["ROC AUC"] < 1
        row = lab["X_test"].iloc[[0]]
        ref = explain.typical_values(lab["X_train"])
        contrib = explain.contributions(r["model"], row, ref)
        explain.what_if(r["model"], row, lab["X_train"], list(contrib["feature"].head(6)))
        explain.global_importance(r["model"], lab["X_test"], lab["y_test"], n=500)


def test_uploads_with_odd_formats(tmp_path):
    df = pd.DataFrame({"städte": ["München", "Köln"] * 30, "x": range(60), "churn": ["ja", "nein", "nein"] * 20})
    for sep, enc in [(";", "cp1252"), ("\t", "utf-8"), (",", "latin-1")]:
        p = tmp_path / "f.csv"
        df.to_csv(p, sep=sep, index=False, encoding=enc)
        with open(p, "rb") as fh:
            got = data.load_upload(fh)
        assert list(got.columns) == ["städte", "x", "churn"] and got.shape == (60, 3)
    assert data.default_positive(["nein", "ja"]) == "ja"
    assert data.guess_target(df) == "churn"


def test_blank_cells_keep_a_number_column_numeric(tmp_path):
    # like Telco churn's TotalCharges: a money column where a few cells hold a single space
    p = tmp_path / "charges.csv"
    p.write_text("id,total,churn\n" + "".join(f"c{i},{'  ' if i % 50 == 0 else i * 1.5},{'Yes' if i % 3 else 'No'}\n"
                                              for i in range(300)), encoding="utf-8")
    got = data.load_upload(p)
    assert pd.api.types.is_numeric_dtype(got["total"]) and got["total"].isna().sum() == 6
    report = data.health_report(got, "churn", "Yes")
    assert "total" not in prep.suggest(got, "churn", report, {"point": "", "unavailable": {}})["drop"]


def test_readiness_blocks_hopeless_data():
    tiny = pd.DataFrame({"a": range(100), "y": [1] * 5 + [0] * 95})
    cfg = {"drop": [], "as_category": [], "max_categories": 15}
    assert "at least" in models.readiness(tiny, "y", 1, cfg)
    assert "Every column" in models.readiness(tiny, "y", 1, {**cfg, "drop": ["a"]})


def test_ai_written_code_is_checked_and_sandboxed(demo):
    from core import analyst

    df = demo[0]
    for bad in ["import os\nresult = 1", "result = df.to_csv('x.csv')", "result = pd.read_csv('x')",
                "result = df.__class__", "result = getattr(df, 'x')", "result = open('x')", "x = 1"]:
        with pytest.raises(analyst.UnsafeCode):
            analyst.check(bad)
    out = analyst.run('result = (df["Cancelled"] == "Yes").groupby(df["Hotel"]).mean().round(3)', df)
    assert list(out.columns) == ["Hotel", "Cancelled"] and len(out) == 2
    with pytest.raises(TimeoutError):
        analyst.run("result = sum(i for i in range(10**12))", df.head(), time_limit=2)


def test_warns_when_scores_are_too_good(demo):
    from core import coach

    df, report, cfg = demo
    leaky = {**cfg, "drop": [c for c in cfg["drop"] if c != "Booking status"]}  # let the answer back in
    lab = models.train(df, "Cancelled", "Yes", leaky, ["Logistic regression"], sample=3000, tune=False)
    warning = coach.too_good(lab, report, leaky)
    assert warning and "Booking status" in warning
    honest = models.train(df, "Cancelled", "Yes", cfg, ["Logistic regression"], sample=3000, tune=False)
    assert coach.too_good(honest, report, cfg) is None


def test_cache_key_ignores_drop_order_and_reason_wording():
    # the AI coach words its reasons differently each session; a repeated demo should still hit the cache
    a = {"drop": ["Parking spaces", "Room type given"], "drop_reasons": {"Room type given": "Assigned at check in."},
         "as_category": ["agent"], "max_categories": 15, "not_for_ordering": ["Parking spaces", "Room type given"]}
    b = {"drop": ["Room type given", "Parking spaces"], "drop_reasons": {"Room type given": "You marked it."},
         "as_category": ["agent"], "max_categories": 15, "not_for_ordering": ["Room type given", "Parking spaces"]}
    assert models._cfg_key(a) == models._cfg_key(b)
    assert models._cfg_key(a) != models._cfg_key({**a, "drop": ["Parking spaces"]})
