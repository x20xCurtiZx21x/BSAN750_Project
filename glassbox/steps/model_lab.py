import altair as alt
import pandas as pd
import streamlit as st

from core import coach, data, models, state, ui

ui.header(3, "Train and compare", "Glassbox trains different kinds of model and scores each on cases it didn't learn "
          "from (validation). It recommends the best one, then tests that one once on cases nobody has touched.")
ui.require(state.get("prep") is not None, "Save your choices above to continue.")
df, target, positive, cfg = state.get("df"), state.get("target"), state.get("positive"), state.get("prep")
has_time = data.time_key(df, exclude=cfg.get("not_for_ordering", [])) is not None
problem = models.readiness(df, target, positive, cfg)
if problem:
    st.error(problem, icon=":material/error:")
    ui.halt()
yes = state.yes_label()

with ui.card("how"):
    st.markdown("##### :blue[:material/school:] How the comparison works")
    a, b, c = st.columns(3)
    a.markdown("**1. Set aside the test cases**  \n" + (
        "The most recent cases are put away untouched (the test set), because the model will be used on future cases."
        if has_time else "A random quarter of the cases is put away untouched (the test set)."))
    b.markdown("**2. Validation**  \nEach model learns on two thirds of the rest and is scored on the third it "
               "didn't see, three times over (cross-validation). Every choice is made here.")
    c.markdown("**3. One test**  \nOnly the model you take forward is scored on the test set, once. That score is "
               "the honest preview of real use.")

    st.markdown("##### :blue[:material/model_training:] The four models")
    models_box = st.container()  # filled below, once the advanced settings are known

    with st.expander("Advanced settings", icon=":material/settings:"):
        s1, s2 = st.columns(2)
        sizes = sorted({v for v in (5000, 10000, 20000, 50000) if v < len(df)} | {len(df)})
        default = models.DEFAULT_SAMPLE if models.DEFAULT_SAMPLE in sizes else sizes[-1]
        sample = s1.select_slider("Cases to use (fewer is faster)", sizes, value=default,
                                  format_func=lambda v: f"{v:,}" if v < len(df) else f"all {v:,}")
        test_size = s2.slider("Share set aside for testing", 0.1, 0.4, 0.25, 0.05, format="%.2f")
        split_opts = (["Most recent cases", "Random cases"] if has_time else ["Random cases"])
        split_label = st.radio("Which cases go into the test set?", split_opts, horizontal=True,
                               help="Testing on the most recent cases mimics real use: learn from the past, predict "
                                    "the future.")
        s3, s4 = st.columns(2)
        dedupe = s3.checkbox("Remove exact duplicate rows first", value=True,
                             help="A copy in both the training data and the test set would be a test case the "
                                  "model has already seen.")
        tune = s4.checkbox("Let each model try a few settings (tuning)", value=True,
                           help="Each model tries four settings during validation and keeps the best one.")
        st.markdown("**What each model tunes**")
        for name, (_, param, grid, text) in models.ZOO.items():
            st.caption(f"**{name}**: {text.split('. ', 1)[1] if '. ' in text else text} Tries `{param}` = {grid}.")
    split = "time" if split_label.startswith("Most recent") else "random"

    with models_box:
        with st.spinner("Taking a quick first look at your data…"):
            quick = models.quick_look(df, target, positive, cfg, sample=sample, test_size=test_size, split=split,
                                      dedupe=dedupe)
        names = []
        for col, (name, (_, _, _, text)) in zip(st.columns(len(models.ZOO)), models.ZOO.items()):
            with col:
                if st.checkbox(name, value=True, key=f"use_model::{name}"):
                    names.append(name)
                st.caption(text.split(". ")[0] + ".")
                if name == quick["pick"]:
                    st.markdown(":blue-badge[:material/star: Suggestion]")
    go = st.button("Train the models", type="primary", icon=":material/play_arrow:")

if go and not names:
    st.warning("Tick at least one model to train.", icon=":material/warning:")
if go and names:
    bar = st.progress(0.0, "Starting…")
    lab = models.train_cached(df, target, positive, cfg, names, sample=sample, test_size=test_size,
                              split=split, dedupe=dedupe,
                              tune=tune, progress=lambda f, t: bar.progress(f, t))
    state.set("lab", lab)
    bar.empty()

lab = state.get("lab")
if lab is None:
    st.caption(("Online, Glassbox trains on 5,000 cases by default so it stays quick on shared servers; you can use "
                "more under Advanced settings. " if models.HOSTED else "")
               + ("Training takes about a minute with the example data." if data.DEMO["name"] == state.get("dataset_name")
                  and not models.HOSTED else "Training takes from a few seconds to a few minutes, depending on the "
                  "size of the data and how busy the server is."))
    ui.halt()

res, info = lab["results"], lab["split_info"]
split_text = (f"trained on cases up to {info['train_period'][1]}; tested on {info['test_period'][0]} to "
              f"{info['test_period'][1]}" if info["split"] == "time" else "test cases picked at random")
st.caption(f"{info['n_train']:,} cases to learn from and {info['n_test']:,} set aside for testing ({split_text})."
           + (f" {info['duplicates_removed']:,} duplicate rows removed first." if info["duplicates_removed"] else ""))

# ---------------------------------------------------------------- validation results
st.subheader("Validation results")
st.markdown("The **ranking score** says how often a model gives a higher chance to a real "
            f"“{yes}” case than to one that isn't: **0.5 is a coin flip, 1.0 is perfect.**")
scores = pd.DataFrame({"model": list(res), "score": [r["cv_auc"] for r in res.values()]})
rec = lab.get("recommended") or lab["best"]
scores["best"] = scores["model"] == rec
lo = max(0.5, float(scores["score"].min()) - 0.05)
bars = alt.Chart(scores).mark_bar(cornerRadiusEnd=4).encode(
    x=alt.X("score:Q", title="Ranking score in validation",
            scale=alt.Scale(domain=[lo, 1.0], clamp=True)),  # clamp: bars start at the axis edge (else blank)
    y=alt.Y("model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200), scale=alt.Scale(paddingInner=0.35)),
    color=alt.condition("datum.best", alt.value(ui.BLUE), alt.value("#c7c7cc")),
    tooltip=["model", alt.Tooltip("score:Q", format=".3f", title="ranking score")])
labels = bars.mark_text(align="left", dx=6, color="#1d1d1f").encode(text=alt.Text("score:Q", format=".3f"))
run_id = "|".join(f"{n}:{r['cv_auc']:.5f}" for n, r in res.items())  # a fresh chart for every training run
ui.chart((bars + labels).properties(height=44 * len(scores) + 40), key=f"validation::{run_id}")

with st.expander("Show the details: numbers, curves and tuning", icon=":material/show_chart:"):
    table = pd.DataFrame({
        n: {"Ranking score (AUC)": r["cv_auc"], "Wobble between rounds (±)": r["cv_std"],
            "Alerts that were right": r["val"]["Precision"], f"Real “{yes}” cases caught": r["val"]["Recall"],
            "Seconds": r["seconds"]}
        for n, r in res.items()}).T.sort_values("Ranking score (AUC)", ascending=False)
    ui.table(table.style.format("{:.3f}", subset=["Ranking score (AUC)", "Wobble between rounds (±)"])
             .format("{:.0%}", subset=["Alerts that were right", f"Real “{yes}” cases caught"])
             .format("{:.0f}", subset=["Seconds"]))
    st.caption("“Alerts that were right” and “cases caught” assume an alert at a 50% chance. Step 5 picks a better "
               "threshold from your costs.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**ROC curves**: the higher and further left, the better the ranking")
        roc = pd.concat([pd.DataFrame({"False alarm rate": v["val"]["roc"][0], "Catch rate": v["val"]["roc"][1],
                                       "model": n}) for n, v in res.items()])
        ui.chart(alt.Chart(roc).mark_line(strokeWidth=2).encode(x="False alarm rate", y="Catch rate",
                                                                color=alt.Color("model", title=None)),
                 key=f"roc::{run_id}")
    with c2:
        pick = st.selectbox("Tuning curve for", list(res), index=list(res).index(rec))
        rr = res[pick]
        if rr["curve"] is not None:
            long = rr["curve"].melt("value", var_name="set", value_name="AUC")
            long["set"] = long["set"].map({"train AUC": "cases it learned from", "validation AUC": "unseen cases"})
            ui.chart(alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("value:N", title=rr["param"], sort=None), y=alt.Y("AUC:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("set", title=None)), key=f"tuning::{pick}::{run_id}")
        st.markdown(models.tuning_story(pick, rr))

# ---------------------------------------------------------------- recommendation
st.subheader("Recommendation")
names_ranked = list(scores.sort_values("score", ascending=False)["model"])
with ui.card("rec"):
    st.markdown(f"##### :blue[:material/verified:] Take the **{rec.lower()}** model forward")
    st.markdown(coach.recommendation(lab))
    chosen = st.selectbox("Model to take forward", names_ranked, index=names_ranked.index(lab["chosen"]),
                          format_func=lambda n: n + ("  (recommended)" if n == rec else ""),
                          help="You can overrule the recommendation, for example to use a model that is easier to "
                               "explain to others.")
    if chosen != rec:
        st.caption(f"You picked the {chosen.lower()} model instead of the recommendation. That's fine; the test "
                   "below now scores your pick.")
if chosen != lab["chosen"]:
    models.choose(lab, chosen)
    st.session_state.decision = None

# ---------------------------------------------------------------- test
st.subheader("Test result")
r = res[chosen]
t = r["test"]
with ui.card("exam"):
    a, b = st.columns([1, 2])
    a.metric("Ranking score on the test set", f"{t['ROC AUC']:.2f}", f"{t['ROC AUC'] - r['cv_auc']:+.2f} vs. validation",
             delta_color="off")
    b.markdown(f"Shown one real “{yes}” case and one other, the {chosen.lower()} model gave the “{yes}” case the higher "
               f"chance **{t['ROC AUC']:.0%} of the time**, on {info['n_test']:,} cases it had never seen.")

warning = coach.too_good(lab, state.get("report"), cfg)
if warning:
    st.warning(warning, icon=":material/report:")
ui.coach(**coach.model_lab(lab, yes, warning), page="Model lab")
