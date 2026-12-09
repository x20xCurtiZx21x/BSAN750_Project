from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from core import coach, data, models, state, ui

ui.header(3, "Train and compare", "Glassbox trains four different kinds of model and compares them fairly, like "
          "students taking practice tests. The best one then sits a final exam on cases it has never seen.")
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
    a.markdown("**1. Set aside a final exam**  \n" + (
        "The most recent cases are put away, untouched, because the model will be used on future cases."
        if has_time else "A random quarter of the cases is put away, untouched."))
    b.markdown("**2. Practice rounds**  \nEach model learns on part of the rest and is quizzed on the part it didn't "
               "see, three times over. Every choice is made here.")
    c.markdown("**3. One final exam**  \nOnly the winner is scored on the set-aside cases, once. That score is the "
               "honest preview of real use.")

    with st.expander("Advanced settings", icon=":material/settings:"):
        names = st.multiselect("Models to train", list(models.ZOO), default=list(models.ZOO))
        s1, s2 = st.columns(2)
        sizes = sorted({v for v in (5000, 10000, 20000, 50000) if v < len(df)} | {len(df)})
        sample = s1.select_slider("Cases to use (fewer is faster)", sizes,
                                  value=min(20000, len(df)) if 20000 in sizes else sizes[-1],
                                  format_func=lambda v: f"{v:,}" if v < len(df) else f"all {v:,}")
        test_size = s2.slider("Share set aside for the final exam", 0.1, 0.4, 0.25, 0.05, format="%.2f")
        split_opts = (["Most recent cases", "Random cases"] if has_time else ["Random cases"])
        split_label = st.radio("Which cases go into the final exam?", split_opts, horizontal=True,
                               help="Testing on the most recent cases mimics real use: learn from the past, predict "
                                    "the future.")
        s3, s4 = st.columns(2)
        dedupe = s3.checkbox("Remove exact duplicate rows first", value=True,
                             help="A copy in both the learning data and the exam would be an exam question the "
                                  "model has already seen.")
        tune = s4.checkbox("Let each model try a few settings (tuning)", value=True,
                           help="Each model tries four settings in the practice rounds and keeps the best one.")
        st.markdown("**The four models**")
        for name, (_, param, grid, text) in models.ZOO.items():
            st.caption(f"**{name}**: {text} Tuned setting: `{param}`, trying {grid}.")
    go = st.button("Train the models", type="primary", icon=":material/play_arrow:")

if go and names:
    bar = st.progress(0.0, "Starting…")
    lab = models.train_cached(df, target, positive, cfg, names, sample=sample, test_size=test_size,
                              split="time" if split_label.startswith("Most recent") else "random", dedupe=dedupe,
                              tune=tune, progress=lambda f, t: bar.progress(f, t))
    state.set("lab", lab)
    st.session_state.pop("model_to_take_forward", None)
    bar.empty()

lab = state.get("lab")
if lab is None:
    st.caption("Training takes about a minute with the example data.")
    ui.halt()

res, info = lab["results"], lab["split_info"]
split_text = (f"learned from cases up to {info['train_period'][1]}; final exam on {info['test_period'][0]} to "
              f"{info['test_period'][1]}" if info["split"] == "time" else "final-exam cases picked at random")
st.caption(f"{info['n_train']:,} cases to learn from and {info['n_test']:,} set aside ({split_text})."
           + (f" {info['duplicates_removed']:,} duplicate rows removed first." if info["duplicates_removed"] else ""))

# ---------------------------------------------------------------- practice results
st.subheader("Practice results")
st.markdown("The **ranking score** says how often a model gives a higher chance to a real "
            f"“{yes}” case than to one that isn't: **0.5 is a coin flip, 1.0 is perfect.**")
scores = pd.DataFrame({"model": list(res), "score": [r["cv_auc"] for r in res.values()]})
scores["best"] = scores["model"] == lab["best"]
axis_title = "Ranking score in the practice rounds"
rows = []
for model, score, best in scores.sort_values("score", ascending=False).itertuples(index=False, name=None):
    color = ui.BLUE if best else "#c7c7cc"
    rows.append(
        f'<span>{escape(model)}</span>'
        f'<span class="gb-practice-track" aria-hidden="true">'
        f'<span style="width:{score:.1%};background:{color}"></span></span>'
        f'<span class="gb-practice-score">{score:.3f}</span>'
    )
st.html(
    '<style>'
    '.gb-practice-chart { display:grid; grid-template-columns:minmax(0, 8.5rem) minmax(0, 1fr) auto;'
    ' gap:0.6rem; align-items:center; font-size:0.875rem; }'
    '.gb-practice-track { display:block; height:1.25rem; background:#e8e8ed; border-radius:5px; }'
    '.gb-practice-track > span { display:block; height:100%; border-radius:5px; }'
    '.gb-practice-score { font-variant-numeric:tabular-nums; }'
    '.gb-practice-axis { grid-column:2; display:flex; justify-content:space-between; color:#424245; }'
    '.gb-practice-title { grid-column:2 / 4; text-align:center; color:#424245; }'
    '</style>'
    f'<div class="gb-practice-chart" role="group" aria-label="{axis_title}">'
    + "".join(rows)
    + '<span class="gb-practice-axis" aria-hidden="true"><span>0.0</span><span>0.5</span><span>1.0</span></span>'
    f'<span class="gb-practice-title">{axis_title}</span></div>'
)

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
                                                                color=alt.Color("model", title=None)))
    with c2:
        pick = st.selectbox("Tuning curve for", list(res), index=list(res).index(lab["best"]))
        rr = res[pick]
        if rr["curve"] is not None:
            long = rr["curve"].melt("value", var_name="set", value_name="AUC")
            long["set"] = long["set"].map({"train AUC": "cases it learned from", "validation AUC": "unseen cases"})
            ui.chart(alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("value:N", title=rr["param"], sort=None), y=alt.Y("AUC:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("set", title=None)))
        st.markdown(models.tuning_story(pick, rr))

# ---------------------------------------------------------------- final exam
st.subheader("The final exam")
names_ranked = list(scores.sort_values("score", ascending=False)["model"])
chosen = st.selectbox("Model to take forward", names_ranked, index=names_ranked.index(lab["best"]),
                      key="model_to_take_forward",
                      help="Glassbox suggests the best practice score. You can pick a simpler model if the "
                           "difference is tiny.")
if chosen != lab["chosen"]:
    models.choose(lab, chosen)
    st.session_state.decision = None
r = res[chosen]
t = r["test"]
with ui.card("exam"):
    a, b = st.columns([1, 2])
    a.metric("Ranking score on the exam", f"{t['ROC AUC']:.2f}", f"{t['ROC AUC'] - r['cv_auc']:+.2f} vs. practice",
             delta_color="off")
    b.markdown(f"Shown one real “{yes}” case and one other, the {chosen.lower()} model gave the “{yes}” case the higher "
               f"chance **{t['ROC AUC']:.0%} of the time**, on {info['n_test']:,} cases it had never seen.")

ui.coach(**coach.model_lab(lab, yes), page="Model lab")
