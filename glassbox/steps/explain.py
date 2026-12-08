import altair as alt
import numpy as np
import streamlit as st

from core import coach, explain, state, ui

ui.header(4, "See why", "What does the model pay attention to overall, and why did it give one particular case "
          "the chance it did?")
ui.require(state.get("lab") is not None)
lab, target, positive = state.get("lab"), state.get("target"), state.get("positive")
yes = state.yes_label()
res = lab["results"]
name = lab["chosen"]
if len(res) > 1:
    with st.expander("Look at a different model", icon=":material/swap_horiz:"):
        name = st.selectbox("Model", list(res), index=list(res).index(lab["chosen"]))
model = res[name]["model"]
X_test, y_test = lab["X_test"], lab["y_test"]

# ---------------------------------------------------------------- overall
st.subheader("What the model pays attention to")
key = f"importance::{name}"
if key not in lab:
    with st.spinner("Scrambling each detail in turn to see how much the model needs it…"):
        lab[key] = explain.global_importance(model, X_test, y_test)
imp = lab[key]
if name == lab["chosen"]:
    lab["importance"] = imp  # shared with the AI coach
top = imp.head(12)
ui.chart(alt.Chart(top).mark_bar(color=ui.BLUE, cornerRadiusEnd=4).encode(
    x=alt.X("AUC drop:Q", title="How much worse the model gets without it"),
    y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
    tooltip=["feature", alt.Tooltip("AUC drop:Q", format=".3f", title="drop in ranking score")]))
st.caption("Longer bar = the model relies on it more. Measured by scrambling one column at a time and seeing how much "
           "worse the model gets on the final-exam cases (permutation importance).")
ui.coach(**coach.explain(imp, name), page="Explain")

# ---------------------------------------------------------------- one case
st.subheader("Look at one case")
proba = res[name]["test_proba"]
threshold = (state.get("decision") or {}).get("threshold", 0.5)
order = np.argsort(proba)
modes = ["A close call", "Most likely", "Least likely", "A random one"]
pick_mode = (st.segmented_control("Show me", modes, default=modes[0]) if hasattr(st, "segmented_control")
             else st.radio("Show me", modes, horizontal=True)) or modes[0]
if pick_mode == "Most likely":
    i = order[-1]
elif pick_mode == "Least likely":
    i = order[0]
elif pick_mode == "A close call":
    i = int(np.argmin(np.abs(proba - threshold)))
else:
    i = int(st.session_state.setdefault("random_case", np.random.default_rng().integers(len(proba)))) % len(proba)
    if st.button("Another one", icon=":material/shuffle:"):
        st.session_state.random_case = int(np.random.default_rng().integers(len(proba)))
        st.rerun()
row = X_test.iloc[[i]]
actual = int(y_test.iloc[i])

ref = explain.typical_values(lab["X_train"])
contrib = explain.contributions(model, row, ref)
whatif = explain.what_if(model, row, lab["X_train"], list(contrib["feature"].head(6)), threshold=threshold)

left, right = st.columns([1, 1], gap="large")
with left, ui.card("case"):
    for line in explain.walkthrough(model, row, ref, lab["base_rate"], contrib, whatif, positive_label=yes,
                                     threshold=threshold):
        st.markdown(line)
    st.caption(f"What actually happened: this case was {'“' + yes + '”' if actual else 'not “' + yes + '”'}. “2× more "
               "likely” compares the odds with a typical case; it shows how the model reacts, not cause and effect.")
with right:
    show = contrib.head(8).copy()
    show["value"] = show["value"].map(explain.fmt_value)
    show["typical"] = show["typical"].map(explain.fmt_value)
    show["label"] = show["feature"] + " = " + show["value"]
    show["times"] = np.exp(show["effect"])
    st.markdown(f"**What moved this case's chance of “{yes}”**")
    ui.chart(alt.Chart(show).mark_bar(cornerRadiusEnd=4).properties(height=300).encode(
        x=alt.X("effect:Q", title="← less likely · more likely →"),
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.condition("datum.effect > 0", alt.value(ui.ORANGE), alt.value(ui.BLUE)),
        tooltip=["feature", "value", "typical", alt.Tooltip("times:Q", format=".2f", title="× odds")]))
    if threshold != 0.5:
        st.caption(f"Uses your action threshold of {threshold:.0%} from step 5.")
with st.expander("All details of this case", icon=":material/list:"):
    ui.table(row.T.rename(columns={row.index[0]: "value"}).astype(str))

