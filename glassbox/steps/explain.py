import altair as alt
import numpy as np
import streamlit as st

from core import coach, data, decide, explain, state, ui

ui.header(4, "See why", "What does the model pay attention to overall, and why did it give one particular case "
          "the chance it did?")
ui.require(state.get("lab") is not None)
lab, target, positive = state.get("lab"), state.get("target"), state.get("positive")
yes = state.yes_label()
res = lab["results"]
name = lab["chosen"]  # only the model taken forward has been tested, so only it is explained here
st.caption(f"Explaining the {name.lower()} model you took forward in step 3.")
model = res[name]["model"]
X_test, y_test = lab["X_test"], lab["y_test"]

# ---------------------------------------------------------------- overall
st.subheader("What the model pays attention to")
key = f"importance::{name}"
if key not in lab:
    with st.spinner("Scrambling each detail in turn to see how much the model needs it…"):
        lab[key] = explain.global_importance(model, X_test, y_test)
imp = lab[key]
lab["importance"] = imp  # shared with the AI coach
# show each detail's share of everything the model relies on: easier to read than a drop in ranking score
drops = imp["AUC drop"].clip(lower=0)
total = float(drops.sum())
shares = imp.assign(share=drops / total if total else 0.0)
used = shares[shares["share"] >= 0.01].head(12)
unused = list(shares.loc[shares["share"] < 0.01, "feature"])
st.markdown("Each bar shows how much of the model's predictions rest on that detail. **Longer bar = the model "
            "leans on it more.**")
bars = alt.Chart(used).mark_bar(color=ui.BLUE, cornerRadiusEnd=4).encode(
    x=alt.X("share:Q", title="Share of what the model relies on", axis=alt.Axis(format="%")),
    y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
    tooltip=["feature", alt.Tooltip("share:Q", format=".0%", title="share"),
             alt.Tooltip("AUC drop:Q", format=".3f", title="drop in ranking score without it")])
labels = bars.mark_text(align="left", dx=5, color="#1d1d1f").encode(text=alt.Text("share:Q", format=".0%"))
ui.chart((bars + labels).properties(height=min(40 + 30 * len(used), 400)),
         key=f"imp::{name}::{X_test.shape[1]}::{len(X_test)}")
with st.expander("How is this measured?", icon=":material/help:"):
    st.markdown("Glassbox takes the test cases and **shuffles one column at a time**, so that column's values no "
                "longer belong to the right case, then checks how much worse the predictions get. If the predictions "
                "barely change, the model wasn't using that column. If they get much worse, the model relied on it. "
                "The bars split the total damage between the columns. (Data scientists call this *permutation "
                "importance*.)")
if unused:
    st.caption("Barely used (under 1%): " + ", ".join(f"`{c}`" for c in unused) + ".")
left_out = [c for c in (state.get("prep") or {}).get("drop", []) if c in state.get("df").columns]
if left_out:
    shown = ", ".join(f"`{c}`" for c in left_out[:6]) + (f" and {len(left_out) - 6} more" if len(left_out) > 6 else "")
    st.caption(f"The model can only use the {X_test.shape[1]} details you kept in step 2. Left out: {shown}.")
ui.coach(**coach.explain(imp, name), page="Explain")

# ---------------------------------------------------------------- one case
st.subheader("Look at one case")
proba = res[name]["test_proba"]
# the threshold from step 5, worked out from the current amounts (step 5 is drawn below this section)
threshold = decide.recommended(lab, *decide.current_costs(), name)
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
        tooltip=["feature", "value", "typical", alt.Tooltip("times:Q", format=".2f", title="× odds")]),
        key=f"case::{i}::{threshold}")
    st.caption(f"Uses the {threshold:.0%} action threshold from step 5.")
with st.expander("All details of this case", icon=":material/list:"):
    ui.table(row.T.rename(columns={row.index[0]: "value"}).astype(str))

