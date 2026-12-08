import json

import altair as alt
import pandas as pd
import streamlit as st

from core import coach, data, decide, llm, state, ui
from core.coach import gain, money

ui.header(5, "Decide", "A chance isn't a decision. Tell Glassbox what each kind of right and wrong call is worth to "
          "you, and it finds how sure the model should be before you act.")
ui.require(state.get("lab") is not None)
lab, target, positive = state.get("lab"), state.get("target"), state.get("positive")
demo = state.get("dataset_name") == data.DEMO["name"]
name = lab["chosen"]
yes = state.yes_label()
r = lab["results"][name]

# ---------------------------------------------------------------- values
with ui.card("values"):
    st.markdown("##### :blue[:material/payments:] What is each outcome worth to you?")
    if demo:
        st.caption("When the model flags a booking, the hotel **acts**: it asks for a deposit or overbooks that room. "
                   "Rough guesses are fine; you'll see how much they matter.")
        c1, c2, c3 = st.columns(3)
        gain_tp = c1.number_input("Caught a real cancellation: you gain ($)", 0.0, value=60.0, step=5.0, format="%.0f",
                                  help="For example, the room is resold or the deposit is kept.")
        cost_fp = c2.number_input("False alarm: it costs ($)", 0.0, value=25.0, step=5.0, format="%.0f",
                                  help="For example, an annoyed guest, a discount to keep them, or a guest who has to "
                                       "be moved because of overbooking.")
        cost_fn = c3.number_input("Missed cancellation: it costs ($)", 0.0, value=90.0, step=5.0, format="%.0f",
                                  help="For example, a room that stays empty for the night.")
    else:
        st.caption("When the model flags a case, you **act** on it. Rough guesses are fine; you'll see how much they "
                   "matter.")
        c1, c2, c3 = st.columns(3)
        gain_tp = c1.number_input(f"Caught a real “{yes}”: you gain ($)", 0.0, value=50.0, step=5.0, format="%.0f")
        cost_fp = c2.number_input("False alarm: it costs ($)", 0.0, value=20.0, step=5.0, format="%.0f")
        cost_fn = c3.number_input(f"Missed a real “{yes}”: it costs ($)", 0.0, value=50.0, step=5.0, format="%.0f")

# the threshold is chosen in the practice rounds (each case scored by a model that didn't learn from it) ...
y_val, p_val = lab["y_train"].to_numpy(), r["oof"]
val = decide.threshold_table(y_val, p_val, gain_tp, cost_fp, cost_fn)
cut = float(decide.best_row(val)["threshold"])
# ... and only then checked on the final-exam cases
y_test, p_test = lab["y_test"].to_numpy(), r["test_proba"]
test = decide.threshold_table(y_test, p_test, gain_tp, cost_fp, cost_fn)
at_cut, at50 = decide.row_at(test, cut), decide.row_at(test, 0.5)
base = decide.baselines(y_test, gain_tp, cost_fp, cost_fn)
sens = decide.sensitivity(y_val, p_val, gain_tp, cost_fp, cost_fn)
caught = at_cut["TP"] / max(1, at_cut["TP"] + at_cut["FN"])

# ---------------------------------------------------------------- recommendation
st.subheader("The recommendation")
with ui.card("reco"):
    st.markdown(f"### Act when the chance of “{yes}” is **{cut:.0%} or more**")
    m = st.columns(3)
    m[0].metric("Value per 1,000 cases", money(at_cut["value per 1,000"]),
                f"{at_cut['value per 1,000'] - at50['value per 1,000']:+,.0f} vs. 50%")
    m[1].metric("Cases you'd act on", f"{at_cut['flagged'] / len(y_test):.0%}")
    m[2].metric(f"Real “{yes}” cases caught", f"{caught:.0%}")
    st.caption((f"Checked on {len(y_test):,} final-exam cases that played no part in choosing it. For comparison, "
                f"doing nothing means {gain(base['act on nobody'])} per 1,000 cases, and acting on every case "
                f"{gain(base['act on everybody'])}.").replace("$", "\\$"))

curves = pd.concat([val.assign(rows="Practice rounds"), test.assign(rows="Final exam")])
line = alt.Chart(curves).mark_line(strokeWidth=2.5).encode(
    x=alt.X("threshold:Q", title="Act when the chance is at least…", axis=alt.Axis(format="%")),
    y=alt.Y("value per 1,000:Q", title="Value per 1,000 cases ($)"),
    color=alt.Color("rows:N", title=None, legend=alt.Legend(orient="top"),
                    scale=alt.Scale(domain=["Practice rounds", "Final exam"],
                                    range=[ui.GRAY, ui.BLUE])),
    tooltip=[alt.Tooltip("rows", title=" "), alt.Tooltip("threshold:Q", format=".0%", title="threshold"),
             alt.Tooltip("value per 1,000:Q", format="$,.0f", title="value per 1,000"),
             alt.Tooltip("flagged", title="cases flagged")])
rule = alt.Chart(pd.DataFrame({"threshold": [cut]})).mark_rule(color=ui.ORANGE, strokeDash=[4, 4]).encode(
    x="threshold:Q")
ui.chart((line + rule).properties(height=320))
st.caption("Each point on a line is one possible threshold. Glassbox picks the best point on the grey line (practice "
           "rounds, marked by the dashed line), then checks it on the blue line (the final exam).")

with st.expander("What if my amounts are off?", icon=":material/tune:"):
    ui.table(sens.rename(columns={"assumption": "If…", "best cutoff": "Best threshold",
                                  "value per 1,000": "Value per 1,000"})
             .style.format({"Best threshold": "{:.0%}", "Value per 1,000": "${:,.0f}"}), hide_index=True)
    st.caption("Each row halves or doubles one amount and finds the best threshold again.")

ui.coach(**coach.decide(cut, decide.break_even(gain_tp, cost_fp, cost_fn), at_cut, at50, base["act on nobody"],
                        sens, yes, demo), page="Decide")

st.session_state.decision = {
    "model": name, "threshold": cut, "chosen_on": "practice rounds (out-of-fold predictions)",
    "test_value_per_1000": float(at_cut["value per 1,000"]), "test_value_per_1000_at_50pct": float(at50["value per 1,000"]),
    "do_nothing_per_1000": float(base["act on nobody"]), "gain_tp": gain_tp, "cost_fp": cost_fp, "cost_fn": cost_fn,
    "break_even_probability": decide.break_even(gain_tp, cost_fp, cost_fn),
    "test_recall": float(caught), "test_flagged_share": float(at_cut["flagged"] / len(y_test)),
    "sensitivity_cutoff_range": [float(sens["best cutoff"].min()), float(sens["best cutoff"].max())],
}

# ---------------------------------------------------------------- take it with you
st.subheader("Take it with you")
action = "asking for a deposit or overbooking" if demo else "acting on these predictions"
memo = coach.memo(state.get("dataset_name"), target, positive, yes, state.get("timing"), lab, st.session_state.decision,
                  st.session_state.decision["sensitivity_cutoff_range"], action)
key = json.dumps(st.session_state.decision, default=str)
flagged = lab["X_test"].assign(chance=p_test).query("chance >= @cut").sort_values("chance", ascending=False)
c1, c2, c3 = st.columns(3)
c1.download_button("Decision memo", memo, "glassbox_decision_memo.md", "text/markdown", icon=":material/description:",
                   help="A one-page summary to share, built from the numbers above.")
c2.download_button(f"The {len(flagged):,} flagged cases", flagged.to_csv(index=True), "glassbox_action_list.csv",
                   "text/csv", icon=":material/download:", help="The final-exam cases the model would act on.")
if llm.available() and c3.button("Rewrite the memo for a manager", icon=":material/auto_awesome:"):
    with st.spinner("Writing…"):
        try:
            st.session_state.ai_memo = (key, llm.complete([
                {"role": "system", "content": "Rewrite this decision memo for a busy manager with no data background. "
                 "Keep every number exactly as given, keep the caveats, and stay under 250 words. Markdown."},
                {"role": "user", "content": memo}]))
        except Exception as e:
            st.warning(llm.friendly_error(e))
ai_memo = st.session_state.get("ai_memo")
with st.expander("Read the memo", icon=":material/article:", expanded=bool(ai_memo and ai_memo[0] == key)):
    if ai_memo and ai_memo[0] == key:
        st.markdown(llm.md(ai_memo[1]))
        st.download_button("Download this version", ai_memo[1], "glassbox_decision_memo_ai.md", "text/markdown")
        st.caption("Rewritten by the AI from the memo below; check its numbers against it.")
        st.divider()
    st.markdown(llm.md(memo))
