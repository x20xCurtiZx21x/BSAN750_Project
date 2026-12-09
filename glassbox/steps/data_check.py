import altair as alt
import streamlit as st

from core import coach, data, decide, llm, state, ui

ui.header(1, "Check your data", "First, tell Glassbox what you want to predict. Then it looks through every column "
          "for problems that could make a model look better than it really is.")
ui.require(state.get("df") is not None)
df = state.get("df")

# ---------------------------------------------------------------- what to predict
st.subheader("What do you want to predict?")
binary_cols = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
options = binary_cols + [c for c in df.columns if c not in binary_cols]
current = state.get("target") if state.get("target") in options else data.guess_target(df)
c1, c2 = st.columns(2)
target = c1.selectbox("Which column holds the answer?", options, index=options.index(current),
                      help="The column that records what happened, for example “cancelled: yes/no”. Columns with "
                           "exactly two different values are listed first.")
values = df[target].dropna().unique().tolist()
if len(values) < 2:
    st.error(f"Every row of `{target}` has the same value, so there is nothing to predict. Pick another column.")
    ui.halt()
if len(values) > 20:
    st.warning(f"`{target}` has {len(values):,} different values. Glassbox predicts yes-or-no questions, so pick a "
               "column with only a few values, or add a yes/no column to your file (for example “spent more than "
               "$500”).")
    ui.halt()
pos_default = state.get("positive") if state.get("positive") in values else data.default_positive(values)
positive = c2.selectbox("Which answer are you trying to catch?", values, index=values.index(pos_default),
                        help="The case you want to find early, like “cancelled” or “left”. Every other value "
                             "counts as “no”.")

if target != state.get("target") or positive != state.get("positive"):
    state.set("target", target)
    st.session_state.positive = positive

if state.get("report") is None:
    with st.spinner("Looking through every column…"):
        st.session_state.report = data.health_report(df, target, positive)
report = state.get("report")
decide.scenario()  # the AI coach's words for this question (e.g. “cancelled”) and its starting amounts for step 5
yes = state.yes_label()

m = st.columns(4)
m[0].metric("Rows (cases)", f"{report['rows']:,}")
m[1].metric("Columns (details per case)", report["cols"] - 1)
m[2].metric(f"Share that are “{yes}”", f"{report['positive_rate']:.0%}")
m[3].metric("Exact duplicate rows", f"{report['duplicates']:,}")
if report["unlabelled"]:
    st.info(f"{report['unlabelled']:,} rows have no answer in `{target}`. They are left out: a model can't learn "
            "from, or be checked against, a case whose outcome is unknown.", icon=":material/info:")

# ---------------------------------------------------------------- problems
st.subheader("Things to watch out for")
if report["leakage"]:
    many = len(report["leakage"]) > 1
    st.error("**The answer may be hiding in the data.** " + ", ".join(f"`{c}`" for c in report["leakage"])
             + (" predict" if many else " predicts") + " the outcome almost perfectly on " + ("their" if many else "its")
             + " own, or " + ("look" if many else "looks") + " derived from a column that does. That almost always "
             "means the value is filled in *after* the outcome. A model using it would look perfect in testing and "
             "fail in real life, so Glassbox suggests leaving it out. You decide in step 2.",
             icon=":material/visibility:")
    st.caption("How Glassbox spots this: it checks how well each column predicts the answer on its own (learning from "
               "half the rows, testing on the other half). Real clues rarely score above 0.8 out of 1; a score of 0.95 "
               "or more is flagged. Glassbox can't know when a value is recorded, so the timing question below covers "
               "what this check can't see.")
sev_icon = {"high": ":red[:material/error:]", "medium": ":orange[:material/warning:]", "low": ":gray[:material/info:]"}
later_now = set((state.get("timing") or {}).get("unavailable") or {})  # explained in the timing section below
shown = [i for i in report["issues"] if i[0] != "low" and i[1] not in report["leakage"]
         and not (i[1] in later_now and i[1] in report["timing_suspects"])]
for sev, col, msg in shown[:12]:
    st.markdown(f"{sev_icon[sev]} **`{col}`**: {msg}")
lows = [i for i in report["issues"] if i[0] == "low"]
if lows:
    st.caption(f"Also, {len(lows)} {'column has' if len(lows) == 1 else 'columns have'} a few blanks (" +
               ", ".join(f"`{c}`" for _, c, _ in lows) + "). Glassbox fills those in for you.")
if not report["issues"]:
    st.success("No problems found.", icon=":material/check_circle:")
with st.expander("See every column", icon=":material/table_rows:"):
    ui.table(report["profile"].rename(columns={"column": "Column", "type": "Kind", "missing %": "Blank (%)",
                                               "unique values": "Different values", "example": "Example"}),
             hide_index=True)

# ---------------------------------------------------------------- timing
st.subheader("When would you use the prediction?")
st.markdown("A model can only use information that exists **at the moment you ask it**. Anything recorded later must "
            "be left out, or the model will learn from details it will never have in real life.")
features = [c for c in df.columns if c != target]
name = state.get("dataset_name") or ""
sel_key, ai_key = f"timing_cols::{name}::{target}", f"ai_late::{name}::{target}"
chat_key, extra_key = ai_key + "::chat", ai_key + "::extra"

# The AI coach reads the column names once per dataset and target and suggests what comes too late
if llm.available() and ai_key not in st.session_state:
    with st.spinner("The AI coach is reading your columns…"):
        try:
            st.session_state[ai_key] = llm.suggest_late_columns(df, target, positive, name)
        except Exception as e:  # noqa: BLE001 - any API problem is shown in plain words
            st.session_state[ai_key] = {"moment": "", "columns": {}, "error": llm.friendly_error(e)}
ai = st.session_state.get(ai_key) or {"moment": "", "columns": {}}

reasons = {c: ("data", why) for c, why in report["timing_suspects"].items()}  # patterns found in the data
for c, why in {**ai["columns"], **st.session_state.get(extra_key, {})}.items():
    reasons.setdefault(c, ("ai", why))
reasons = {c: v for c, v in reasons.items() if c in features and c not in report["leakage"]}

if sel_key not in st.session_state:
    st.session_state[sel_key] = [c for c in features if c in reasons]
pending = st.session_state.pop(sel_key + "::pending", None)  # changes accepted in the chat below
if pending:
    cur = [c for c in st.session_state[sel_key] if c not in pending["remove"]]
    st.session_state[sel_key] = cur + [c for c in pending["add"] if c not in cur]

moment = ai.get("moment") or ""
if moment:
    st.markdown(f"The AI coach assumes you ask for the prediction **{moment}**, early enough to act on it. "
                + ("It pre-selected the details that aren't known yet at that moment." if ai["columns"] else
                   "It didn't find any details that come too late, so only patterns found in the data are "
                   "pre-selected."))
elif ai.get("error"):
    st.caption("The AI coach couldn't suggest anything right now, so only patterns found in the data are "
               "pre-selected. " + ai["error"])
    if st.button("Ask the AI coach again", icon=":material/refresh:", key=ai_key + "::retry"):
        for k in (ai_key, sel_key):
            st.session_state.pop(k, None)
        st.rerun()
elif not llm.available():
    st.caption("Only patterns found in the data are pre-selected. With an AI key, the AI coach also suggests "
               "details that come too late.")
picked = st.multiselect("Which of these details would you NOT have yet when you ask for a prediction?", features,
                        key=sel_key, help="Add or remove any. Columns that give the answer away are left out anyway.")
SOURCES = {"data": "found in the data", "ai": "AI coach, worth a second look"}
if picked:
    st.markdown("\n".join(f"- `{c}`: {reasons[c][1]} *({SOURCES[reasons[c][0]]})*" if c in reasons
                          else f"- `{c}`: you added this." for c in picked))
else:
    st.caption("Nothing selected: every detail is treated as known when you ask for a prediction.")

if llm.available():
    with st.expander("Ask the AI coach about this list", icon=":material/auto_awesome:",
                     expanded=bool(st.session_state.get(chat_key))):
        with st.form(ai_key + "::form", clear_on_submit=True, border=False):
            q = st.text_input("Your question", placeholder="Is there anything else I should take out?")
            sent = st.form_submit_button("Ask", icon=":material/send:")
        if sent and q.strip():
            with st.spinner("Thinking…"):
                try:
                    reply = llm.discuss_late_columns(df, target, positive, moment, picked, q.strip(), name)
                except Exception as e:  # noqa: BLE001
                    reply = {"answer": llm.friendly_error(e), "add": {}, "remove": []}
            st.session_state.setdefault(chat_key, []).append({"q": q.strip(), **reply})
        history = st.session_state.get(chat_key, [])
        for i, turn in enumerate(history[-3:]):
            st.markdown(f"**You:** {turn['q']}\n\n**AI coach:** {llm.md(turn['answer'])}")
            last = i == len(history[-3:]) - 1
            add = {c: w for c, w in turn["add"].items() if c not in picked}
            remove = [c for c in turn["remove"] if c in picked]
            if last and (add or remove):
                label = " and ".join(x for x in (("add " + ", ".join(add)) if add else "",
                                                  ("remove " + ", ".join(remove)) if remove else "") if x)
                if st.button(label[0].upper() + label[1:], icon=":material/check:", key=ai_key + "::apply"):
                    st.session_state[extra_key] = {**st.session_state.get(extra_key, {}), **add}
                    st.session_state[sel_key + "::pending"] = {"add": list(add), "remove": remove}
                    st.rerun()
point = moment
unavailable = {c: reasons[c][1] if c in reasons else "You marked it as not known yet." for c in picked}
new_timing = {"point": point, "unavailable": unavailable}
if new_timing != state.get("timing"):
    state.set("timing", new_timing)

ui.coach(**coach.data_check(report, state.get("timing"), target, positive), page="Data check")

# ---------------------------------------------------------------- explore
st.subheader("Explore: what goes with the answer?")
later = set((state.get("timing") or {}).get("unavailable") or {})
single = {k: v for k, v in report["single_auc"].items() if k not in report["leakage"] and k not in later}
top = list(single)[:8]
if not top:
    st.info("There are no other columns to explore.")
    ui.halt()
st.markdown("Pick a column to see how often “" + yes + "” happens in each group. Columns that tell the groups apart "
            "best are listed first: " + ", ".join(f"`{c}`" for c in top[:3]) + ".")
explore = [c for c in df.columns if c != target]
col = st.selectbox("Column to explore", explore, index=explore.index(top[0]))
by = data.rate_by(data.labelled(df, target), col, target, positive)
by["few"] = by["rows"] < 30
bars = alt.Chart(by).mark_bar(color=ui.BLUE, cornerRadiusEnd=4).encode(
    x=alt.X("rate:Q", title=f"Share that are “{yes}”", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("group:N", sort=list(by["group"]), title=None, axis=alt.Axis(labelLimit=240)),
    opacity=alt.condition("datum.few", alt.value(0.35), alt.value(1.0)),
    tooltip=[alt.Tooltip("group", title=col), alt.Tooltip("rate:Q", format=".1%", title="share"),
             alt.Tooltip("rows", title="rows", format=",")],
)
# the average line uses the same data as the bars: a second little table made some browsers draw a blank chart
rule = alt.Chart(by).mark_rule(color=ui.RED, strokeDash=[4, 4]).encode(x=alt.datum(report["positive_rate"]))
labels = bars.mark_text(align="left", dx=5, color="#424245", fontSize=12).encode(  # so a 0% group still shows
    text=alt.Text("rate:Q", format=".0%"), color=alt.value("#424245"))
ui.chart((bars + labels + rule).properties(height=min(60 + 30 * len(by), 460)), key=f"explore::{target}::{col}")
solid = by[~by["few"]] if (~by["few"]).any() else by
hi, lo = solid.loc[solid["rate"].idxmax()], solid.loc[solid["rate"].idxmin()]
st.caption(f"For `{col}`, the share ranges from {lo['rate']:.0%} ({lo['group']}) to {hi['rate']:.0%} "
           f"({hi['group']}). The red line is the overall {report['positive_rate']:.0%}. "
           + ("Faded bars have fewer than 30 rows, too few to trust. " if by["few"].any() else "")
           + "A pattern here is a clue, not proof that one causes the other.")

