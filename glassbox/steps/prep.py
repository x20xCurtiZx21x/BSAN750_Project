import streamlit as st

from core import prep, state, ui

ui.header(2, "Choose the inputs", "Decide which details the model is allowed to look at. Glassbox suggests a "
          "starting point and tells you why. You stay in charge.")
ui.require(state.get("report") is not None and state.get("timing") is not None)
df, target, report = state.get("df"), state.get("target"), state.get("report")

sug = prep.suggest(df, target, report, state.get("timing"))
cfg = state.get("prep") or sug
features = [c for c in df.columns if c != target]

with ui.card("leave-out"):
    st.markdown("##### :blue[:material/block:] Details the model won't use")
    drop = st.multiselect("Left out", features, default=[c for c in cfg["drop"] if c in features],
                          label_visibility="collapsed",
                          help="Remove a column to let the model use it, or add one to keep it out.")
    for c in drop:
        if c in sug["drop_reasons"]:
            st.caption(f"**{c}**: {sug['drop_reasons'][c]}")

numeric_left = [c for c in features if c not in drop and prep.is_numeric(df[c])]
with ui.card("labels"):
    st.markdown("##### :blue[:material/sell:] Numbers that are really names")
    st.caption("Some numbers are labels, not amounts: travel agent #9 isn't “more” than agent #3. Glassbox treats "
               "these as names.")
    as_cat = st.multiselect("Treat as names", numeric_left, default=[c for c in cfg["as_category"] if c in numeric_left],
                            label_visibility="collapsed")

with st.expander("Advanced: how the details are turned into numbers", icon=":material/settings:"):
    max_cat = st.slider("For text columns, keep this many of the most common values (the rest are grouped as "
                        "“other”)", 5, 50, cfg["max_categories"])
    st.markdown(
        "- **Blank numbers** are filled with the middle value (median), which isn't thrown off by extremes.\n"
        "- **Blank text** gets its own label, “(missing)”, because being blank can itself be telling.\n"
        "- **Numbers are put on the same scale** so a big-number column (like price) doesn't drown out a "
        "small one (like nights).\n"
        "- **Text becomes yes/no columns**, one per common value (called one-hot encoding).\n"
        "- All of this is learned from the training cases only, so nothing about the final-exam cases leaks in."
    )

new_cfg = {"drop": drop, "drop_reasons": sug["drop_reasons"], "as_category": as_cat, "max_categories": max_cat,
           "not_for_ordering": sug["not_for_ordering"]}
_, num, cat = prep.split_columns(df, target, new_cfg)
st.markdown(f"The model will look at **{len(num) + len(cat)} details** per case "
            f"({len(num)} with numbers, {len(cat)} with text or names).")

saved = state.get("prep") is not None and new_cfg == state.get("prep")
if st.button("Save and continue" if not saved else "Saved", type="primary", disabled=saved,
             icon=":material/check:"):
    state.set("prep", new_cfg)
    ui.scroll_to("train-and-compare")
    st.rerun()
if state.get("prep") is not None and not saved:
    st.caption("You changed something. Saving again resets any trained models.")
