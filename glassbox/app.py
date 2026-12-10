"""Glassbox: an ML toolbox where nothing is a black box.

Run with:  streamlit run app.py

Layout: the step list (with progress) on the left, the whole workflow on one scrolling page in the middle, and a
floating AI coach in the bottom-right corner. Each section lives in its own file under steps/; a section only
appears once the one before it is done.
"""
from pathlib import Path

import streamlit as st

from core import llm, state, ui

st.set_page_config(page_title="Glassbox", page_icon="🔍", layout="wide")
state.init()
ui.style()

HERE = Path(__file__).resolve().parent
SECTIONS = ["home", "data_check", "prep", "model_lab", "explain", "decide"]


def run(name: str):
    path = HERE / "steps" / f"{name}.py"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), {"__name__": f"steps.{name}"})


def sidebar():
    with st.sidebar:
        ui.help_buttons()
        st.markdown("### Glassbox")
        st.caption("From spreadsheet to decision, with every step explained.")
        if state.get("dataset_name"):
            st.markdown(f"**Data**  \n{state.get('dataset_name')}")
        done = state.steps_done()
        first_open = next((i for i, d in enumerate(done) if not d), len(done))
        items = []
        for i, (anchor, title) in enumerate(ui.STEPS):
            status = "done" if done[i] else "next" if i == first_open and state.get("df") is not None else "todo"
            mark = "✓" if done[i] else str(i + 1)
            items.append(f'<div class="{status}"><a href="#{anchor}" target="_self"><span class="gb-dot">{mark}</span>'
                         f'{title}</a></div>')
        st.markdown('<div class="gb-nav">' + "".join(items) + "</div>", unsafe_allow_html=True)
        st.write("")
        if state.get("df") is not None and st.button("Start over", icon=":material/restart_alt:"):
            state.reset()
            st.rerun()
        st.caption(llm.sidebar_label())
        ui.do_scroll()


run("assistant")  # the floating coach goes first, so its place on the page never shifts between reruns
try:
    for section in SECTIONS:
        run(section)
except ui.Halt:  # a section isn't finished yet, so the ones below it don't appear
    pass
# The coach panel is drawn first; if the page just moved to a new step, redraw once so its suggestions match
if st.session_state.get("chat_open") and not st.session_state.get("chat") and \
        st.session_state.get("stage_shown", state.stage()) != state.stage():
    st.rerun()
sidebar()  # drawn last, so the step list reflects what the sections just did
