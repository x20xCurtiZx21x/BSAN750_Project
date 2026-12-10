"""The floating AI coach in the bottom-right corner: a chat button that opens a small panel, like on many websites."""
import json

import streamlit as st

from core import data, llm, state

s = st.session_state
s.setdefault("chat_open", False)

# Suggested questions follow the user's progress through the five steps
SUGGESTIONS = {
    "start": ["What can Glassbox do?", "What kind of data works?"],
    "check": ["Is my data good enough?", "Which details might come too late?"],
    "inputs": ["Is my data good enough?", "Should I leave anything else out?"],
    "train": ["Which model will probably do best?", "How does the comparison stay fair?"],
    "results": ["Why was this model recommended?", "What does the model rely on most?",
                "What can't these results tell us?"],
}

with st.container(key="chatfab"):
    if st.button("Close" if s.chat_open else "Ask the AI coach", type="primary", key="chat_toggle",
                 icon=":material/close:" if s.chat_open else ":material/auto_awesome:"):
        s.chat_open = not s.chat_open
        st.rerun()

if s.chat_open:
    with st.container(key="chatpanel"):
        st.markdown("##### :blue[:material/auto_awesome:] AI coach")
        if not llm.available():
            st.markdown("The AI coach is switched off because there is no OpenAI key yet. Everything else, including "
                        "the Coach cards, works without it.")
            st.caption("To switch it on, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, add the "
                       "key and restart the app. On Streamlit Cloud, add it under *App settings → Secrets*.")
        else:
            chat_tab, data_tab = st.tabs(["Chat", "Ask your data"])
            with chat_tab:
                if not s.chat:
                    st.caption("Ask anything about your data, the models or the decision. Answers use the numbers "
                               "Glassbox calculated.")
                    s.stage_shown = state.stage()
                    for i, q in enumerate(["What should I do next?"] + SUGGESTIONS[s.stage_shown]):
                        if st.button(q, key=f"sugg{i}"):
                            s.pending_prompt = q
                for m in s.chat[-12:]:
                    st.chat_message(m["role"]).markdown(llm.md(m["content"]))
                with st.form("chat_form", clear_on_submit=True, border=False):
                    q = st.text_input("Message", label_visibility="collapsed", placeholder="Ask a question…")
                    sent = st.form_submit_button("Send", type="primary", icon=":material/send:")
                prompt = (q.strip() if sent and q.strip() else None) or s.pop("pending_prompt", None)
                if prompt:
                    s.chat.append({"role": "user", "content": prompt})
                    with st.spinner("Thinking…"):
                        try:
                            answer = llm.ask(s.chat[-10:])
                        except Exception as e:  # key, credit or network problems
                            answer = llm.friendly_error(e)
                    s.chat.append({"role": "assistant", "content": answer})
                    st.rerun()
                if s.chat and st.button("Clear chat", icon=":material/delete_sweep:", key="chat_clear"):
                    s.chat = []
                    st.rerun()
            with data_tab:
                if state.get("df") is None or state.get("target") is None:
                    st.caption("Load data and pick what to predict first.")
                else:
                    st.caption("Ask in plain English. The AI writes a few lines of analysis code; Glassbox checks them "
                               "(no files, internet or imports) and runs them on a copy of your data.")
                    demo = state.get("dataset_name") == data.DEMO["name"]
                    llm.data_question_box("AI coach", examples=(
                        "e.g. How often are bookings cancelled for each deposit type?",) if demo else ())
            with st.expander("What the AI can see", icon=":material/visibility:"):
                st.caption("The numbers Glassbox calculated and what the Coach cards said. Never the raw rows; "
                           "“Ask your data” also sends column names with three example values each.")
                st.code(json.dumps(llm.context(), indent=2, default=str), language="json")
