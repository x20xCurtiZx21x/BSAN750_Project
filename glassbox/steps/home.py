import streamlit as st

from core import data, llm, state, ui

st.markdown(
    """<div class="gb-hero">
<h1>Glassbox</h1>
<div class="gb-sub">Predict what happens next. See why. Decide what to do.</div>
<div class="gb-body">Bring a spreadsheet and a yes-or-no question, like <i>“Which bookings will be cancelled?”</i>
or <i>“Which customers will leave?”</i>. Glassbox walks you through building a real machine-learning model,
step by step, and explains every result in plain English. No coding or statistics background needed.</div>
</div>""",
    unsafe_allow_html=True,
)

steps = [
    ("1", "Check your data", "Spot problems before they fool you."),
    ("2", "Choose the inputs", "Decide what the model may look at."),
    ("3", "Train and compare", "Four kinds of model, judged fairly."),
    ("4", "See why", "What drives each prediction."),
    ("5", "Decide", "Turn chances into an action plan."),
]
cols = st.columns(5)
for col, (num, name, text) in zip(cols, steps):
    col.markdown(f'<div class="gb-step"><div class="gb-num">STEP {num}</div><div class="gb-name">{name}</div>'
                 f'<div class="gb-text">{text}</div></div>', unsafe_allow_html=True)

st.write("")
st.write("")
left, right = st.columns(2, gap="large")

with left, ui.card("demo"):
    st.markdown("#### :blue[:material/hotel:] Try an example")
    st.markdown(f"**{data.DEMO['name']}**")
    st.caption("119,390 real bookings at two hotels in Portugal (Antonio, de Almeida & Nunes, 2019). "
               "The question: which bookings will be cancelled, and when should the hotel ask for a deposit?")
    if st.button("Start with the example", type="primary", icon=":material/arrow_forward:"):
        state.set("df", data.load_demo())
        st.session_state.dataset_name = data.DEMO["name"]
        st.session_state.target = data.DEMO["target"]
        st.session_state.positive = data.DEMO["positive"]
        ui.scroll_to("check-your-data")
        st.rerun()

with right, ui.card("upload"):
    st.markdown("#### :blue[:material/upload_file:] Use your own data")
    st.caption("A CSV file (Excel: *File → Save As → CSV*) with one row per case, such as a customer, a booking or a "
               "loan, and one column that records the yes-or-no answer you want to predict.")
    up = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    if up is not None and st.button("Start with this file", type="primary", icon=":material/arrow_forward:"):
        try:
            df = data.load_upload(up)
        except Exception as e:  # unreadable file: say so instead of crashing
            st.error(f"Glassbox couldn't read this file as a CSV ({type(e).__name__}). Try saving it again as CSV.")
            ui.halt()
        state.set("df", df)
        st.session_state.dataset_name = up.name
        ui.scroll_to("check-your-data")
        st.rerun()

st.write("")
st.caption(":material/school: Every step ends with a **Coach** card: why the step matters, what your results say, and "
           "what they can't tell you. "
           + (":material/auto_awesome: Questions? Ask the **AI coach** in the bottom-right corner." if llm.available()
              else "Add an OpenAI key to switch on the AI coach in the bottom-right corner."))

if state.get("df") is not None:
    st.success(f"**{state.get('dataset_name')}** is loaded: {len(state.get('df')):,} rows and "
               f"{state.get('df').shape[1]} columns. Scroll down to step 1.", icon=":material/check_circle:")
