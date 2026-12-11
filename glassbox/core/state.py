"""Shared session state: one place that knows what the user has done so far."""
import streamlit as st

DEFAULTS = {
    "df": None,             # the raw dataset (pandas DataFrame)
    "dataset_name": None,
    "target": None,         # name of the column to predict
    "positive": None,       # which value of the target counts as "yes" (e.g. 1 = cancelled)
    "report": None,         # data health report (core.data.health_report)
    "timing": None,         # when the prediction is made + columns not known yet at that moment
    "prep": None,           # preprocessing choices (core.prep)
    "lab": None,            # trained models + test split (core.models)
    "decision": None,       # chosen costs + threshold (core.decide)
    "chat": [],             # assistant conversation
    "coach_notes": {},      # latest Coach box per page, shared with the AI assistant
    "coach_answers": {},    # last AI follow-up per page
    "data_answers": {},     # last "Ask your data" result per box
    "data_questions": [],   # questions answered from the data, shared with the AI chat
}

# downstream state that becomes stale when an earlier step changes
DOWNSTREAM = {
    "df": ["target", "positive", "report", "timing", "prep", "lab", "decision", "chat", "data_answers",
           "data_questions"],
    "target": ["report", "timing", "prep", "lab", "decision", "data_answers", "data_questions"],
    "timing": ["prep", "lab", "decision"],
    "prep": ["lab", "decision"],
    "lab": ["decision"],
}

# Coach notes and AI answers of the pages whose results are stale once this key changes
LATER_PAGES = {
    "df": ["Data check", "Model lab", "Explain", "Decide"],
    "target": ["Data check", "Model lab", "Explain", "Decide"],
    "timing": ["Model lab", "Explain", "Decide"],
    "prep": ["Model lab", "Explain", "Decide"],
    "lab": ["Explain", "Decide"],
}


def init():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = type(v)(v) if isinstance(v, (list, dict)) else v


def get(key):
    return st.session_state.get(key)


def set(key, value):  # noqa: A001 - mirrors st.session_state semantics
    """Set a value and clear everything that depended on the old one."""
    st.session_state[key] = value
    for k in DOWNSTREAM.get(key, []):
        v = DEFAULTS[k]
        st.session_state[k] = type(v)() if isinstance(v, (list, dict)) else v
    if key in ("df", "target"):
        for k in ("cost_gain", "cost_fp", "cost_fn", "random_case"):
            st.session_state.pop(k, None)
    for store in ("coach_notes", "coach_answers"):
        for page in LATER_PAGES.get(key, []):
            st.session_state.get(store, {}).pop(page, None)


def steps_done() -> list[bool]:
    """Which of the five steps are finished, for the step list in the sidebar."""
    s = st.session_state
    return [
        s.get("report") is not None and s.get("timing") is not None,
        s.get("prep") is not None,
        s.get("lab") is not None,
        s.get("lab") is not None,
        s.get("decision") is not None,
    ]


def stage() -> str:
    """Where the user is in the workflow: the first unfinished step (training finishes steps 3 to 5 at once)."""
    s = st.session_state
    if s.get("df") is None:
        return "start"
    done = steps_done()
    for name, ok in zip(("check", "inputs", "train"), done[:3]):
        if not ok:
            return name
    return "results"


STAGE_TEXT = {"start": "has not loaded data yet", "check": "is in step 1, checking the data",
              "inputs": "is in step 2, choosing the inputs", "train": "is in step 3, about to train the models",
              "results": "has trained the models and is looking at the results (steps 3 to 5)"}


def reset():
    """Forget everything and start from the top."""
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    init()


def yes_label() -> str:
    """How to name a 'yes' case in sentences: the AI coach's word for it ('cancelled'), else 'churn = Yes'."""
    from core import decide

    word = decide.scenario(create=False).get("yes_word")
    s = st.session_state
    return word or f"{s.get('target')} = {s.get('positive')}"
