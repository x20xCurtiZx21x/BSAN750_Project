"""Shared look and feel: Apple-style typography, cards and charts, so every page behaves the same."""
from __future__ import annotations

import inspect

import streamlit as st

BLUE, GREEN, ORANGE, RED, GRAY, LIGHT = "#0071e3", "#34c759", "#ff9f0a", "#ff3b30", "#8e8e93", "#d2d2d7"
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Helvetica, Arial, sans-serif"

CSS = """
<style>
html, body, [class*="st-"] { -webkit-font-smoothing: antialiased; }
.block-container { max-width: 1120px; padding-top: 2.5rem; padding-bottom: 5rem; }
h1 { font-size: 3rem !important; letter-spacing: -0.03em; line-height: 1.08 !important; }
h2 { font-size: 1.75rem !important; letter-spacing: -0.02em; margin-top: 1.2rem !important; }
h3 { letter-spacing: -0.015em; }
p, li { font-size: 1.02rem; line-height: 1.55; }

/* eyebrow above page titles */
.gb-eyebrow { color: #6e6e73; font-size: 0.82rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; }
.gb-lede { font-size: 1.3rem; color: #424245; line-height: 1.45; max-width: 52rem; margin: 0.2rem 0 1.6rem 0; }

/* hero on the start page */
.gb-hero { text-align: center; padding: 2.5rem 1rem 1.5rem 1rem; }
.gb-hero h1 { font-size: 4rem !important; margin-bottom: 0.3rem; }
.gb-hero .gb-sub { font-size: 1.6rem; color: #1d1d1f; font-weight: 600; letter-spacing: -0.015em; }
.gb-hero .gb-body { font-size: 1.15rem; color: #6e6e73; max-width: 44rem; margin: 0.8rem auto 0 auto; }
.gb-step { text-align: center; }
.gb-step .gb-num { color: #0071e3; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.04em; }
.gb-step .gb-name { font-weight: 600; font-size: 1.05rem; margin-top: 0.2rem; }
.gb-step .gb-text { color: #6e6e73; font-size: 0.9rem; margin-top: 0.2rem; }

/* cards: bordered containers become white, rounded, softly shadowed */
div[class*="st-key-card"] {
    background: #ffffff; border-radius: 20px; padding: 1.4rem 1.6rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 6px 24px rgba(0,0,0,0.06);
}
div[class*="st-key-coach"] {
    background: #ffffff; border-radius: 20px; padding: 1.3rem 1.6rem;
    border-left: 4px solid #0071e3;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04), 0 6px 24px rgba(0,0,0,0.06);
}

/* inline column names: quiet grey pills instead of green code */
code { color: #1d1d1f !important; background: #ececf0 !important; border-radius: 6px; padding: 0.05em 0.4em !important;
       font-family: inherit !important; font-size: 0.95em !important; font-weight: 500; white-space: nowrap; }
pre code { background: transparent !important; padding: 0 !important; }

/* selected-item chips (left-out columns, models…): show the whole name instead of cutting it off with "…" */
[data-baseweb="tag"] { max-width: none !important; height: auto !important; min-height: 1.6rem;
                       padding-top: 0.15rem; padding-bottom: 0.15rem; }
[data-baseweb="tag"] span { max-width: none !important; overflow: visible !important; text-overflow: clip !important;
                            white-space: normal !important; }

/* metrics: big, light numbers */
[data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { color: #6e6e73; font-size: 0.9rem; }

/* expanders and tabs */
[data-testid="stExpander"] details { border-radius: 14px; background: #ffffff; border: 1px solid #e5e5ea; }
[data-baseweb="tab-list"] { background: #e8e8ed; border-radius: 10px; padding: 3px; gap: 2px; width: fit-content; }
[data-baseweb="tab"] { border-radius: 8px; padding: 0.35rem 1rem !important; height: auto !important; }
[data-baseweb="tab"][aria-selected="true"] { background: #ffffff; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }

.gb-section-gap { height: 3.5rem; border-top: 1px solid #e5e5ea; margin-top: 2.5rem; }

/* sidebar step list */
.gb-nav a { display: flex; align-items: center; gap: 0.55rem; padding: 0.45rem 0.6rem; border-radius: 10px;
            color: #1d1d1f !important; text-decoration: none !important; font-size: 0.98rem; }
.gb-nav a:hover { background: #f0f0f3; }
.gb-nav .gb-dot { width: 1.35rem; height: 1.35rem; border-radius: 50%; display: inline-flex; align-items: center;
                  justify-content: center; font-size: 0.75rem; font-weight: 700; flex-shrink: 0; }
.gb-nav .done .gb-dot { background: #0071e3; color: #fff; }
.gb-nav .next .gb-dot { border: 2px solid #0071e3; color: #0071e3; }
.gb-nav .todo .gb-dot { border: 2px solid #d2d2d7; color: #aeaeb2; }
.gb-nav .todo a { color: #aeaeb2 !important; pointer-events: none; }

/* floating AI coach, bottom right */
div.st-key-chatfab { position: fixed !important; right: 28px; bottom: 26px; z-index: 1001; width: auto !important; }
div.st-key-chatfab button { box-shadow: 0 6px 22px rgba(0,113,227,0.35); padding: 0.6rem 1.15rem; }
div.st-key-chatpanel { position: fixed !important; right: 28px; bottom: 86px; z-index: 1000; width: 410px !important;
    max-height: calc(100vh - 140px); overflow-y: auto; background: #ffffff; border-radius: 22px;
    padding: 1rem 1.15rem 1.1rem 1.15rem; box-shadow: 0 2px 6px rgba(0,0,0,0.06), 0 18px 50px rgba(0,0,0,0.18); }
div.st-key-chatpanel p, div.st-key-chatpanel li { font-size: 0.93rem; }

@media (max-width: 768px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .gb-hero h1 { font-size: 2.75rem !important; }
    div.st-key-chatfab, div.st-key-chatpanel {
        position: static !important; width: 100% !important; z-index: auto;
    }
    div.st-key-chatfab button { box-shadow: none; }
    div.st-key-chatpanel {
        max-height: none; overflow: visible; border: 1px solid #e5e5ea;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
}

/* sidebar */
[data-testid="stSidebar"] { border-right: 1px solid #e5e5ea; }
[data-testid="stSidebarNav"] a span { font-size: 0.95rem; }
</style>
"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def _has_param(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Streamlit renamed use_container_width -> width="stretch"; support both (Python 3.9 tops out at Streamlit 1.50)
_ALTAIR_WIDTH = _has_param(st.altair_chart, "width")


_ALTAIR_KEY = _has_param(st.altair_chart, "key")


def chart(c, key: str | None = None):
    """Full-width Altair chart with quiet, Apple-like axes, on any Streamlit version.
    A key that changes with the data makes Streamlit draw a fresh chart instead of patching the old one, which
    some browsers left blank when switching quickly between columns."""
    try:
        c = (c.configure_axis(labelColor="#6e6e73", titleColor="#6e6e73", gridColor="#ececf0", domainColor=LIGHT,
                              tickColor=LIGHT, labelFont=FONT, titleFont=FONT, titleFontWeight=500)
             .configure_legend(labelColor="#424245", titleColor="#6e6e73", labelFont=FONT, titleFont=FONT)
             .configure_view(strokeWidth=0))
    except Exception:  # already configured
        pass
    extra = {"key": key} if key and _ALTAIR_KEY else {}
    if _ALTAIR_WIDTH:
        st.altair_chart(c, width="stretch", **extra)
    else:
        st.altair_chart(c, use_container_width=True, **extra)


def table(data, **kwargs):
    """Full-width dataframe on any Streamlit version."""
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except Exception:
        st.dataframe(data, use_container_width=True, **kwargs)


def card(key: str):
    """A white rounded card (style in CSS above)."""
    return st.container(key=f"card-{key}")


STEPS = [  # (anchor, title) of the five sections on the one scrolling page
    ("check-your-data", "Check your data"),
    ("choose-the-inputs", "Choose the inputs"),
    ("train-and-compare", "Train and compare"),
    ("see-why", "See why"),
    ("decide", "Decide"),
]


def header(step: int | None, title: str, lede: str):
    if step:
        st.markdown('<div class="gb-section-gap"></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="gb-eyebrow">Step {step} of 5</div>', unsafe_allow_html=True)
    st.title(title, anchor=STEPS[step - 1][0] if step else None)
    st.markdown(f'<div class="gb-lede">{lede}</div>', unsafe_allow_html=True)


def scroll_to(anchor: str):
    """Ask the page to glide to a section after the next rerun."""
    st.session_state["_scroll"] = anchor


def do_scroll():
    anchor = st.session_state.pop("_scroll", None)
    if anchor:
        import streamlit.components.v1 as components

        components.html(f"""<script>
          // scroll only the page's own scroll area (scrollIntoView would also shift the sidebar out of view)
          const doc = window.parent.document;
          const scroller = (el) => {{ let p = el.parentElement;
            while (p) {{ const o = getComputedStyle(p).overflowY;
              if ((o === "auto" || o === "scroll") && p.scrollHeight > p.clientHeight) return p; p = p.parentElement; }}
            return doc.scrollingElement; }};
          let tries = 0;
          const go = () => {{ const el = doc.getElementById("{anchor}");
            if (el) {{ const box = scroller(el);
              const top = el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - 24;
              box.scrollTo({{top: top, behavior: "smooth"}}); }}
            if (++tries < 4) {{ setTimeout(go, 400); }} }};  // again while the page below is still filling in
          setTimeout(go, 300);
        </script>""", height=0)


def explainer(markdown: str, title: str = "How does this work?"):
    with st.expander(title, icon=":material/help:"):
        st.markdown(markdown)


class Halt(Exception):
    """Raised by a section that can't go further yet; app.py then skips the sections below it."""


def halt():
    raise Halt


def require(condition: bool, message: str = ""):
    """Later sections appear only once the earlier ones are done: stop here, with an optional hint."""
    if not condition:
        if message:
            st.caption(f":material/arrow_upward: {message}")
        raise Halt


def coach(why: str, evidence: list[str], limits: str, page: str = ""):
    """The coach card: why the step matters, what *these* results say, and what they cannot establish.
    Built from the app's own numbers, so it works without an AI key. With a key, the user can ask a follow-up."""
    if page:  # the AI sees exactly what the coach said
        st.session_state.setdefault("coach_notes", {})[page] = {"why": why, "evidence": evidence, "limits": limits}
    esc = lambda t: t.replace("$", "\\$")  # noqa: E731  dollar amounts, not LaTeX
    why, limits, evidence = esc(why), esc(limits), [esc(e) for e in evidence]
    with st.container(key=f"coach-{(page or 'box').replace(' ', '-').lower()}"):
        st.markdown("##### :blue[:material/school:] Coach")
        st.markdown(f"**Why this matters.** {why}")
        if evidence:  # the three most important points up front, the rest on request
            st.markdown("**What your results say**\n" + "\n".join(f"- {e}" for e in evidence[:3]))
            if len(evidence) > 3:
                with st.expander(f"{len(evidence) - 3} more"):
                    st.markdown("\n".join(f"- {e}" for e in evidence[3:]))
        st.markdown(f"**What this can't tell you.** {limits}")


GLOSSARY = {
    "Model": "A recipe learned from past examples that turns the details of a new case into a chance (0–100%).",
    "Training data": "The past examples the model learns from.",
    "Validation (cross-validation)": "The training data is split in three; the model learns on two parts and is "
                                     "scored on the third, three times over. Every choice is made here, fairly.",
    "Test set": "Cases set aside at the start and used exactly once, at the end, to see how the chosen model does on "
                "data it has never seen.",
    "Ranking score (AUC)": "How often the model gives a higher chance to a real “yes” case than to a “no” case. "
                           "0.5 is a coin flip, 1.0 is perfect.",
    "Answer hiding in the data (leakage)": "Information that is only recorded after the outcome, so it gives the "
                                           "answer away. It makes a model look great in testing and fail in real use.",
    "Action threshold": "How sure the model must be before you act, for example “ask for a deposit when the chance "
                        "of cancelling is at least 15%”.",
    "False alarm": "The model says “yes”, but it doesn't happen.",
    "Missed case": "The model says “no”, but it does happen.",
    "Overfitting": "A model that memorises its training examples instead of learning general patterns. It does well "
                   "in training and worse on new cases.",
}


HELP = """
**Glassbox walks you through building a prediction model, one step at a time.** You bring a spreadsheet and a
yes-or-no question (*Which bookings will be cancelled? Which customers will leave?*). Glassbox does the maths and
explains every result in plain English.

#### Getting started
- **Try the example** on the start page to see the whole process with real hotel bookings, or
- **Upload your own CSV file**: one row per case (a customer, a booking, a loan) and one column with the yes/no
  answer you want to predict. In Excel, use *File → Save As → CSV*.

#### The five steps
1. **Check your data.** Pick the column that holds the answer and the answer you want to catch. Read the warnings,
   and tell Glassbox which details you *wouldn't know yet* at the moment you'd use the prediction.
2. **Choose the inputs.** Glassbox suggests details to leave out and says why. Change anything, then click
   **Save and continue**.
3. **Train and compare.** Click **Train the models** (about a minute for the example). Four kinds of model are
   compared in validation, Glassbox recommends one, and that one is tested once on cases it has never seen.
4. **See why.** What the model pays attention to, and why it gave one case the chance it did.
5. **Decide.** Type what a correct catch, a false alarm and a miss are worth to you. Glassbox recommends how sure
   the model should be before you act, and you can download a one-page memo and the list of flagged cases.

Each step appears below the previous one once it's done. Scroll down, or click a step on the left to jump to it.

#### Help along the way
- Every step ends with a **Coach** card: why the step matters, what your results say, and what they can't tell you.
- Hover over the small **?** icons for short explanations, and open **Glossary** (top left) for the terms used.
- **Ask the AI coach** (bottom right) answers questions in plain English and can analyse your data on request.
  It needs an OpenAI key; everything else works without one.

#### Good to know
- Changing an earlier step resets the steps after it, so the results always match your choices.
- A yellow warning means "look closer", for example a score that is too good to be true.
- **Start over** (left) clears everything. Your file is only used on this computer; the AI coach sees summary
  numbers, never your rows.
"""


def _dialog(title: str):
    """st.dialog where available (a centred window that scrolls), else an expander."""
    if hasattr(st, "dialog"):
        return st.dialog(title, width="large")
    return lambda fn: (lambda: fn())


@_dialog("How to use Glassbox")
def _help_window():
    st.markdown(HELP)


@_dialog("Glossary")
def _glossary_window():
    st.caption("The words Glassbox uses, with the technical term in brackets.")
    for term, text in GLOSSARY.items():
        st.markdown(f"**{term}**  \n{text}")


def help_buttons():
    """Help and Glossary at the top of the sidebar; each opens a centred window that fits the screen."""
    a, b = st.columns(2)
    wide = {"width": "stretch"} if _has_param(st.button, "width") else {"use_container_width": True}
    if a.button("Help", icon=":material/help:", key="help_btn", **wide):
        _help_window()
    if b.button("Glossary", icon=":material/menu_book:", key="glossary_btn", **wide):
        _glossary_window()
