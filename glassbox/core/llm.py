"""The AI coach. It only ever sees numbers the app computed, so it explains rather than invents.

Set the key in .streamlit/secrets.toml (see secrets.toml.example) or as the OPENAI_API_KEY environment variable.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

DEFAULT_MODEL = "gpt-4o-mini"  # override with OPENAI_MODEL (use whatever model the class key allows)

SYSTEM = """You are the coach inside Glassbox, a machine-learning toolbox for business users with little
technical background. Explain clearly and briefly, in plain English, like a good analytics consultant.
When it helps, structure an answer as: why it matters, what the user's results say, and what the results cannot establish.
Rules:
- Use ONLY the numbers in the CONTEXT block. If something is not in the context, say the user has not run that step yet.
- Never invent metrics, column names or results.
- Model choices and the cutoff were made on cross-validation (validation) results; the test set was used once
  for a final check. Keep that distinction when you explain results.
- When you recommend something, say which page of the app to do it on (Data check, Prep, Model lab, Explain, Decide).
- coach_notes holds what the on-page Coach box already told the user. Build on it; do not just repeat it.
- General machine-learning questions are fine to answer, but tie the answer back to the user's numbers when you can.
- Dollar values are scenarios from the user's assumptions. Never present them as proven profit.
- Keep answers under 150 words unless asked for more."""


def _secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets.toml yet
        return None


def api_key():
    return _secret("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")


def model_name():
    return _secret("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL


def available() -> bool:
    return bool(api_key())


def context() -> dict:
    """Compact, JSON-safe summary of everything the user has done so far."""
    from core import state

    s = st.session_state
    ctx = {"where_the_user_is": "The user " + state.STAGE_TEXT[state.stage()] + "."}
    if s.get("df") is not None:
        ctx["dataset"] = {"name": s.get("dataset_name"), "rows": int(len(s.df)), "columns": list(map(str, s.df.columns))}
    if s.get("target"):
        ctx["target"] = {"column": s.target, "positive_value": str(s.positive)}
    if s.get("report"):
        r = s.report
        ctx["data_check"] = {
            "positive_rate": round(r["positive_rate"], 3),
            "suspected_leakage": r["leakage"],
            "issues": [f"{sev}: {col}: {msg}" for sev, col, msg in r["issues"][:12]],
        }
    if s.get("timing"):
        ctx["prediction_point"] = {"when": s.timing.get("point", ""), "columns_not_known_yet": list(s.timing["unavailable"])}
    if s.get("prep"):
        ctx["prep"] = {"dropped": s.prep["drop"], "treated_as_category": s.prep["as_category"]}
    if s.get("lab"):
        lab = s.lab
        ctx["models_validation"] = {  # cross-validation inside the training rows: what choices are based on
            name: {"cv_auc": round(r["cv_auc"], 3), "cv_auc_fold_spread": round(r["cv_std"], 3)}
            | {f"{k.lower()}_at_50pct": round(float(r["val"][k]), 3) for k in ("Precision", "Recall", "F1")}
            | {"tuned": r["param"], "best_value": str(r["best"])}
            for name, r in lab["results"].items()
        }
        ctx["split"] = {k: v for k, v in lab["split_info"].items()}
        ctx["recommended_model"] = lab.get("recommended")
        ctx["chosen_model"] = lab["chosen"]
        t = lab["results"][lab["chosen"]].get("test")
        if t:
            ctx["chosen_model_final_test_check"] = {k: round(float(t[k]), 3)
                                                    for k in ("ROC AUC", "Accuracy", "Precision", "Recall", "F1")}
        if lab.get("importance") is not None:
            imp = lab["importance"].head(10)
            ctx["top_features_auc_drop"] = {f: round(float(v), 4) for f, v in zip(imp["feature"], imp["AUC drop"])}
    if s.get("decision"):
        ctx["decision"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.decision.items()}
        ctx["decision"]["note"] = "Dollar values are scenarios from the user's own cost assumptions, not proven profit."
    if s.get("data_questions"):
        ctx["questions_answered_from_the_data"] = s.data_questions[-5:]
    if s.get("coach_notes"):
        ctx["coach_notes"] = {page: n["evidence"] for page, n in s.coach_notes.items()}
    return ctx


PREFERRED_MODELS = ("gpt-4o-mini", "gpt-4.1-mini", "gpt-5-mini", "gpt-4o", "gpt-4.1", "gpt-5", "gpt-3.5-turbo")


@st.cache_resource(show_spinner=False)
def _client(key: str):
    from openai import OpenAI  # imported lazily so the app runs without the package/key

    return OpenAI(api_key=key, timeout=45, max_retries=2)


def _pick_model(client) -> str | None:
    """The key cannot use the configured model: find one it can use, cheapest sensible first."""
    try:
        ids = {m.id for m in client.models.list()}
    except Exception:
        return None
    for m in PREFERRED_MODELS:
        if m in ids:
            return m
    chat = sorted(i for i in ids if i.startswith("gpt-") and "mini" in i and "audio" not in i and "realtime" not in i)
    return chat[0] if chat else None


def complete(messages: list[dict], json_mode: bool = False, timeout: float | None = None) -> str:
    """One chat completion that copes with the usual surprises: a model the key can't use (switch to one it can)
    and newer models that reject a custom temperature or JSON mode (retry without)."""
    client = _client(api_key())
    if timeout:
        client = client.with_options(timeout=timeout, max_retries=0)
    model = st.session_state.get("_llm_model") or model_name()
    kwargs = {} if st.session_state.get("_llm_no_temperature") else {"temperature": 0.3}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    for _ in range(4):
        try:
            resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
            st.session_state["_llm_model"] = model
            import time
            st.session_state["_llm_status"] = (True, model, time.time())
            return resp.choices[0].message.content or ""
        except Exception as e:
            name, text = type(e).__name__, str(e).lower()
            if name in ("NotFoundError", "PermissionDeniedError") or (name == "BadRequestError" and "model" in text
                                                                      and "does not exist" in text):
                alt = _pick_model(client)
                if alt and alt != model:
                    model = alt
                    continue
            if name == "BadRequestError" and "temperature" in text and "temperature" in kwargs:
                kwargs.pop("temperature")
                st.session_state["_llm_no_temperature"] = True  # remember for this session
                continue
            if name == "BadRequestError" and "response_format" in text and "response_format" in kwargs:
                kwargs.pop("response_format")
                continue
            raise
    raise RuntimeError("The model kept rejecting the request.")


def _column_samples(df, target: str) -> dict:
    """Column name -> a few example values, for prompts about the columns."""
    out = {}
    for c in df.columns:
        if c != target:
            out[str(c)] = [str(v)[:40] for v in df[c].dropna().unique()[:4]]
    return out


def _match_columns(found, cols) -> dict:
    """Map the model's column names back to the real ones, forgiving case, spacing, quotes and backticks.
    Accepts {name: reason}, [name, ...] or [{"column": name, "reason": ...}, ...]."""
    def norm(x):
        return " ".join(str(x).strip().strip("`'\"").lower().replace("_", " ").split())
    real = {norm(c): c for c in cols}
    if isinstance(found, list):
        found = {(f.get("column") or f.get("name")) if isinstance(f, dict) else f:
                 (f.get("reason") or f.get("why") or "") if isinstance(f, dict) else "" for f in found}
    if not isinstance(found, dict):
        return {}
    out = {}
    for name, why in found.items():
        c = real.get(norm(name))
        if c is not None:
            out[c] = str(why).strip() or "The AI coach thinks this is filled in after the prediction is made."
    return out


def _json(raw: str) -> dict:
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


_LATE_RULES = (
    "A model may only use details that are known at the moment a prediction is requested. Assume the most useful "
    "moment for this kind of question: as early as possible, while there is still time to act on the prediction. "
    "A column comes too late if it is filled in or keeps changing after that moment (assigned during the event, "
    "recorded at or after the outcome, or a final total that grows over time)."
)


def suggest_late_columns(df, target: str, positive, dataset: str = "") -> dict:
    """Ask the model when a prediction would be made and which columns aren't known yet at that moment.
    Returns {"moment": "...", "columns": {column: one-sentence reason}}, limited to real columns."""
    cols = _column_samples(df, target)
    prompt = (
        f"Dataset: {dataset or 'uploaded file'}. A beginner wants to predict whether `{target}` = {positive}. "
        f"{_LATE_RULES}\n\nCOLUMNS (name: example values):\n{json.dumps(cols, ensure_ascii=False)}\n\n"
        "Name the moment in a few plain words (e.g. 'when the booking is made'), then list ONLY the columns that "
        "probably aren't known yet at that moment. Leave out columns known up front, and the target itself. Each "
        "reason is one short, plain sentence a beginner understands, explaining when the value is filled in.\n"
        'Reply as JSON: {"moment": "...", "columns": {"<exact column name>": "<reason>"}}'
    )
    out = _json(complete([{"role": "user", "content": prompt}], json_mode=True, timeout=45))
    return {"moment": str(out.get("moment") or "").strip(), "columns": _match_columns(out.get("columns"), cols)}


def discuss_late_columns(df, target: str, positive, moment: str, selected: list, question: str,
                         dataset: str = "") -> dict:
    """Answer a question about which columns to leave out for timing.
    Returns {"answer": str, "add": {column: reason}, "remove": [column]}."""
    cols = _column_samples(df, target)
    prompt = (
        f"Dataset: {dataset or 'uploaded file'}. A beginner wants to predict whether `{target}` = {positive}, "
        f"{moment or 'as early as possible'}. {_LATE_RULES}\n\n"
        f"COLUMNS (name: example values):\n{json.dumps(cols, ensure_ascii=False)}\n\n"
        f"Currently marked as NOT known yet: {json.dumps(selected, ensure_ascii=False)}\n\n"
        f"Their question: {question}\n\n"
        "Answer in at most 4 plain sentences, no jargon. If you think columns should be added to or removed from the "
        "list, name them; otherwise leave those empty.\n"
        'Reply as JSON: {"answer": "...", "add": {"<exact column name>": "<one-sentence reason>"}, '
        '"remove": ["<exact column name>"]}'
    )
    out = _json(complete([{"role": "user", "content": prompt}], json_mode=True, timeout=45))
    add = _match_columns(out.get("add"), cols)
    remove = _match_columns(out.get("remove") if isinstance(out.get("remove"), (list, dict)) else [], cols)
    return {"answer": str(out.get("answer") or "").strip(),
            "add": {c: w for c, w in add.items() if c not in selected},
            "remove": [c for c in remove if c in selected]}


def suggest_scenario(df, target: str, positive, dataset: str = "") -> dict:
    """Ask the model what a user would do with a flagged case and what each outcome is roughly worth.
    Returns the raw fields; core.decide.scenario() checks and fills them in."""
    cols = _column_samples(df, target)
    prompt = (
        f"Dataset: {dataset or 'uploaded file'}. A beginner is building a model that predicts whether `{target}` = "
        f"{positive}. When the model flags a case, they will take ONE practical action on it.\n\n"
        f"COLUMNS (name: example values):\n{json.dumps(cols, ensure_ascii=False)}\n\n"
        "Fill in, in plain words a beginner understands:\n"
        "- yes_word: 1-3 words naming a 'yes' case, as an adjective or past participle (e.g. 'cancelled', "
        "'churned', 'defaulted').\n"
        "- case_noun: the singular noun for one row (e.g. 'booking', 'customer', 'loan').\n"
        "- action: the most natural action, as a short verb phrase without a subject (e.g. 'ask for a deposit').\n"
        "- gain, fp, fn: realistic, round dollar amounts per case: what acting on a real yes case gains, what acting "
        "on a case that turns out 'no' costs (false alarm), and what missing a real yes case costs.\n"
        "- gain_example, fp_example, fn_example: one short phrase each explaining that amount "
        "(e.g. 'the room is resold').\n"
        "- reaction: one short phrase on how people might react to the action itself "
        "(e.g. 'a guest asked for a deposit may book elsewhere').\n"
        'Reply as JSON with exactly these keys.'
    )
    return _json(complete([{"role": "user", "content": prompt}], json_mode=True, timeout=45))


def ask(messages: list[dict], extra: str = "") -> str:
    """Send the conversation plus the current app context to the model."""
    ctx = json.dumps(context(), default=str)
    full = [{"role": "system", "content": SYSTEM + f"\n\nCONTEXT:\n{ctx}" + (f"\n\n{extra}" if extra else "")}] + messages
    return complete(full)


def status(force: bool = False) -> tuple[bool, str]:
    """(working?, model in use or an error message), from a tiny test request.
    Remembered for 15 minutes when it works, 1 minute when it fails."""
    if not available():
        return False, "No API key yet."
    import time

    ok, msg, at = st.session_state.get("_llm_status", (None, "", 0.0))
    if not force and ok is not None and time.time() - at < (900 if ok else 60):
        return ok, msg
    try:
        complete([{"role": "user", "content": "Reply with the single word: ready"}], timeout=15)
        ok, msg = True, st.session_state.get("_llm_model", model_name())
    except Exception as e:
        ok, msg = False, friendly_error(e)
    st.session_state["_llm_status"] = (ok, msg, time.time())
    return ok, msg


def sidebar_label() -> str:
    if not available():
        return "AI coach is off (no API key)"
    ok, msg, _ = st.session_state.get("_llm_status", (None, "", 0))
    if ok is None:
        return "AI coach: key found"
    return "AI coach is on" if ok else "AI coach isn't working right now. Open it for details."


def md(text: str) -> str:
    """Show dollar amounts as text, not as LaTeX math."""
    return text.replace("$", "\\$")


def friendly_error(e: Exception) -> str:
    """Turn API failures into something a user can act on."""
    name = type(e).__name__
    if name == "AuthenticationError":
        return ("The API key was rejected. Check OPENAI_API_KEY in `.streamlit/secrets.toml`, then restart the app. "
                "Everything else in Glassbox still works.")
    if name == "RateLimitError" and "quota" in str(e).lower():
        return ("The OpenAI account behind this key has no credits left. Add credit at platform.openai.com → "
                "Settings → Billing (a ChatGPT subscription doesn't include it), then ask again. "
                "Everything else in Glassbox still works.")
    if name == "RateLimitError":
        return "OpenAI says the key is out of credits or over its rate limit. Wait a minute, or check the account's billing."
    if name in ("NotFoundError", "PermissionDeniedError"):
        return (f"This key cannot use the model `{model_name()}`, and no other chat model was found. Set OPENAI_MODEL in "
                "`.streamlit/secrets.toml` to one it can use.")
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Could not reach OpenAI. Check the internet connection (some campus or company networks block it)."
    return f"The assistant is unavailable right now ({name}: {e})."


def ask_box(page: str):
    """Follow-up question inside a page's Coach box. An empty question asks for a plain-English walkthrough."""
    with st.form(f"ask::{page}", clear_on_submit=False, border=False):
        q = st.text_input("Ask the AI coach a follow-up question", key=f"q::{page}",
                          placeholder="e.g. What does this mean for me? (or leave empty for a simple summary)")
        go = st.form_submit_button("Ask", icon=":material/auto_awesome:")
    if go:
        question = q.strip() or f"Walk me through the {page} results in plain English. What should I do next?"
        with st.spinner("Thinking…"):
            try:
                answer = ask([{"role": "user", "content": question}], extra=f"The user is on the {page} page.")
                st.session_state.setdefault("coach_answers", {})[page] = (question, answer)
            except Exception as e:  # network/key problems shouldn't crash the page
                st.warning(friendly_error(e))
    if page in st.session_state.get("coach_answers", {}):
        question, answer = st.session_state.coach_answers[page]
        st.caption(f"You asked: {question}")
        st.info(md(answer), icon=":material/auto_awesome:")


# ------------------------------------------------------------------------------------------------ Ask your data
def _native(v):
    return v.item() if hasattr(v, "item") else v


def data_question_box(key: str, examples: tuple[str, ...] = ()):
    """The AI writes pandas code for a question about the data; Glassbox checks it, runs it, and shows the result."""
    from core import analyst

    s = st.session_state
    df, target, positive = s.get("df"), s.get("target"), _native(s.get("positive"))
    if df is None or target is None:
        st.info("Load data and pick an outcome first.")
        return
    with st.form(f"data_q::{key}", border=False):
        q = st.text_input("Question", key=f"dq::{key}", label_visibility="collapsed",
                          placeholder=examples[0] if examples else "e.g. What share of rows are yes, by month?")
        go = st.form_submit_button("Ask your data", type="primary", icon=":material/auto_awesome:")
    store = s.setdefault("data_answers", {})
    if go and q.strip():
        system = analyst.PROMPT.format(name=s.get("dataset_name"), rows=len(df), target=target, positive=positive,
                                       schema=analyst.schema(df), max_rows=analyst.MAX_ROWS)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": q.strip()}]
        plan, value, problem = {}, None, None
        with st.spinner("Writing and running the code…"):
            for attempt in range(2):  # one repair round if the first code fails
                try:
                    plan = analyst.parse(complete(messages, json_mode=True))
                    value = analyst.run(plan["code"], df)
                    problem = None
                    break
                except analyst.UnsafeCode as e:
                    problem = f"Glassbox refused to run the code: {e}"
                except (RuntimeError, TimeoutError) as e:
                    problem = f"The code failed: {e}"
                except Exception as e:  # API problems: no point retrying
                    problem = friendly_error(e)
                    break
                messages += [{"role": "assistant", "content": json.dumps(plan)},
                             {"role": "user", "content": f"{problem}. Fix the code. Same JSON format."}]
            answer = ""
            if problem is None:
                try:
                    answer = complete([
                        {"role": "system", "content": "Answer the question in 1-3 plain-English sentences, using only "
                                                      "the result table below. Mention the key numbers. Point out if a "
                                                      "group is very small. Do not speculate about causes."},
                        {"role": "user", "content": f"Question: {q}\n\nResult:\n{analyst.preview(value)}"}])
                except Exception as e:
                    answer = friendly_error(e)
        store[key] = {"question": q.strip(), "plan": plan, "value": value, "problem": problem, "answer": answer}
        s.setdefault("data_questions", []).append({"question": q.strip(), "answer": answer or problem})
    if key in store:
        a = store[key]
        if a["problem"]:
            st.warning(a["problem"])
        else:
            st.markdown(md(a["answer"]))
            v = a["value"]
            if isinstance(v, pd.DataFrame):
                from core import ui

                spec = analyst.chart_spec(v)
                if spec:
                    import altair as alt

                    x, y = spec
                    ui.chart(alt.Chart(v).mark_bar(color=ui.BLUE, cornerRadiusEnd=4).encode(
                        x=alt.X(f"{y}:Q", title=y), y=alt.Y(f"{x}:N", sort="-x", title=x), tooltip=list(v.columns)))
                ui.table(v, hide_index=True)
            else:
                st.metric("Answer", f"{v:,.3f}" if isinstance(v, float) else str(v))
        if a["plan"].get("code"):
            with st.expander("See the code the AI wrote", icon=":material/code:"):
                st.caption("Glassbox checked this code (no files, no internet, no imports) before running it on a "
                           "copy of your data.")
                if a["plan"].get("explanation"):
                    st.caption(a["plan"]["explanation"])
                st.code(a["plan"]["code"], language="python")
