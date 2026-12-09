# 🔍 Glassbox: an ML toolbox where nothing is a black box

**From spreadsheet to decision, with every step explained using your own data.**

Glassbox is a Streamlit app that walks someone who has never built a model through a complete predictive-modelling workflow: check the data, prepare it, compare models fairly, understand the predictions, and turn them into a decision with a dollar value. Every step ends with a **Coach** card that explains why the step matters, what *your* results say, and what they cannot establish. An optional **AI coach** (OpenAI) answers follow-up questions, writes and runs analysis code on request, and drafts a decision memo.

BSAN 750 final group project, Fall 2026 · Ben, Esteban, Mason, Chase

---

## Quick start

You need Python 3.11 or newer. Open a terminal **in the `glassbox` folder** (the one with `app.py` in it).

**Mac**

```bash
python3 -m venv .venv               # one time
source .venv/bin/activate
pip install -r requirements.txt     # one time
streamlit run app.py
```

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv                 # one time
.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # one time
streamlit run app.py
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt with `.venv\Scripts\activate.bat`.

The app opens at http://localhost:8501. Stop it with `Ctrl+C`. Next time you only need the activate line and `streamlit run app.py`.

### Turn on the AI coach (optional)

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in the key:

```toml
OPENAI_API_KEY = "sk-..."
OPENAI_MODEL = "gpt-4o-mini"
```

Restart the app. The **AI coach** page shows whether the connection works and which model is in use. If the key cannot use the configured model, Glassbox switches to one it can. `secrets.toml` is git-ignored, so the key never reaches GitHub. Everything else, including the Coach boxes, works without a key.

### Deploy on Streamlit Community Cloud

1. Whoever has **admin rights on the GitHub repository** (or a fork of it) signs in at [share.streamlit.io](https://share.streamlit.io) and clicks **Create app**.
2. Repository: this repo · Branch: `main` · Main file path: `glassbox/app.py` · Advanced settings: Python 3.12.
3. Under **Advanced settings → Secrets**, paste the two lines from the AI section above.
4. Deploy. The first start takes a few minutes while packages install.

### Run the checks

Run these commands from the `glassbox` folder. The test suite does not require an API key.

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

**macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

GitHub Actions runs the suite on Python 3.11 through 3.14.

`tests/test_workflow.py` runs the whole workflow without the interface: leakage and timing checks, both split types, cutoff selection, the what-if search on many cases, odd CSV formats, an uploaded dataset end to end, and the safety checks on AI-written code.

---

## The workflow

| Step | Page | What it does |
|---|---|---|
| 0 | **Start** | Load the demo dataset or upload a CSV (comma, semicolon or tab separated; UTF-8 or Excel encoding) |
| 1 | **Check your data** | Pick what to predict and which answer to catch. Health report (missing values, duplicates, imbalance, ID columns). **Leakage detector** for columns that are too good to be true, or that have a large group with a 0% or 100% rate. **Prediction point**: when the prediction is made, and which columns are not known yet at that moment. Quick exploration chart |
| 2 | **Choose the inputs** | Suggested column drops, each with its reason; ID codes treated as categories; text dates and calendar years left out; one-hot encoding. Everything is fitted on training rows only |
| 3 | **Train and compare** | Removes exact duplicates, sets aside a "final exam" (most recent cases, or random), and tunes logistic regression, random forest, gradient boosting and a neural network in 3-fold "practice rounds" (cross-validation). Models are **compared on the practice rounds only**; the chosen model then sits **one final exam** on the untouched cases |
| 4 | **See why** | What the model pays attention to (permutation importance), plus **"Look at one case"**: why this case got its score (odds multipliers per feature) and the single change that would flip the decision |
| 5 | **Decide** | Enter the dollar value of a catch, a false alarm and a miss. The action threshold is **chosen in the practice rounds** (out-of-fold predictions), then checked on the final exam, with the break-even chance, a what-if-my-amounts-are-off check, a downloadable decision memo and the list of flagged cases |
| ✨ | **AI coach** | Chat about your results; **Ask your data** (the AI writes pandas code that Glassbox checks and runs); a transparent view of exactly what the AI sees |

### How the evaluation stays honest

1. Exact duplicate rows are removed **before** splitting, so the same booking cannot sit in both training and test.
2. The test rows are held out first. When the data has dates, they are the **most recent** rows, because the model will be used to score future cases.
3. Every choice is made inside the training rows with 3-fold cross-validation (the "practice rounds"): the tuning setting, the model, and the action threshold (using out-of-fold predictions, where each row is scored by a model that never saw it).
4. Only then is the chosen model scored on the test set (the "final exam"), once.

### How the AI is kept honest and safe

- It only receives numbers Glassbox computed (shown on the *What the AI can see* tab) plus what the Coach boxes said, never the raw rows.
- It is told to separate validation from test results and to treat dollar figures as scenarios, not proof.
- **Ask your data:** the AI's code is shown to the user and checked against an allow-list (no imports, files, network or private attributes). It then runs in a separate Python process, on a copy of the data, with a 20-second limit. If the code fails, the AI gets one chance to fix it.

---

## Demo: hotel cancellations (8 to 10 minutes)

`data/hotel_bookings.csv.gz`: 119,390 real bookings at a city hotel and a resort hotel in Portugal, July 2015 to August 2017 (Antonio, de Almeida & Nunes, 2019, *Hotel booking demand datasets*, Data in Brief 22). **Question:** which bookings will be cancelled, and when should the hotel ask for a deposit? The app shows the columns under plain-English names (*Days booked in advance* instead of `lead_time`, *Price per night in EUR* instead of `adr`, and so on; the mapping is `DEMO_COLUMNS` in `core/data.py`).

| Time | Page | What to show |
|---|---|---|
| 0:00 | Start | The problem: about a third of bookings cancel. Click **Start with the example** |
| 0:45 | Check your data | The leakage detector catches *Booking status* (it literally says "Cancelled") and its date. *Parking spaces* is flagged: none of the 7,383 bookings with one parking space cancelled, so it is recorded at arrival. Under *When would you use the prediction?* choose **When the booking is made**, which also rules out room assignment, booking changes, special requests and waiting-list days. *Optional:* Ask your data "cancellation rate by deposit type" |
| 2:30 | Choose the inputs | Each left-out column has its reason, including *Arrival year* (a future booking always has a later year). Save and continue |
| 3:15 | Train and compare | Explain practice rounds vs. final exam, then train (about a minute; instant on a re-run). 31,994 duplicates removed. Gradient boosting and random forest are effectively tied in practice (ranking score 0.858 vs. 0.857). The final exam on April to August 2017 gives 0.80: lower, because patterns shift over time. With random exam cases, practice and exam agree (0.85 and 0.85) |
| 5:00 | See why | *Country*, *Travel agent ID* and *Days booked in advance* carry most of the signal. Open *A close call* and read its what-if |
| 6:30 | Decide | $60 gained per caught cancellation, $25 per false alarm, $90 per missed one. The practice rounds pick a **13% action threshold** (break-even is 14%). On the final-exam bookings that is worth about **$10,600 per 1,000 bookings, $25,000 more than the 50% default**. Stress: these are scenarios built from the entered costs, since past data cannot show how guests react to a deposit request. Show the memo |
| 8:00 | AI coach | Ask "Why is the final exam score lower than the practice score?" The answer refers to the app's actual numbers |

Numbers can vary slightly between computers and library versions.

---

### Design

Plain words first, technical terms second: "practice rounds (cross-validation)", "final exam (test set)", "ranking score (AUC)", "action threshold". A glossary sits in the sidebar. The look follows Apple's conventions: system font, light grey canvas with white cards, one blue accent, pill-shaped buttons and Material icons instead of emoji (theme in `.streamlit/config.toml`, CSS in `core/ui.py`).

## Project structure

```
app.py               navigation + sidebar progress
steps/               one file per page
core/                the logic, independent of the UI
  data.py            loading, health report, leakage detector, prediction-point options, dates
  prep.py            preprocessing choices and the sklearn ColumnTransformer
  models.py          split, model zoo, cross-validated tuning and selection, final test check
  explain.py         permutation importance, per-row walkthrough, what-if
  decide.py          cost-based cutoff, break-even, sensitivity
  coach.py           the Coach boxes and the decision memo (rule-based, no AI needed)
  llm.py             OpenAI calls (model fallback, error messages), chat and Ask-your-data UI
  analyst.py         safety checks and sandboxed execution for AI-written code
  state.py           shared session state; changing a step resets later steps
  ui.py              shared page helpers
data/                demo dataset
tests/               workflow checks (pytest)
```

## Future extensions

- Numeric (regression) targets
- Score a new upload (e.g. next month's bookings) with the saved model
- Probability calibration and partial dependence plots
- Date columns turned into month and weekday features
