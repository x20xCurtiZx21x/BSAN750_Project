# Glassbox: the full guide

**From spreadsheet to decision, with every step explained using your own data.**

Glassbox is a Streamlit app that walks someone who has never built a model through a complete predictive-modelling workflow: check the data, prepare it, compare models fairly, understand the predictions, and turn them into a decision with a dollar value. Every step ends with a **Coach** card that explains why the step matters, what *your* results say, and what they cannot establish. An optional **AI coach** (OpenAI) answers follow-up questions, writes and runs analysis code on request, and drafts a decision memo.

BSAN 750 final group project, Fall 2026 · Ben, Esteban, Mason, Chase · **Live app:** [glassbox-bsan750.streamlit.app](https://glassbox-bsan750.streamlit.app) · [Project overview](../README.md)

---

## How to run it

### 1. One-time setup

**Install Python** (3.11 or newer) if you don't have it:
- **Mac:** open Terminal and type `python3 --version`. If you see a version number, you're set. Otherwise install it from [python.org/downloads](https://www.python.org/downloads/).
- **Windows:** install it from [python.org/downloads](https://www.python.org/downloads/). In the installer, **tick "Add python.exe to PATH"** before clicking Install. Then open PowerShell and check with `py --version`.

**Get the code:** on the GitHub page click **Code → Download ZIP** and unzip it, or, if you use Git:

```bash
git clone https://github.com/x20xCurtiZx21x/Glassbox.git
```

**Install the app's packages** (takes a few minutes the first time). Open a terminal *in the `glassbox` folder*, the one that contains `app.py`:

<table><tr><th>Mac (Terminal)</th><th>Windows (PowerShell)</th></tr><tr><td>

```bash
cd path/to/Glassbox/glassbox
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

</td><td>

```powershell
cd path\to\Glassbox\glassbox
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

</td></tr></table>

Tip: type `cd ` (with a space), then drag the `glassbox` folder onto the terminal window to fill in its path.

### 2. Start the app (every time)

<table><tr><th>Mac (Terminal)</th><th>Windows (PowerShell)</th></tr><tr><td>

```bash
cd path/to/Glassbox/glassbox
source .venv/bin/activate
streamlit run app.py
```

</td><td>

```powershell
cd path\to\Glassbox\glassbox
.venv\Scripts\Activate.ps1
streamlit run app.py
```

</td></tr></table>

The app opens in your browser at http://localhost:8501. To stop it, click the terminal window and press `Ctrl+C` (on Mac too).

### 3. Turn on the AI coach (optional)

The app works fully without this; it only adds the floating **Ask the AI coach** button's answers. You need an OpenAI API key with credit on the account (a ChatGPT subscription does not include API credit).

<table><tr><th>Mac (Terminal)</th><th>Windows (PowerShell)</th></tr><tr><td>

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
open -e .streamlit/secrets.toml
```

</td><td>

```powershell
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
notepad .streamlit\secrets.toml
```

</td></tr></table>

Replace `sk-...` with your key, save, and restart the app. The file should contain:

```toml
OPENAI_API_KEY = "sk-..."
OPENAI_MODEL = "gpt-4o-mini"
```

If the key can't use the configured model, Glassbox switches to one it can. `secrets.toml` is git-ignored, so the key never ends up on GitHub.

### If something goes wrong

| Problem | Fix |
|---|---|
| `command not found: streamlit` / `streamlit is not recognized` | The environment isn't active. Run the `source .venv/bin/activate` (Mac) or `.venv\Scripts\Activate.ps1` (Windows) line again. |
| `No such file or directory: requirements.txt` or `app.py` | You are in the wrong folder. `cd` into the `glassbox` folder (the one with `app.py`). |
| Windows: "running scripts is disabled on this system" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (answer Y), or use Command Prompt and `.venv\Scripts\activate.bat`. |
| Windows: `py` is not recognized | Reinstall Python and tick "Add python.exe to PATH", or try `python` instead of `py -3`. |
| "Port 8501 is already in use" | The app is already running in another terminal. Use that one, or stop it with `Ctrl+C`. |
| The AI coach says the account has no credit | Add credit at platform.openai.com → Settings → Billing, then ask again. |

### Deploy on Streamlit Community Cloud

1. Whoever has **admin rights on the GitHub repository** (or a fork of it) signs in at [share.streamlit.io](https://share.streamlit.io) and clicks **Create app**.
2. Repository: this repo · Branch: `main` · Main file path: `glassbox/app.py` · Advanced settings: Python 3.12.
3. Under **Advanced settings → Secrets**, paste the two lines from the AI section above.
4. Deploy. The first start takes a few minutes while packages install.

### Run the checks

Run these from the `glassbox` folder. The tests don't need an API key and take about 30 seconds.

<table><tr><th>Mac (Terminal)</th><th>Windows (PowerShell)</th></tr><tr><td>

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

</td><td>

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q
```

</td></tr></table>

GitHub Actions runs the same tests on Python 3.11 to 3.14 for every pull request into `main`.

`tests/test_workflow.py` runs the whole workflow without the interface: leakage and timing checks, both split types, cutoff selection, the what-if search on many cases, odd CSV formats, an uploaded dataset end to end, the check that only the chosen model is scored on the test set, the too-good-to-be-true warning, and the safety checks on AI-written code.

---

## The workflow

The screen has three parts: the **step list** on the left (with progress ticks; click a step to jump to it), the **workflow** in the middle as one page you scroll down (each step appears once the one before it is done), and the floating **AI coach** in the bottom-right corner.

| Step | Page | What it does |
|---|---|---|
| 0 | **Start** | Load the demo dataset or upload a CSV (comma, semicolon or tab separated; UTF-8 or Excel encoding) |
| 1 | **Check your data** | Pick what to predict and which answer to catch. Health report (missing values, duplicates, imbalance, ID columns). **Leakage detector** for columns that are too good to be true, or that have a large group with a 0% or 100% rate. **Prediction point**: when the prediction is made, and which columns are not known yet at that moment. Quick exploration chart |
| 2 | **Choose the inputs** | Suggested column drops, each with its reason; ID codes treated as categories; text dates and calendar years left out; one-hot encoding. Everything is fitted on training rows only |
| 3 | **Train and compare** | Removes exact duplicates, sets aside a test set (most recent cases, or random), and tunes logistic regression, random forest, gradient boosting and a neural network with 3-fold cross-validation. Models are **compared on validation only**, and Glassbox **recommends one**: the best validation score, unless a simpler model is within the wobble between rounds. The model you take forward is then **tested once** on the untouched cases |
| 4 | **See why** | What the model pays attention to (permutation importance), plus **"Look at one case"**: why this case got its score (odds multipliers per feature) and the single change that would flip the decision |
| 5 | **Decide** | Enter the dollar value of a catch, a false alarm and a miss. The action threshold is **chosen in validation** (out-of-fold predictions), then checked on the test set, with the break-even chance, a what-if-my-amounts-are-off check, a downloadable decision memo and the list of flagged cases |
| ✨ | **AI coach** (floating, bottom right) | Chat about your results; **Ask your data** (the AI writes pandas code that Glassbox checks and runs); a transparent view of exactly what the AI sees |

### How the evaluation stays honest

1. Exact duplicate rows are removed **before** splitting, so the same booking cannot sit in both training and test.
2. The test rows are held out first. When the data has dates, they are the **most recent** rows, because the model will be used to score future cases.
3. Every choice is made inside the training rows with 3-fold cross-validation (validation): the tuning setting, the model, and the action threshold (using out-of-fold predictions, where each row is scored by a model that never saw it).
4. Only then is the chosen model scored on the test set, once.

### How the AI is kept honest and safe

- It only receives numbers Glassbox computed (shown under *What the AI can see* in the coach panel) plus what the Coach cards said, never the raw rows.
- It is told to separate validation from test results and to treat dollar figures as scenarios, not proof.
- **Ask your data:** the AI's code is shown to the user and checked against an allow-list (no imports, files, network or private attributes). It then runs in a separate Python process, on a copy of the data, with a 20-second limit. If the code fails, the AI gets one chance to fix it.

---

## Demo: hotel cancellations (8 to 10 minutes)

`data/hotel_bookings.csv.gz`: 119,390 real bookings at a city hotel and a resort hotel in Portugal, July 2015 to August 2017 (Antonio, de Almeida & Nunes, 2019, *Hotel booking demand datasets*, Data in Brief 22). **Question:** which bookings will be cancelled, and when should the hotel ask for a deposit? The app shows the columns under plain-English names (*Days booked in advance* instead of `lead_time`, *Price per night in EUR* instead of `adr`, and so on; the mapping is `DEMO_COLUMNS` in `core/data.py`).

| Time | Page | What to show |
|---|---|---|
| 0:00 | Start | The problem: about a third of bookings cancel. Click **Start with the example** |
| 0:45 | Check your data | The leakage detector catches *Booking status* (it literally says "Cancelled") and its date. Under *When would you use the prediction?* the AI coach reads the column names, assumes the prediction is made when the booking comes in, and suggests details that aren't known yet. Make sure *Room type given* (not *Room type booked*), *Changes to the booking*, *Special requests* and *Days on waiting list* are all marked; its picks vary from run to run. *Parking spaces* is also flagged from the data itself: none of the 7,383 bookings with one were cancelled. Open **Ask the AI coach about this list** and ask "Is there anything else I should take out?" *Optional:* Ask your data "cancellation rate by deposit type" |
| 2:30 | Choose the inputs | Each left-out column has its reason, including *Arrival year* (a future booking always has a later year). Save and continue |
| 3:15 | Train and compare | Explain validation vs. test, then train (a minute or two online, about a minute locally; instant on a re-run). 31,994 duplicates removed. Point out the recommendation card: it names the model to use and explains why (best validation score, or the simpler of two tied models). Gradient boosting wins; its test score on the most recent bookings (0.81 online, 0.80 locally) is lower than validation (0.84 online, 0.86 locally) because patterns shift over time. With random test cases, validation and test agree (0.85 and 0.85) |
| 5:00 | See why | *Country*, *Travel agent ID* and *Days booked in advance* carry most of the signal. Open *A close call* and read its what-if |
| 6:30 | Decide | Start from $50 gained per caught cancellation, $20 per false alarm and $50 per missed one (with the AI coach on, it suggests amounts for the dataset instead). Validation picks the action threshold: **13%** online, 14% locally. On the test bookings that is worth **$8,048 per 1,000 bookings online, $14,528 more than the 50% default** ($9,644 and $16,140 locally), flagging about two thirds of bookings and catching 96% of cancellations. Stress: these are scenarios built from the entered amounts, since past data cannot show how guests react to a deposit request. Show the memo |
| 8:00 | AI coach | Click **Ask the AI coach** and ask "Why is the test score lower than the validation score?" The answer uses the app's actual numbers. In *Ask your data*, try "How often are bookings cancelled for each deposit type?" and open the code the AI wrote |

Numbers can vary slightly between computers and library versions.

---

### Design

Plain words first, technical terms second: "validation (cross-validation)", "test set", "ranking score (AUC)", "action threshold". A glossary sits in the sidebar. The look follows Apple's conventions: system font, light grey canvas with white cards, one blue accent, pill-shaped buttons and Material icons instead of emoji (theme in `.streamlit/config.toml`, CSS in `core/ui.py`).

## Project structure

```
app.py               the one-page layout: runs the sections in order, draws the step list
steps/               one file per section (home, data_check, prep, model_lab, explain, decide)
                     plus assistant.py, the floating AI coach
core/                the logic, independent of the UI
  data.py            loading, health report, leakage detector, prediction-point options, dates
  prep.py            preprocessing choices and the sklearn ColumnTransformer
  models.py          split, model zoo, cross-validated tuning and selection, final test check
  explain.py         permutation importance, per-row walkthrough, what-if
  decide.py          cost-based cutoff, break-even, sensitivity
  coach.py           the Coach cards and the decision memo (rule-based, no AI needed)
  llm.py             OpenAI calls (model fallback, error messages), chat and Ask-your-data UI
  analyst.py         safety checks and sandboxed execution for AI-written code
  state.py           shared session state; changing a step resets later steps
  ui.py              look and feel (Apple-style CSS), cards, charts, Coach card, glossary
data/                demo dataset
tests/               workflow checks (pytest)
```

## Future extensions

- Numeric (regression) targets
- Score a new upload (e.g. next month's bookings) with the saved model
- Probability calibration and partial dependence plots
- Date columns turned into month and weekday features
