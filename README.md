# Glassbox

**A machine learning toolbox where nothing is a black box.** Glassbox takes someone who has never built a model from a spreadsheet to a decision they can defend, and explains every step in plain English along the way.

[![Open the live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://glassbox-bsan750.streamlit.app)
[![Tests](https://github.com/x20xCurtiZx21x/Glassbox/actions/workflows/glassbox-tests.yml/badge.svg)](https://github.com/x20xCurtiZx21x/Glassbox/actions/workflows/glassbox-tests.yml)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20to%203.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

**Live app:** [glassbox-bsan750.streamlit.app](https://glassbox-bsan750.streamlit.app) · **Full guide:** [`glassbox/README.md`](glassbox/README.md)

BSAN 750 Foundations of Machine Learning and AI · University of Kansas School of Business · Fall 2026 · Ben, Esteban, Mason and Chase

![Glassbox home screen: five steps from data to decision](docs/images/home.png)

---

## The problem

A model can say a hotel booking has a 34% chance of being cancelled. That still leaves the manager with three questions no score answers:

1. **Can I trust the data?** Some columns quietly give the answer away, and some are not even known yet when the prediction is made.
2. **Why did the model say that?** A number with no reason is hard to act on and impossible to defend.
3. **What does a mistake cost?** Flagging a booking that would have stayed costs something different from missing one that cancels.

Most tools answer with a single accuracy number. Glassbox puts each question on screen and works through it with the user's own data.

## What it does

One page, five steps, in order. Each step ends with a **Coach** card that says why the step matters, what *your* results show, and what they cannot tell you.

| Step | Question it answers | What Glassbox does |
|---|---|---|
| **1. Check your data** | Can I use this data? | Health report (missing values, duplicates, imbalance, ID columns), a **leakage detector** for columns that are too good to be true, and a **prediction point** check that leaves out details not known yet when the prediction is made |
| **2. Choose the inputs** | Which inputs belong? | Suggests columns to drop, each with its reason. ID codes are treated as categories, not amounts. Every transformation is fitted on training rows only |
| **3. Train and compare** | Which model fits? | Tunes logistic regression, random forest, gradient boosting and a neural network with 3 fold cross validation, compares them on validation only, recommends one, then tests that model **once** |
| **4. See why** | Why this prediction? | What the model relies on (permutation importance), and any single case explained: what pushed its chance up or down, and the one change that would flip the decision |
| **5. Decide** | When should we act? | You enter what a catch, a false alarm and a miss are worth. Glassbox picks the action threshold worth the most in validation, checks it on the test set, and drafts a decision memo |

An optional **AI coach** (OpenAI) answers follow up questions about your results, suggests which details come too late to use, and can write and run small pandas analyses that you can inspect.

```mermaid
flowchart LR
    A["Upload a CSV<br/>or the example"] --> B["Step 1: check the data<br/>leakage and timing"]
    B --> C["Step 2: choose the inputs"]
    C --> D["Remove duplicates,<br/>set aside the test set"]
    D --> E["Step 3: cross validation<br/>tune, compare, recommend"]
    E --> F["Test the chosen<br/>model once"]
    F --> G["Step 4: see why"]
    G --> H["Step 5: decide<br/>threshold from validation"]
```

## See it in action

| Catch problems before they fool you | Compare four models fairly |
|---|---|
| ![Step 1: leakage detector and prediction point](docs/images/check-data.png) | ![Step 3: validation results and recommendation](docs/images/train-compare.png) |
| **Explain any single prediction** | **Turn chances into a decision worth money** |
| ![Step 4: why one booking got its score, and what would flip it](docs/images/one-case.png) | ![Step 5: action threshold and value per 1,000 bookings](docs/images/decide.png) |

## Try it in two minutes

1. Open the [live app](https://glassbox-bsan750.streamlit.app). On the free hosting tier the app sleeps when nobody uses it, so the first visit can take about 30 seconds.
2. Click **Start with the example**: 119,390 real bookings at two hotels in Portugal, with the question *which bookings will be cancelled?*
3. In step 1, under *When would you use the prediction?*, make sure these five are marked as not known yet: **Parking spaces**, **Room type given** (not *Room type booked*), **Changes to the booking**, **Special requests** and **Days on waiting list**. The hotel only learns these after the booking comes in. Glassbox pre-selects *Parking spaces* from the data, and the AI coach suggests others.
4. Click **Save and continue**, then **Train the models**. Online, training takes a minute or two the first time and is instant after that.
5. Scroll through steps 4 and 5.

**Bring your own data:** any CSV with one row per case and one yes/no column to predict (comma, semicolon or tab separated). A good public file to try is IBM's [Telco Customer Churn](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) sample: choose **Churn** as the outcome and **Yes** as the answer to catch. Glassbox leaves out `customerID` as an ID column and fills in the few blank `TotalCharges` cells on its own.

## Results on the hotel example

The honest setup from *Try it* above: all four models, the most recent 25% of the sampled bookings held out as the test set, and the step 5 starting amounts of $50 per catch, $20 per false alarm and $50 per miss. The free server is slow and shared, so the live app samples 5,000 bookings by default; run locally, Glassbox samples 20,000. You can change the sample size online under *Advanced settings* in step 3.

| | Live app (5,000 bookings) | Run locally (20,000 bookings) |
|---|---|---|
| Exact duplicate rows removed before splitting | 31,994 | 31,994 |
| Recommended model | Gradient boosting | Gradient boosting |
| Ranking score (AUC) in validation | 0.84 | 0.86 |
| Ranking score (AUC) on the test set, the most recent bookings | **0.81** (1,250 bookings, late March to August 2017) | **0.80** (5,000 bookings, April to August 2017) |
| Action threshold chosen in validation | Act when the chance is 13% or more | Act when the chance is 14% or more |
| Value on the test set | **$8,048 per 1,000 bookings**, $14,528 more than the default 50% threshold | **$9,644 per 1,000 bookings**, $16,140 more than the default 50% threshold |
| Bookings flagged, and cancellations caught | 65% flagged, 96% caught | 66% flagged, 96% caught |

The test score is lower than validation because cancellation patterns shift over time, and Glassbox reports that gap instead of hiding it. With a random test set the two scores agree (0.85 and 0.85 locally). The dollar figures are scenarios built from the amounts entered, not proof of how guests would react. With the AI coach on, step 5 starts from amounts the coach suggests for the dataset, so the dollar figures change with them.

## How the evaluation stays honest

- **No copies across the split.** Exact duplicates are removed before the test set is set aside, so the same booking cannot sit on both sides.
- **No peeking at the answer.** The leakage detector flags *Booking status* (it literally says "Cancelled") and its date. The prediction point check asks when the prediction is made and leaves out details not known yet at that moment, such as the room actually given or later changes. Columns the data itself gives away (no booking with a parking space was ever cancelled) are pre-selected.
- **Test on the future.** When the data has dates, the test set is the most recent cases, because that is how the model will be used.
- **Every choice in validation.** The tuning setting, the model and the action threshold are all chosen with cross validation inside the training rows. The threshold uses out of fold predictions, where each row is scored by a model that never saw it.
- **One test, at the end.** Only the chosen model is scored on the test set, once.

An end to end test suite checks these rules on every pull request, on Python 3.11 to 3.14.

## How the AI coach is kept honest and safe

- It only sees numbers Glassbox computed, never the raw rows. The coach panel shows exactly what it receives.
- It is instructed to separate validation from test results and to treat dollar figures as scenarios.
- Code it writes for *Ask your data* is shown to the user, checked against an allow list (no imports, files or network), and run in a separate process on a copy of the data with a 20 second limit.

The app works fully without an API key. Only the coach's answers need one.

## Run it on your computer

You need Python 3.11 or newer. Download this repo (**Code → Download ZIP**) and open a terminal in the `glassbox` folder.

**Mac (Terminal)**

```bash
cd path/to/Glassbox/glassbox
python3 -m venv .venv                                  # first time only
.venv/bin/python -m pip install -r requirements.txt    # first time only
.venv/bin/python -m streamlit run app.py
```

**Windows (PowerShell)**

```powershell
cd path\to\Glassbox\glassbox
py -3 -m venv .venv                                          # first time only
.venv\Scripts\python.exe -m pip install -r requirements.txt  # first time only
.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at http://localhost:8501. Stop it with `Ctrl+C`. Calling the environment's own Python, as above, avoids accidentally running a `streamlit` installed for another project. For the AI coach, troubleshooting, tests and deployment, see the [full guide](glassbox/README.md).

## Repository layout

```
glassbox/
  app.py            one page layout and step list
  steps/            one file per step, plus the floating AI coach
  core/             the logic, independent of the interface
                    (data checks, prep, models, explain, decide, coach, AI safety)
  data/             hotel bookings example data
  tests/            end to end workflow tests (pytest)
  README.md         full guide
docs/images/        screenshots used in this README
.github/workflows/  tests on Python 3.11 to 3.14 for every pull request
```

**Built with** Python, Streamlit, scikit-learn, pandas, NumPy, Altair, the OpenAI API (optional), pytest and GitHub Actions.

## Limitations

- Yes/no outcomes only. Numeric targets (regression) are not supported yet.
- Feature importance shows what the model relies on, not cause and effect.
- The test set is one sample from one period. A different period would give a somewhat different score.
- Dollar values depend entirely on the amounts the user enters.

## Data

Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. [doi.org/10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). Released under CC BY 4.0. Customer and hotel identifiers were removed by the authors.

## Team

Ben, Esteban, Mason and Chase · BSAN 750 final project · University of Kansas School of Business · Fall 2026
