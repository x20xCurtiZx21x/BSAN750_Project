# Glassbox · BSAN 750 Final Project

**An ML toolbox where nothing is a black box.** A Streamlit app that walks someone who has never built a model from a spreadsheet to a decision they can defend: data check, leakage and timing checks, a fair model comparison, plain-English explanations, a cost-based action threshold, and an AI coach.

- **Live app:** _add the Streamlit Community Cloud link here after deploying (main file `glassbox/app.py`)_
- **Code, example data and full guide:** [`glassbox/`](glassbox/README.md)

## Run it on your computer

You need Python 3.9 or newer ([python.org/downloads](https://www.python.org/downloads/); on Windows, tick **"Add python.exe to PATH"** in the installer). Download this repo (**Code → Download ZIP**, then unzip) and open a terminal in the `glassbox` folder.

**Mac (Terminal)**

```bash
cd path/to/BSAN750_Project/glassbox
python3 -m venv .venv               # first time only
source .venv/bin/activate
pip install -r requirements.txt     # first time only
streamlit run app.py
```

**Windows (PowerShell)**

```powershell
cd path\to\BSAN750_Project\glassbox
py -3 -m venv .venv                 # first time only
.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # first time only
streamlit run app.py
```

The app opens at http://localhost:8501; stop it with `Ctrl+C`. To switch on the AI coach and for troubleshooting, see [glassbox/README.md](glassbox/README.md#how-to-run-it).

Team: Ben, Esteban, Mason, Chase · Fall 2026
