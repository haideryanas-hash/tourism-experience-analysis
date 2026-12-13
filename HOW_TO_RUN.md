# How to run this project — step by step

You need **Python 3.10 or newer** (tested on 3.12) and about 1 GB of free disk space. No GPU, no database server.

## A. Run the app (fastest — 5 minutes)

The cleaned data and the trained models are already included, so you can launch the app straight away.

**Step 1 — Unzip** `Tourism_Experience_Analytics.zip` and open a terminal *inside* the unzipped folder
(Windows: open the folder, click the address bar, type `cmd`, press Enter. Mac: right-click folder → *New Terminal at Folder*).

**Step 2 — Create a virtual environment** (keeps the project's libraries separate from the rest of your computer)

| | Windows | Mac / Linux |
|---|---|---|
| create | `python -m venv .venv` | `python3 -m venv .venv` |
| activate | `.venv\Scripts\activate` | `source .venv/bin/activate` |

You should now see `(.venv)` at the start of the terminal line.

**Step 3 — Install the libraries**
```
pip install -r requirements.txt
```
(If you later see a "models could not be loaded" error, use the exact versions instead: `pip install -r requirements-lock.txt`.)

**Step 4 — Start the app**
```
streamlit run app/streamlit_app.py
```
Your browser opens at http://localhost:8501. Stop it with `Ctrl + C` in the terminal.

**What to try in the app**
1. *Overview* tab – use the Filters box (years, continent, visit mode).
2. *Visit-mode predictor* – pick a country, month and attraction (e.g. Waterbom Bali → Family).
3. *Rating predictor* – compare Kuta Beach with Waterbom Bali.
4. *Recommendations* – choose "New traveller" (country + trip type + interests) or "Existing traveller" (try UserId 16).
5. *Segments* – see the 5 traveller segments and marketing playbooks.
6. *Models & data quality* – every evaluation table, figure and the cleaning log.

## B. Re-create everything from the raw Excel files (about 15 minutes)

Do Steps 1–3 above, then:
```
python run_pipeline.py
```
This runs, in order: **clean → eda → regression → classification (4 stages) → segment → recommend → sql → excel**
and rewrites `data/processed/`, `models/`, `reports/figures/` and `reports/metrics/`.

Useful variants:
```
python run_pipeline.py --only clean        # just the data cleaning (6 seconds)
python run_pipeline.py --only eda          # just the figures and statistical tests
python run_pipeline.py --from segment      # resume from a step (segment, recommend, sql, excel are fast)
```
Single-step alternatives (same thing): `python -m src.data_cleaning`, `python -m src.eda`, `python -m src.train_regression`,
`python -m src.train_classification --stage compare|tune|final|ablate`, `python -m src.segmentation`,
`python -m src.recommender`, `python -m src.sql_analysis`, `python -m src.export_excel`.

## C. Where to find things

| You want… | Open |
|---|---|
| The **cleaned dataset** | `data/processed/Cleaned_Tourism_Dataset.xlsx` (Excel) or `data/processed/master_dataset.csv` |
| What was cleaned and why | `reports/metrics/cleaning_log.csv` (also a sheet in the Excel file) |
| The **source code** | `src/` (one file per stage) and `app/streamlit_app.py` |
| SQL schema + queries | `sql/schema.sql`, `sql/analysis_queries.sql`; database: `data/processed/tourism.db` (open with DB Browser for SQLite) |
| All charts | `reports/figures/` |
| All result tables | `reports/metrics/` |
| The written **report** | `docs/REPORT.md` has the link; export it to Word/PDF from there |

## D. Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` | The virtual environment is not active – repeat the *activate* line from Step 2 |
| "models could not be loaded" in the app | `pip install -r requirements-lock.txt` (exact versions) **or** `python run_pipeline.py` to retrain on your machine |
| `ModuleNotFoundError: src` | Run commands from the project's top folder (where `run_pipeline.py` lives) |
| Port already in use | `streamlit run app/streamlit_app.py --server.port 8600` |
| A step takes long | Normal: regression ≈ 4 min and classification ≈ 12 min on one CPU core |
