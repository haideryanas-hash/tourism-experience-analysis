# 🧭 Tourism Experience Analytics

Streamlit Application - https://tourism-experience-analysis-kj6jlgyzr35xqc8e8lgbry.streamlit.app/

**Classification, prediction and recommendation system for tourism** — an end-to-end data-science project:
data cleaning → SQL warehouse → EDA → three machine-learning tasks → customer segmentation → interactive Streamlit app.

| | |
|---|---|
| **Data** | 52,930 raw visit records · 33,530 travellers · 153 origin countries · 30 rated attractions in Bali, Malang and Yogyakarta |
| **Business questions** | *How satisfied will a traveller be? Who will they travel with? What should they visit next? Which traveller segments exist?* |
| **Stack** | Python · pandas · scikit-learn · LightGBM · XGBoost · SQLite/SQL · Plotly · Streamlit |

## Headline results

| Task | Best approach | Hold-out result | Baseline |
|---|---|---|---|
| **Rating prediction** (regression) | LightGBM, target-encoded geography + visit context | **RMSE 0.900, R² 0.12** | mean: 0.961 · attraction-mean: 0.915 |
| **Visit-mode prediction** (5-class) | LightGBM + macro-F1-tuned decision weights | **Accuracy 44.7 %, macro-F1 0.318, top-2 acc. 73.8 %** | majority class: 42.0 % / 0.118 |
| **Recommendation** (returning travellers) | Hybrid: context + item-kNN + content + quality | **HitRate@5 71 %, NDCG@5 0.508** | popularity 0.430 · random 0.102 |
| **Recommendation** (new travellers) | Context (origin region + trip type) + quality | **NDCG@5 0.500, HitRate@1 30.5 %** | popularity 0.473 · random 0.099 |
| **Segmentation** | K-Means (k = 5, silhouette-selected) | 5 interpretable segments with marketing playbooks | — |

Ratings are inherently noisy (79 % of visits are 4–5★), so the honest takeaway is: *attraction quality explains most of the predictable
signal; traveller context adds a measurable but modest lift.* Full discussion, ablations and limitations are in the report in `docs/`.

## Quick start

```bash
pip install -r requirements.txt

# 1) (optional) rebuild everything from the raw Excel files in data/raw  (~15 min on one CPU core)
python run_pipeline.py                       # or: --only clean | --from segment | ...

# 2) launch the app (pre-trained models are already in models/)
streamlit run app/streamlit_app.py
```

## Project structure

```
Tourism_Experience_Analytics/
├── app/streamlit_app.py        Interactive app (6 tabs)
├── data/
│   ├── raw/                    The 10 original Excel files
│   └── processed/              master_dataset.csv · dim_*.csv · user_segments.csv · tourism.db (SQLite)
│                               Cleaned_Tourism_Dataset.xlsx  ← cleaned dataset deliverable
├── sql/                        schema.sql · analysis_queries.sql (CTEs, window functions)
├── src/
│   ├── config.py               paths, constants, type-group mapping
│   ├── data_cleaning.py        19 documented cleaning steps → star schema + master table
│   ├── features.py             leak-free prior-visit features, preprocessing pipelines, user profiles
│   ├── eda.py                  11 figures + statistical tests
│   ├── train_regression.py     rating model: 6 models, tuning, ablation, permutation importance
│   ├── train_classification.py visit-mode model (staged: compare → tune → final → ablate)
│   ├── recommender.py          hybrid recommender + 3 evaluation protocols
│   ├── segmentation.py         K-Means traveller segments + playbooks
│   ├── sql_analysis.py         loads SQLite and runs the analytical queries
│   ├── export_excel.py         formatted Excel deliverable
│   └── inference.py            prediction engine used by the app (Streamlit-free)
├── models/                     rating_regressor · visit_mode_classifier · recommender · segmenter (.joblib)
├── reports/
│   ├── figures/                fig01 … fig19 (PNG)
│   └── metrics/                every metric table as CSV/JSON, cleaning log, SQL results
├── docs/                       report (PDF/Word) + presentation (PPTX)
├── run_pipeline.py             one-command reproduction
└── requirements.txt
```

## Data issues found and fixed (details in `reports/metrics/cleaning_log.csv`)

1. **Attraction cities were wrong** – all 30 rated attractions are in Indonesia (Bali / Malang / Yogyakarta) but `AttractionCityId` 1/2/3 pointed to Cameroon/Chad rows → re-pointed.
2. **6,044 travellers had a home city belonging to another country** (e.g. an Australian "Melbourne" linked to the USA) → re-linked by (city name, traveller's country).
3. **3,722 duplicate transactions** (same user, attraction, month, mode and rating under different ids) → removed.
4. **`Updated_Item.xlsx` = the 30 real attractions + 1,668 generic placeholders** ("Main Street, …", text categories, zero transactions) → kept in the warehouse, flagged `IsRated = False`, excluded from modelling.
5. Duplicate country (Cyprus), continents stored as countries, `-` placeholders, 211 city names with casing/whitespace problems, 35 spelling variants of the same city, a missing city name, missing `CityId`s → standardised.

## Method highlights

* **No leakage**: train/test split is by *traveller* (never by row); group statistics (country/attraction target encoding) are fitted inside cross-validation folds; history features only use a traveller's strictly *earlier* visits (verified by brute force).
* **Imbalanced classes** (Business = 1.1 %): probabilities come from an unweighted, tuned LightGBM; a separate decision rule (per-class weights learned out-of-fold, constrained so accuracy never drops below the majority baseline) maximises macro-F1.
* **Recommender evaluated three ways**: temporal leave-one-out for returning travellers, a user-held-out cold-start protocol, and leave-one-pair-out RMSE. A *quality guardrail* stops the system from pushing popular-but-poorly-rated places (e.g. Kuta Beach, 3.41★).
* **Ablations** show which feature groups matter; several plausible ideas (city encoding, interaction features, post-visit rating) were tested and *rejected* because they added nothing.

## App tabs

1. **Overview** – filters, KPIs, world map, destination map, attraction performance, seasonality, visit-mode lift heatmap
2. **Visit-mode predictor** – probabilities, decision, marketing action, per-attraction heatmap
3. **Rating predictor** – expected rating, by-travel-party comparison, all-attraction ranking
4. **Recommendations** – new or existing traveller, interests, quality-emphasis slider, explanation of each recommendation
5. **Segments** – profiles, sizes, playbooks, traveller lookup
6. **Models & data quality** – every evaluation table/figure and the cleaning log

## Limitations (see report §12)

Only 30 attractions carry behavioural data; 72 % of travellers have a single recorded visit; ratings are skewed and noisy; visit volume falls sharply
after 2016 (likely a collection effect) and almost vanishes in 2020–22; the Business segment is only 1.1 % of visits; there are no price, duration or weather features.
