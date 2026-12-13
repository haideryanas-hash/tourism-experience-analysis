"""
Feature engineering & reusable preprocessing
============================================

* ``load_master``            - read the cleaned dataset
* ``add_prior_history``      - leak-free "what did this user do BEFORE this visit" features
* ``make_preprocessor``      - sklearn ColumnTransformer shared by regression & classification
* ``build_user_profiles``    - one row per user (used for segmentation and the app)

Design principles
-----------------
1. No target leakage. Group-level statistics (country / city / attraction average rating or
   visit-mode mix) are produced by sklearn's ``TargetEncoder`` *inside* the model pipeline, so
   they are always fitted on training folds only (with internal cross-fitting).
2. History features only look at the same user's strictly EARLIER visits (earlier month), so a
   row never sees its own label or anything from its own future.
3. Everything that is available at prediction time in the app (location, month, year, chosen
   attraction, optional history) is a feature. Rating is NOT a feature of the visit-mode model
   because it is only known after the visit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from . import config as cfg

MODES = cfg.MODE_ORDER
PRIOR_SHARE_COLS = [f"prior_share_{m}" for m in MODES]

# --- feature groups ---------------------------------------------------------
OHE_COLS = ["Continent", "Region", "AttractionType", "AttractionCity", "VisitMonth"]
TE_COLS = ["Country", "AttractionId"]          # City is optional (extra_te): tested, no gain
NUM_COLS = ["VisitYear", "attr_log_visits", "prior_visits", "prior_mean_rating", "has_history"] + PRIOR_SHARE_COLS


def load_master() -> pd.DataFrame:
    return pd.read_csv(cfg.MASTER_CSV, parse_dates=["VisitDate"])


# --------------------------------------------------------------------------- #
# History features
# --------------------------------------------------------------------------- #
def add_prior_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every visit add features describing the SAME user's strictly earlier visits:
    number of prior visits, their mean rating and the share of each visit mode.
    Also adds ``attr_log_visits`` - log popularity (visit count) of the attraction.
    """
    d = df.copy()
    d["t"] = d["VisitYear"] * 12 + d["VisitMonth"]

    # aggregate to (user, month), then running totals shifted by one month-group
    g = d.groupby(["UserId", "t"])
    agg = g.agg(n=("Rating", "size"), s=("Rating", "sum")).reset_index()
    modes = pd.crosstab([d["UserId"], d["t"]], d["VisitMode"]).reindex(columns=MODES, fill_value=0).reset_index()
    agg = agg.merge(modes, on=["UserId", "t"]).sort_values(["UserId", "t"])

    cum_cols = ["n", "s"] + MODES
    cum = agg.groupby("UserId")[cum_cols].cumsum()
    prior = cum - agg[cum_cols]                      # totals strictly before this month
    prior.columns = [f"p_{c}" for c in cum_cols]
    agg = pd.concat([agg[["UserId", "t"]], prior], axis=1)

    d = d.merge(agg, on=["UserId", "t"], how="left")
    d["prior_visits"] = d["p_n"].astype(int)
    d["has_history"] = (d["prior_visits"] > 0).astype(int)
    d["prior_mean_rating"] = np.where(d["prior_visits"] > 0, d["p_s"] / d["prior_visits"].replace(0, np.nan), np.nan)
    for m in MODES:
        d[f"prior_share_{m}"] = np.where(d["prior_visits"] > 0, d[f"p_{m}"] / d["prior_visits"].replace(0, np.nan), np.nan)

    pop = d["AttractionId"].map(d["AttractionId"].value_counts())
    d["attr_log_visits"] = np.log1p(pop)
    return d.drop(columns=["t", "p_n", "p_s"] + [f"p_{m}" for m in MODES])


# --------------------------------------------------------------------------- #
# Preprocessing pipeline
# --------------------------------------------------------------------------- #
def feature_lists(task: str, use_history: bool = True, extra_ohe: list[str] | None = None,
                  extra_te: list[str] | None = None, extra_num: list[str] | None = None,
                  drop_cols: list[str] | None = None):
    """Return (one-hot cols, target-encoded cols, numeric cols) for a task."""
    ohe = list(OHE_COLS) + (["VisitMode"] if task == "regression" else []) + (extra_ohe or [])
    te = list(TE_COLS) + (extra_te or [])
    num = list(NUM_COLS) + (extra_num or [])
    if not use_history:
        num = [c for c in num if not c.startswith("prior_") and c != "has_history"]
    for c in drop_cols or []:
        ohe, te, num = [[x for x in lst if x != c] for lst in (ohe, te, num)]
    return ohe, te, num


def feature_columns(task: str, **kw) -> list[str]:
    """Raw input columns a model for ``task`` needs (what the app must supply)."""
    ohe, te, num = feature_lists(task, **kw)
    return list(dict.fromkeys(ohe + te + num))


def make_preprocessor(task: str, scale: bool = False, **kw) -> ColumnTransformer:
    """
    task = 'regression' | 'classification'.
    * low-cardinality categoricals  -> one-hot
    * high-cardinality categoricals -> cross-fitted TargetEncoder (smoothed; handles unseen levels)
    * numerics                      -> median imputation (+ optional standardisation for linear models)
    """
    ohe, te, num = feature_lists(task, **kw)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    te_kind = "continuous" if task == "regression" else "multiclass"
    return ColumnTransformer(
        [
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), ohe),
            ("te", TargetEncoder(target_type=te_kind, smooth="auto", cv=5, random_state=cfg.RANDOM_STATE), te),
            ("num", Pipeline(num_steps), num),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------- #
# User profiles
# --------------------------------------------------------------------------- #
def build_user_profiles(master: pd.DataFrame) -> pd.DataFrame:
    """One row per user: volume, satisfaction, visit-mode mix, interest mix, destination mix."""
    g = master.groupby("UserId")
    prof = g.agg(n_visits=("Rating", "size"), n_attractions=("AttractionId", "nunique"),
                 avg_rating=("Rating", "mean"), first_year=("VisitYear", "min"), last_year=("VisitYear", "max"))
    for col, prefix, cats in [("VisitMode", "mode", MODES),
                              ("AttractionTypeGroup", "group", cfg.TYPE_GROUPS),
                              ("AttractionCity", "dest", ["Bali", "Malang", "Yogyakarta"])]:
        ct = pd.crosstab(master["UserId"], master[col]).reindex(columns=cats, fill_value=0)
        ct = ct.div(ct.sum(axis=1), axis=0)
        ct.columns = [f"{prefix}_{c}" for c in ct.columns]
        prof = prof.join(ct)
    geo = master.drop_duplicates("UserId").set_index("UserId")[["Continent", "Region", "Country", "City"]]
    return prof.join(geo)


if __name__ == "__main__":
    m = add_prior_history(load_master())
    print(m[["UserId", "VisitDate", "Rating", "prior_visits", "prior_mean_rating", "has_history"]].head(8))
    print("rows with history:", f"{m.has_history.mean():.1%}")
