"""
Task 1 - Regression: predict the rating (1-5) a traveller will give an attraction
==================================================================================

Pipeline
--------
1. Leak-free features (see features.py), user-grouped 80/20 hold-out split.
2. Compare benchmarks + 4 model families with 5-fold user-grouped cross-validation
   and on the untouched hold-out set.
3. Tune the two boosted-tree models with randomised search.
4. Feature-group ablation + permutation importance (what actually drives the rating?).
5. Refit the winner on ALL data and save it for the Streamlit app.

Run:  python -m src.train_regression
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from . import config as cfg
from .features import add_prior_history, feature_columns, load_master, make_preprocessor
from .modeling_utils import (GroupMeanRegressor, grouped_permutation_importance, regression_metrics, user_split)

warnings.filterwarnings("ignore")
SEED = cfg.RANDOM_STATE
COLORS = {"base": "#8A8F98", "model": "#1F6F8B", "best": "#E4572E"}


def lgbm(**kw):
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=SEED)
    p.update(kw)
    return LGBMRegressor(**p)


def xgb(**kw):
    p = dict(n_estimators=300, learning_rate=0.04, max_depth=5, min_child_weight=10, subsample=0.8,
             colsample_bytree=0.8, tree_method="hist", n_jobs=1, random_state=SEED)
    p.update(kw)
    return XGBRegressor(**p)


def build_models() -> dict:
    pre = lambda **kw: make_preprocessor("regression", **kw)
    return {
        "Mean baseline": DummyRegressor(),
        "Attraction-mean baseline": GroupMeanRegressor(),
        "Ridge regression": Pipeline([("pre", pre(scale=True)), ("m", Ridge(alpha=10))]),
        "Random Forest": Pipeline([("pre", pre()), ("m", RandomForestRegressor(
            n_estimators=150, min_samples_leaf=10, max_features=0.5, n_jobs=1, random_state=SEED))]),
        "XGBoost": Pipeline([("pre", pre()), ("m", xgb())]),
        "LightGBM": Pipeline([("pre", pre()), ("m", lgbm())]),
    }


def cv_scores(model, X, y, groups, folds=cfg.CV_FOLDS) -> dict:
    r = cross_validate(model, X, y, groups=groups, cv=GroupKFold(folds),
                       scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"})
    return {"CV_R2": r["test_r2"].mean(), "CV_R2_sd": r["test_r2"].std(),
            "CV_RMSE": -r["test_rmse"].mean(), "CV_RMSE_sd": r["test_rmse"].std(), "CV_MAE": -r["test_mae"].mean()}


def tune(name, pipe, space, X, y, groups, n_iter=18):
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=GroupKFold(3), scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1, refit=True)
    t = time.time()
    search.fit(X, y, groups=groups)
    print(f"  tuned {name}: CV RMSE {-search.best_score_:.4f} ({time.time()-t:.0f}s) {search.best_params_}")
    return search.best_estimator_, {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v)
                                    for k, v in search.best_params_.items()}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_comparison(res: pd.DataFrame, best: str) -> None:
    d = res.sort_values("Test_RMSE", ascending=False)
    cols = [COLORS["best"] if m == best else COLORS["base"] if "baseline" in m else COLORS["model"] for m in d.index]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].barh(d.index, d["Test_RMSE"], color=cols)
    for i, v in enumerate(d["Test_RMSE"]):
        ax[0].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax[0].set_xlim(d["Test_RMSE"].min() * 0.9, d["Test_RMSE"].max() * 1.03); ax[0].set_title("Hold-out RMSE (lower is better)")
    ax[1].barh(d.index, d["Test_R2"], color=cols)
    for i, v in enumerate(d["Test_R2"]):
        ax[1].text(max(v, 0) + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax[1].set_title("Hold-out R² (higher is better)"); ax[1].set_yticklabels([])
    fig.suptitle("Rating prediction - model comparison (orange = selected model)", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig12_regression_comparison.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def plot_diagnostics(y, p, Xte: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    df = pd.DataFrame({"actual": y.values, "pred": np.clip(p, 1, 5)})
    sns.boxplot(data=df, x="actual", y="pred", color="#9CC5D6", ax=ax[0], fliersize=1, linewidth=0.9)
    ax[0].plot([-0.5, 4.5], [1, 5], "k--", lw=1)
    ax[0].set_title("Predicted vs actual rating"); ax[0].set_xlabel("Actual rating"); ax[0].set_ylabel("Predicted rating")
    g = pd.DataFrame({"att": Xte["AttractionId"].values, "actual": y.values, "pred": p}).groupby("att").agg(
        a=("actual", "mean"), p=("pred", "mean"), n=("actual", "size"))
    ax[1].scatter(g["a"], g["p"], s=np.sqrt(g["n"]) * 6, color="#1F6F8B", alpha=0.75)
    lo, hi = g[["a", "p"]].min().min() - 0.1, g[["a", "p"]].max().max() + 0.1
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=1); ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
    ax[1].set_title("Attraction-level calibration (bubble = visits)"); ax[1].set_xlabel("Actual mean rating"); ax[1].set_ylabel("Predicted mean rating")
    res = y.values - p
    ax[2].hist(res, bins=40, color="#E4572E", alpha=0.85)
    ax[2].axvline(0, color="k", lw=1); ax[2].set_title(f"Residuals (mean {res.mean():+.3f}, sd {res.std():.2f})"); ax[2].set_xlabel("Actual − predicted")
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig13_regression_diagnostics.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def plot_importance(imp: pd.DataFrame, abl: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    d = imp.head(10).iloc[::-1]
    ax[0].barh(d["feature"], d["importance"], xerr=d["std"], color="#1F6F8B", capsize=2)
    ax[0].set_title("Permutation importance on hold-out (drop in R²)"); ax[0].set_xlabel("Decrease in R² when the feature is shuffled")
    a = abl.sort_values("CV_R2")
    cols = ["#E4572E" if v == "Final feature set" else "#8A8F98" for v in a.index]
    ax[1].barh(a.index, a["CV_R2"], color=cols)
    for i, v in enumerate(a["CV_R2"]):
        ax[1].text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9)
    ax[1].set_xlim(0, a["CV_R2"].max() * 1.15); ax[1].set_title("Feature-group ablation (5-fold grouped CV R²)")
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig14_regression_importance.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> dict:
    t0 = time.time()
    print("Regression: loading data & features ...")
    df = add_prior_history(load_master())
    cols = feature_columns("regression", extra_te=["City"])          # superset (City used only in ablation)
    tr, te = user_split(df)
    Xtr, Xte = df.iloc[tr][cols], df.iloc[te][cols]
    ytr, yte = df.iloc[tr]["Rating"], df.iloc[te]["Rating"]
    gtr = df.iloc[tr]["UserId"]
    print(f"  train {len(tr):,} rows / {gtr.nunique():,} users | test {len(te):,} rows / {df.iloc[te].UserId.nunique():,} users")

    # ---- 1. compare models -------------------------------------------------
    print("Comparing models (5-fold user-grouped CV + hold-out) ...")
    rows, fitted = {}, {}
    for name, model in build_models().items():
        t = time.time()
        row = cv_scores(model, Xtr, ytr, gtr)
        m = clone(model).fit(Xtr, ytr)
        row.update({f"Test_{k}": v for k, v in regression_metrics(yte, m.predict(Xte)).items()})
        rows[name], fitted[name] = row, m
        print(f"  {name:26s} CV R²={row['CV_R2']:.4f} RMSE={row['CV_RMSE']:.4f} | test R²={row['Test_R2']:.4f} RMSE={row['Test_RMSE']:.4f} ({time.time()-t:.0f}s)")

    # ---- 2. tune boosted trees --------------------------------------------
    print("Tuning ...")
    lgb_space = {"m__n_estimators": [200, 300, 500, 700], "m__learning_rate": [0.01, 0.02, 0.03, 0.05],
                 "m__num_leaves": [7, 15, 31, 63], "m__min_child_samples": [20, 50, 100, 200],
                 "m__colsample_bytree": [0.5, 0.7, 0.9], "m__reg_lambda": [0, 1, 5, 20]}
    xgb_space = {"m__n_estimators": [200, 300, 500], "m__learning_rate": [0.01, 0.02, 0.04, 0.06],
                 "m__max_depth": [3, 4, 5, 6], "m__min_child_weight": [5, 10, 20, 50],
                 "m__colsample_bytree": [0.5, 0.7, 0.9], "m__reg_lambda": [1, 5, 20]}
    best_params = {}
    for name, base, space in [("LightGBM (tuned)", build_models()["LightGBM"], lgb_space),
                              ("XGBoost (tuned)", build_models()["XGBoost"], xgb_space)]:
        est, params = tune(name, base, space, Xtr, ytr, gtr)
        row = cv_scores(est, Xtr, ytr, gtr)
        row.update({f"Test_{k}": v for k, v in regression_metrics(yte, est.predict(Xte)).items()})
        rows[name], fitted[name], best_params[name] = row, est, params
        print(f"  {name:26s} CV R²={row['CV_R2']:.4f} RMSE={row['CV_RMSE']:.4f} | test R²={row['Test_R2']:.4f} RMSE={row['Test_RMSE']:.4f}")

    res = pd.DataFrame(rows).T
    best = res.drop(index=["Mean baseline", "Attraction-mean baseline"])["CV_RMSE"].astype(float).idxmin()
    print(f"Selected model (lowest CV RMSE): {best}")
    res.round(4).to_csv(cfg.METRICS_DIR / "regression_comparison.csv", index_label="Model")
    plot_comparison(res.astype(float), best)

    # ---- 3. diagnostics, importance, ablation -----------------------------
    best_model = fitted[best]
    pred = np.clip(best_model.predict(Xte), 1, 5)
    plot_diagnostics(yte, pred, Xte)
    imp = grouped_permutation_importance(best_model, Xte, yte, scoring="r2")
    imp.to_csv(cfg.METRICS_DIR / "regression_importance.csv", index=False)

    print("Ablation ...")
    variants = {
        "Final feature set": dict(),
        "+ City (target-encoded)": dict(extra_te=["City"]),
        "− Prior-visit history": dict(use_history=False),
        "− Traveller geography": dict(drop_cols=["Continent", "Region", "Country"]),
        "− Attraction attributes": dict(drop_cols=["AttractionType", "AttractionCity", "AttractionId", "attr_log_visits"]),
        "− Visit context (mode/month/year)": dict(drop_cols=["VisitMode", "VisitMonth", "VisitYear"]),
    }
    abl = {}
    for name, kw in variants.items():
        pipe = Pipeline([("pre", make_preprocessor("regression", **kw)), ("m", lgbm())])
        abl[name] = cv_scores(pipe, Xtr, ytr, gtr)
        print(f"  {name:36s} CV R²={abl[name]['CV_R2']:.4f}")
    abl = pd.DataFrame(abl).T
    abl.round(4).to_csv(cfg.METRICS_DIR / "regression_ablation.csv", index_label="Variant")
    plot_importance(imp, abl)

    # ---- 4. refit on ALL data & save -------------------------------------
    final = clone(best_model).fit(df[cols], df["Rating"])
    attr_pop = df.groupby("AttractionId")["attr_log_visits"].first().to_dict()
    joblib.dump({"model": final, "features": feature_columns("regression"), "name": best,
                 "attraction_log_visits": attr_pop, "train_rows": len(df)}, cfg.MODELS_DIR / "rating_regressor.joblib")

    summary = {"selected_model": best, "best_params": best_params.get(best, {}),
               "holdout": {k.replace("Test_", ""): float(v) for k, v in res.loc[best].items() if k.startswith("Test_")},
               "cv": {k: float(v) for k, v in res.loc[best].items() if k.startswith("CV_")},
               "baseline_rmse": float(res.loc["Mean baseline", "Test_RMSE"]),
               "attraction_mean_rmse": float(res.loc["Attraction-mean baseline", "Test_RMSE"]),
               "attraction_mean_r2": float(res.loc["Attraction-mean baseline", "Test_R2"]),
               "top_features": imp.head(6).round(4).to_dict("records"),
               "n_train": int(len(tr)), "n_test": int(len(te))}
    with open(cfg.METRICS_DIR / "regression_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {time.time()-t0:.0f}s. Saved model + metrics.")
    return summary


if __name__ == "__main__":
    main()
