"""
Task 2 - Classification: predict the visit mode (Business / Couples / Family / Friends / Solo)
=============================================================================================

Because the work is CPU-heavy it is split in resumable stages (each < 5 min on one core):

    python -m src.train_classification --stage compare   # benchmark 6 models (CV + hold-out)
    python -m src.train_classification --stage tune      # tune LightGBM (log-loss) + learn decision weights
    python -m src.train_classification --stage final     # hold-out evaluation, diagnostics, save model
    python -m src.train_classification --stage ablate    # feature-group ablation
    python -m src.train_classification --stage all       # everything, in order

Class imbalance (Business = 1.1 % of visits) is handled with class weights; the model is selected
on MACRO-F1 so that small segments count as much as large ones. Accuracy is reported alongside.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import config as cfg
from .features import add_prior_history, feature_columns, load_master, make_preprocessor
from .modeling_utils import (DecisionWeightedClassifier, classification_metrics, grouped_permutation_importance,
                             optimise_class_weights, user_split)

warnings.filterwarnings("ignore")
SEED = cfg.RANDOM_STATE
CLASSES = cfg.MODE_ORDER
CLS2ID = {c: i for i, c in enumerate(CLASSES)}
STATE = cfg.METRICS_DIR / "_classification_state.json"
EXTRA_COLS = ["City", "Rating"]          # only used in ablations


# --------------------------------------------------------------------------- #
class BalancedXGB(BaseEstimator, ClassifierMixin):
    """XGBClassifier that applies 'balanced' sample weights inside fit (so it works in CV / search)."""

    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=5, min_child_weight=10,
                 colsample_bytree=0.8, reg_lambda=5):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_child_weight, self.colsample_bytree, self.reg_lambda = min_child_weight, colsample_bytree, reg_lambda

    def fit(self, X, y):
        self.m_ = XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
                                min_child_weight=self.min_child_weight, colsample_bytree=self.colsample_bytree,
                                reg_lambda=self.reg_lambda, subsample=0.8, tree_method="hist", n_jobs=1,
                                random_state=SEED, objective="multi:softprob")
        self.m_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(X)

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def lgbm(balanced=True, **kw):
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=SEED,
             class_weight="balanced" if balanced else None)
    p.update(kw)
    return LGBMClassifier(**p)


def build_models() -> dict:
    pre = lambda **kw: make_preprocessor("classification", **kw)
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (balanced)": Pipeline([("pre", pre(scale=True)),
                                                     ("m", LogisticRegression(class_weight="balanced", C=0.5, max_iter=400))]),
        "Random Forest (balanced)": Pipeline([("pre", pre()), ("m", RandomForestClassifier(
            n_estimators=120, min_samples_leaf=10, max_features=0.5, class_weight="balanced_subsample",
            n_jobs=1, random_state=SEED))]),
        "XGBoost (balanced)": Pipeline([("pre", pre()), ("m", BalancedXGB())]),
        "LightGBM (unweighted)": Pipeline([("pre", pre()), ("m", lgbm(balanced=False))]),
        "LightGBM (balanced)": Pipeline([("pre", pre()), ("m", lgbm(balanced=True))]),
    }


def cv_scores(model, X, y, groups, folds=cfg.CV_FOLDS) -> dict:
    r = cross_validate(model, X, y, groups=groups, cv=GroupKFold(folds),
                       scoring={"acc": "accuracy", "f1m": "f1_macro", "f1w": "f1_weighted"})
    return {"CV_Accuracy": r["test_acc"].mean(), "CV_F1_macro": r["test_f1m"].mean(),
            "CV_F1_macro_sd": r["test_f1m"].std(), "CV_F1_weighted": r["test_f1w"].mean()}


def test_scores(model, Xte, yte) -> dict:
    pred = model.predict(Xte)
    out = {f"Test_{k}": v for k, v in classification_metrics(yte, pred).items()}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(Xte)
        out["Test_AUC_ovr"] = roc_auc_score(yte, proba, multi_class="ovr", average="macro")
        out["Test_Top2_Accuracy"] = float((np.argsort(-proba, axis=1)[:, :2] == np.asarray(yte)[:, None]).any(axis=1).mean())
    else:
        out["Test_AUC_ovr"], out["Test_Top2_Accuracy"] = 0.5, np.nan
    return out


def load_data():
    df = add_prior_history(load_master())
    df["y"] = df["VisitMode"].map(CLS2ID)
    cols = feature_columns("classification") + [c for c in EXTRA_COLS if c not in feature_columns("classification")]
    tr, te = user_split(df)
    return df, cols, tr, te


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def stage_compare() -> None:
    df, cols, tr, te = load_data()
    Xtr, Xte, ytr, yte, gtr = df.iloc[tr][cols], df.iloc[te][cols], df.iloc[tr]["y"], df.iloc[te]["y"], df.iloc[tr]["UserId"]
    print(f"  train {len(tr):,} | test {len(te):,} | majority-class share in test: {(yte == yte.mode()[0]).mean():.3f}")
    rows = {}
    for name, model in build_models().items():
        t = time.time()
        row = cv_scores(model, Xtr, ytr, gtr)
        m = clone(model).fit(Xtr, ytr)
        row.update(test_scores(m, Xte, yte))
        rows[name] = row
        print(f"  {name:32s} CV F1m={row['CV_F1_macro']:.4f} acc={row['CV_Accuracy']:.4f} | test F1m={row['Test_F1_macro']:.4f} "
              f"acc={row['Test_Accuracy']:.4f} AUC={row['Test_AUC_ovr']:.3f} ({time.time()-t:.0f}s)")
    pd.DataFrame(rows).T.to_csv(cfg.METRICS_DIR / "classification_comparison.csv", index_label="Model")


def plot_comparison(res: pd.DataFrame, best: str) -> None:
    d = res.sort_values("Test_F1_macro")
    cols = ["#E4572E" if m == best else "#8A8F98" if "baseline" in m else "#1F6F8B" for m in d.index]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for a, col, title in zip(ax, ["Test_F1_macro", "Test_Accuracy"], ["Hold-out macro-F1 (selection metric)", "Hold-out accuracy"]):
        a.barh(d.index, d[col], color=cols)
        for i, v in enumerate(d[col]):
            a.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
        a.set_xlim(0, d[col].max() * 1.15); a.set_title(title)
    ax[1].set_yticklabels([])
    fig.suptitle("Visit-mode prediction - model comparison (orange = selected)", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig15_classification_comparison.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def plot_diagnostics(yte, pred, proba) -> pd.DataFrame:
    cm = confusion_matrix(yte, pred, labels=range(5), normalize="true")
    rep = pd.DataFrame(classification_report(yte, pred, target_names=CLASSES, output_dict=True, zero_division=0)).T
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    sns.heatmap(cm * 100, annot=True, fmt=".0f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0],
                cbar=False, linewidths=0.5)
    ax[0].set_title("Confusion matrix - % of each true class (recall on the diagonal)")
    ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Actual")
    r = rep.loc[CLASSES, ["precision", "recall", "f1-score"]]
    r.plot(kind="bar", ax=ax[1], color=["#1F6F8B", "#F2A541", "#E4572E"], width=0.8)
    ax[1].set_ylim(0, 1); ax[1].set_title("Per-class precision / recall / F1"); ax[1].tick_params(axis="x", rotation=0)
    ax[1].legend(frameon=False, ncol=3, loc="upper right")
    for c, n in zip(ax[1].containers, r.columns):
        ax[1].bar_label(c, fmt="%.2f", fontsize=7, padding=1)
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig16_classification_diagnostics.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    return rep


def stage_tune() -> None:
    """Stage 2a: tune LightGBM on log-loss, then learn the macro-F1 decision weights from OOF predictions."""
    df, cols, tr, te = load_data()
    Xtr, ytr, gtr = df.iloc[tr][cols], df.iloc[tr]["y"], df.iloc[tr]["UserId"]
    print("Tuning LightGBM on log-loss ...")
    space = {"m__n_estimators": [150, 250, 400], "m__learning_rate": [0.02, 0.03, 0.05],
             "m__num_leaves": [7, 15, 31], "m__min_child_samples": [50, 100, 200, 400],
             "m__colsample_bytree": [0.5, 0.7, 0.9], "m__reg_lambda": [0, 5, 20]}
    t = time.time()
    s = RandomizedSearchCV(build_models()["LightGBM (unweighted)"], space, n_iter=8, cv=GroupKFold(3),
                           scoring="neg_log_loss", random_state=SEED, n_jobs=1, refit=False)
    s.fit(Xtr, ytr, groups=gtr)
    params = {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()}
    print(f"  best CV log-loss {-s.best_score_:.4f} ({time.time()-t:.0f}s): {params}")

    tuned = Pipeline([("pre", make_preprocessor("classification")), ("m", lgbm(balanced=False, **params))])
    oof = cross_val_predict(tuned, Xtr, ytr, groups=gtr, cv=GroupKFold(cfg.CV_FOLDS), method="predict_proba")
    floor = float(ytr.value_counts(normalize=True).max())
    w = optimise_class_weights(oof, ytr, acc_floor=floor)
    print("  decision weights:", dict(zip(CLASSES, np.round(w, 2))), f"(accuracy floor {floor:.3f})")
    np.save(cfg.METRICS_DIR / "_oof_proba.npy", oof)
    json.dump({"params": params, "weights": w.tolist()}, open(STATE, "w"))


def stage_final() -> None:
    """Stage 2b: evaluate the tuned model + decision weights on the hold-out set, diagnostics, save."""
    df, cols, tr, te = load_data()
    Xtr, Xte, ytr, yte, gtr = df.iloc[tr][cols], df.iloc[te][cols], df.iloc[tr]["y"], df.iloc[te]["y"], df.iloc[tr]["UserId"]
    st = json.load(open(STATE)); params, w = st["params"], np.array(st["weights"])
    oof = np.load(cfg.METRICS_DIR / "_oof_proba.npy")
    res = pd.read_csv(cfg.METRICS_DIR / "classification_comparison.csv", index_col=0)
    res = res.drop(index=[i for i in res.index if "tuned" in i], errors="ignore")
    models = build_models()
    tuned = Pipeline([("pre", make_preprocessor("classification")), ("m", lgbm(balanced=False, **params))]).fit(Xtr, ytr)

    def oof_row(weights):
        m = classification_metrics(ytr, np.argmax(oof * weights, axis=1))
        return {"CV_Accuracy": m["Accuracy"], "CV_F1_macro": m["F1_macro"], "CV_F1_macro_sd": np.nan, "CV_F1_weighted": m["F1_weighted"]}

    row_u = oof_row(np.ones(5)); row_u.update(test_scores(tuned, Xte, yte))
    res.loc["LightGBM (tuned, unweighted)"] = pd.Series(row_u)
    wrapped = DecisionWeightedClassifier(tuned, w)
    wrapped.estimator_, wrapped.classes_ = tuned, tuned.classes_          # already fitted on the training split
    row_w = oof_row(w); row_w.update(test_scores(wrapped, Xte, yte))
    res.loc["LightGBM (tuned) + decision weights"] = pd.Series(row_w)

    best = res.drop(index=["Majority-class baseline"])["CV_F1_macro"].astype(float).idxmax()
    print(f"Selected (highest CV macro-F1): {best}")
    res.round(4).to_csv(cfg.METRICS_DIR / "classification_comparison.csv", index_label="Model")
    plot_comparison(res.astype(float), best)
    for n_, r_ in res.iloc[-2:].iterrows():
        print(f"  {n_:38s} test acc={r_['Test_Accuracy']:.4f} macroF1={r_['Test_F1_macro']:.4f} AUC={r_['Test_AUC_ovr']:.4f} top2={r_['Test_Top2_Accuracy']:.4f}")

    best_model = wrapped if best.endswith("decision weights") else tuned
    pred = best_model.predict(Xte)
    rep = plot_diagnostics(yte, pred, None)
    rep.round(4).to_csv(cfg.METRICS_DIR / "classification_per_class.csv", index_label="Class")
    imp = grouped_permutation_importance(best_model, Xte, yte, scoring="f1_macro", n_repeats=3)
    imp.to_csv(cfg.METRICS_DIR / "classification_importance.csv", index=False)

    final = DecisionWeightedClassifier(Pipeline([("pre", make_preprocessor("classification")), ("m", lgbm(balanced=False, **params))]), w)
    final.fit(df[cols], df["y"])
    joblib.dump({"model": final, "classes": CLASSES, "features": feature_columns("classification"), "name": best,
                 "weights": w.tolist()}, cfg.MODELS_DIR / "visit_mode_classifier.joblib")

    cm = confusion_matrix(yte, pred, labels=range(5), normalize="true")
    summary = {"selected_model": best, "best_params": params, "decision_weights": dict(zip(CLASSES, map(float, w))),
               "holdout": {k.replace("Test_", ""): float(v) for k, v in res.loc[best].items() if str(k).startswith("Test_")},
               "cv": {k: float(v) for k, v in res.loc[best].items() if str(k).startswith("CV_") and pd.notna(v)},
               "majority_accuracy": float(res.loc["Majority-class baseline", "Test_Accuracy"]),
               "per_class_recall": {c: float(cm[i, i]) for i, c in enumerate(CLASSES)},
               "per_class_f1": {c: float(rep.loc[c, "f1-score"]) for c in CLASSES},
               "per_class_precision": {c: float(rep.loc[c, "precision"]) for c in CLASSES},
               "top_features": imp.head(6).round(4).to_dict("records"),
               "n_train": int(len(tr)), "n_test": int(len(te))}
    json.dump(summary, open(cfg.METRICS_DIR / "classification_summary.json", "w"), indent=2)
    print("Saved model + metrics.")


def stage_ablate() -> None:
    df, cols, tr, te = load_data()
    Xtr, ytr, gtr = df.iloc[tr][cols], df.iloc[tr]["y"], df.iloc[tr]["UserId"]
    params = json.load(open(STATE))["params"] if STATE.exists() else {}
    variants = {
        "Final feature set": dict(),
        "+ Rating (known only after the visit)": dict(extra_num=["Rating"]),
        "+ City (target-encoded)": dict(extra_te=["City"]),
        "− Prior-visit history": dict(use_history=False),
        "− Traveller geography": dict(drop_cols=["Continent", "Region", "Country"]),
        "− Attraction attributes": dict(drop_cols=["AttractionType", "AttractionCity", "AttractionId", "attr_log_visits"]),
        "− Month & year": dict(drop_cols=["VisitMonth", "VisitYear"]),
    }
    out = {}
    for name, kw in variants.items():
        pipe = Pipeline([("pre", make_preprocessor("classification", **kw)), ("m", lgbm(balanced=True, **params))])
        out[name] = cv_scores(pipe, Xtr, ytr, gtr)
        print(f"  {name:40s} CV macro-F1={out[name]['CV_F1_macro']:.4f} acc={out[name]['CV_Accuracy']:.4f}")
    abl = pd.DataFrame(out).T
    abl.round(4).to_csv(cfg.METRICS_DIR / "classification_ablation.csv", index_label="Variant")

    imp = pd.read_csv(cfg.METRICS_DIR / "classification_importance.csv")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    d = imp.head(10).iloc[::-1]
    ax[0].barh(d["feature"], d["importance"], xerr=d["std"], color="#1F6F8B", capsize=2)
    ax[0].set_title("Permutation importance on hold-out (drop in macro-F1)")
    a = abl.sort_values("CV_F1_macro")
    ax[1].barh(a.index, a["CV_F1_macro"], color=["#E4572E" if v == "Final feature set" else "#8A8F98" for v in a.index])
    for i, v in enumerate(a["CV_F1_macro"]):
        ax[1].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax[1].set_xlim(0, a["CV_F1_macro"].max() * 1.15); ax[1].set_title("Feature-group ablation (5-fold grouped CV macro-F1)")
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig17_classification_importance.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compare", "tune", "final", "ablate", "all"], default="all")
    stage = ap.parse_args().stage
    for name, fn in [("compare", stage_compare), ("tune", stage_tune), ("final", stage_final), ("ablate", stage_ablate)]:
        if stage in (name, "all"):
            print(f"=== stage: {name} ===")
            fn()


if __name__ == "__main__":
    main()
