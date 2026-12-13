"""
Shared modelling helpers: user-grouped splitting, metrics, a group-mean benchmark and
permutation-importance plotting. Used by the regression and classification trainers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit

from . import config as cfg


def user_split(df: pd.DataFrame, test_size: float = cfg.TEST_SIZE, seed: int = cfg.RANDOM_STATE):
    """Hold out whole USERS (not rows) so a traveller never appears in both train and test."""
    tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(df, groups=df["UserId"]))
    return tr, te


def regression_metrics(y, p) -> dict:
    p = np.clip(p, 1, 5)
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": mean_absolute_error(y, p), "Within1Star": float((np.abs(y - p) <= 1).mean())}


def classification_metrics(y, pred) -> dict:
    return {"Accuracy": accuracy_score(y, pred),
            "Precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "Recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "F1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "F1_weighted": f1_score(y, pred, average="weighted", zero_division=0)}


class GroupMeanRegressor(BaseEstimator, RegressorMixin):
    """Benchmark: predict the training mean rating of the visited attraction (unseen -> global mean)."""

    def __init__(self, col: str = "AttractionId"):
        self.col = col

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.global_ = float(y.mean())
        self.means_ = y.groupby(X[self.col]).mean().to_dict()
        return self

    def predict(self, X):
        return X[self.col].map(self.means_).fillna(self.global_).to_numpy()


def grouped_permutation_importance(pipe, X, y, scoring, n_repeats: int = 5, seed: int = cfg.RANDOM_STATE) -> pd.DataFrame:
    """Permutation importance on the RAW columns (so one-hot/target-encoded features are not split up)."""
    r = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats, random_state=seed, n_jobs=1)
    out = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Decision-rule optimisation for imbalanced multi-class problems
# --------------------------------------------------------------------------- #
class DecisionWeightedClassifier(BaseEstimator, ClassifierMixin):
    """
    Wraps a probabilistic classifier. ``predict_proba`` returns the underlying (well-calibrated,
    unweighted) probabilities; ``predict`` returns argmax(probability x class_weight), where the
    weights were tuned for macro-F1. This separates *probability quality* from the *decision rule*.
    """

    def __init__(self, estimator, weights):
        self.estimator = estimator
        self.weights = weights

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return np.argmax(self.predict_proba(X) * np.asarray(self.weights), axis=1)


def optimise_class_weights(proba: np.ndarray, y, acc_floor: float = 0.0, rounds: int = 4) -> np.ndarray:
    """
    Coordinate ascent on multiplicative class weights to maximise macro-F1 of argmax(proba * w),
    subject to accuracy >= ``acc_floor`` (so the tuned rule can never be worse than always
    predicting the majority class).
    """
    y = np.asarray(y)
    k = proba.shape[1]
    w = np.ones(k)
    grid = np.exp(np.linspace(np.log(0.3), np.log(40), 41))

    def score(weights):
        pred = np.argmax(proba * weights, axis=1)
        if accuracy_score(y, pred) < acc_floor:
            return -1.0
        return f1_score(y, pred, average="macro", zero_division=0)

    best = score(w)
    for _ in range(rounds):
        for c in range(k):
            for g in grid:
                trial = w.copy(); trial[c] = g
                sc = score(trial)
                if sc > best + 1e-6:
                    best, w = sc, trial
    return w / w.max()
