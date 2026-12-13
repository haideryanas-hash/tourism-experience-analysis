"""
Inference engine used by the Streamlit app (no Streamlit imports -> easy to test).

Loads the cleaned data and the three trained artefacts and exposes:
    predict_mode()    visit-mode probabilities + decision for one traveller profile across attractions
    predict_rating()  expected rating for a traveller / attraction / trip type
    recommend()       hybrid attraction recommendations (new traveller or existing user)
    user_history()    a traveller's past visits and behavioural segment
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .features import PRIOR_SHARE_COLS
from .modeling_utils import DecisionWeightedClassifier  # noqa: F401  (needed to unpickle the classifier)
from .recommender import HybridRecommender  # noqa: F401  (needed to unpickle the recommender)

MODES = cfg.MODE_ORDER
MODE_TIPS = {
    "Business": "Short-stay leisure add-ons, flexible bookings, loyalty perks for corporate travellers.",
    "Couples": "Romantic packages, sunset / experience add-ons, premium dining and spa upsell.",
    "Family": "Family bundles, child pricing, family-friendly facilities, school-holiday campaigns.",
    "Friends": "Group discounts, activity and adventure combos, shareable social itineraries.",
    "Solo": "Flexible single-traveller offers, small-group tours, safety and community content.",
}


class TourismEngine:
    def __init__(self) -> None:
        self.master = pd.read_csv(cfg.MASTER_CSV, parse_dates=["VisitDate"])
        reg = joblib.load(cfg.MODELS_DIR / "rating_regressor.joblib")
        clf = joblib.load(cfg.MODELS_DIR / "visit_mode_classifier.joblib")
        self.reg_model, self.reg_features, self.reg_name = reg["model"], reg["features"], reg["name"]
        self.clf_model, self.clf_features, self.clf_name = clf["model"], clf["features"], clf["name"]
        self.attr_log_visits = reg["attraction_log_visits"]
        self.rec: HybridRecommender = joblib.load(cfg.MODELS_DIR / "recommender.joblib")
        seg = joblib.load(cfg.MODELS_DIR / "segmenter.joblib")
        self.segment_playbook = {seg["names"][k]: v for k, v in seg["playbook"].items()}
        self.segments = pd.read_csv(cfg.PROC_DIR / "user_segments.csv").set_index("UserId")

        m = self.master
        self.attractions = (m.drop_duplicates("AttractionId")
                             [["AttractionId", "Attraction", "AttractionType", "AttractionTypeGroup", "AttractionCity"]]
                             .sort_values("Attraction").reset_index(drop=True))
        self.users = m.drop_duplicates("UserId").set_index("UserId")[["Continent", "Region", "Country", "City"]]
        self.geo = m.drop_duplicates(["Continent", "Region", "Country"])[["Continent", "Region", "Country"]] \
                    .sort_values(["Continent", "Region", "Country"]).reset_index(drop=True)

    # ---- lookups -----------------------------------------------------------
    def region_of(self, country: str) -> tuple[str, str]:
        r = self.geo[self.geo["Country"] == country].iloc[0]
        return r["Continent"], r["Region"]

    def user_exists(self, user_id: int) -> bool:
        return user_id in self.users.index

    def user_history(self, user_id: int) -> pd.DataFrame:
        h = self.master[self.master["UserId"] == user_id].sort_values("VisitDate")
        return h[["VisitDate", "Attraction", "AttractionType", "VisitMode", "Rating"]]

    def history_features(self, user_id: int | None) -> dict:
        """Prior-visit features for a returning traveller (all their recorded visits are 'prior')."""
        base = {"prior_visits": 0, "prior_mean_rating": np.nan, "has_history": 0, **{c: np.nan for c in PRIOR_SHARE_COLS}}
        if user_id is None or not self.user_exists(user_id):
            return base
        h = self.master[self.master["UserId"] == user_id]
        base.update(prior_visits=len(h), prior_mean_rating=float(h["Rating"].mean()), has_history=1)
        for mo in MODES:
            base[f"prior_share_{mo}"] = float((h["VisitMode"] == mo).mean())
        return base

    def segment_of(self, user_id: int) -> str | None:
        return self.segments.loc[user_id, "SegmentName"] if user_id in self.segments.index else None

    # ---- feature frame -----------------------------------------------------
    def _frame(self, profile: dict, month: int, year: int, attraction_ids, mode: str | None, history: dict) -> pd.DataFrame:
        a = self.attractions.set_index("AttractionId").loc[list(attraction_ids)].reset_index()
        n = len(a)
        df = pd.DataFrame({
            "Continent": profile["Continent"], "Region": profile["Region"], "Country": profile["Country"],
            "AttractionType": a["AttractionType"].values, "AttractionCity": a["AttractionCity"].values,
            "AttractionId": a["AttractionId"].astype(int).values,
            "VisitMonth": int(month), "VisitYear": int(year), "VisitMode": mode,
            "attr_log_visits": [self.attr_log_visits[i] for i in a["AttractionId"]],
        }, index=range(n))
        for k, v in history.items():
            df[k] = v
        df.index = a["Attraction"].values
        return df

    # ---- predictions -------------------------------------------------------
    def predict_mode(self, profile: dict, month: int, year: int, attraction_ids, history: dict | None = None) -> pd.DataFrame:
        X = self._frame(profile, month, year, attraction_ids, None, history or self.history_features(None))
        X = X[self.clf_features]
        proba = self.clf_model.predict_proba(X)
        out = pd.DataFrame(proba, columns=MODES, index=X.index)
        out["Predicted"] = [MODES[i] for i in self.clf_model.predict(X)]
        return out

    def predict_rating(self, profile: dict, month: int, year: int, attraction_ids, mode: str,
                       history: dict | None = None) -> pd.Series:
        X = self._frame(profile, month, year, attraction_ids, mode, history or self.history_features(None))
        X = X[self.reg_features]
        return pd.Series(np.clip(self.reg_model.predict(X), 1, 5), index=X.index, name="PredictedRating")

    def rating_by_mode(self, profile: dict, month: int, year: int, attraction_id: int, history: dict | None = None) -> pd.Series:
        return pd.Series({m: float(self.predict_rating(profile, month, year, [attraction_id], m, history).iloc[0]) for m in MODES})

    # ---- recommendations ---------------------------------------------------
    def recommend(self, *, user_id: int | None = None, country: str | None = None, mode: str | None = None,
                  liked_groups=None, liked_types=None, pref_weight: float = 0.3, k: int = 5,
                  quality_weight: float | None = None) -> pd.DataFrame:
        if user_id is not None and self.user_exists(user_id):
            region = self.users.loc[user_id, "Region"]
        elif country:
            region = self.region_of(country)[1]
        else:
            region = None
        return self.rec.recommend(user_id=user_id, region=region, mode=mode, liked_types=liked_types,
                                  liked_groups=liked_groups, pref_weight=pref_weight, k=k, quality_weight=quality_weight)
