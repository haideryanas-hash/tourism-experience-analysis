"""
Task 3 - Personalised attraction recommendations
================================================

A hybrid recommender with five signal components, each scored for every attraction:

    context  - Naive-Bayes "popularity in my situation": P(item) x lift(origin region) x lift(trip type),
               estimated from *satisfied* visits (rating >= 4) with additive smoothing
    quality  - Bayesian-averaged rating (stops us pushing popular-but-disappointing places)
    knn      - item-based collaborative filtering (cosine on co-liked matrix)
    svd      - latent-factor collaborative filtering (rank-k SVD of the liked matrix, sigma^2-weighted)
    content  - cosine similarity between the user's liked attractions and each candidate
               (attraction type, interest group, destination)

Two regimes, because most travellers (72 %) have only ONE recorded visit:
    warm users   - have history  -> context + quality + knn + svd + content (weights tuned)
    cold-start   - new traveller -> context + quality (+ optional stated-interest boost in the app)

Evaluation (everything leakage-free)
    * warm  : temporal leave-one-out; the user's latest liked attraction is hidden and the model must
              rank it among all attractions the user has not seen.
    * cold  : user-grouped split; only origin region + trip type are known.
    * rating: leave-one-pair-out RMSE / MAE for CF rating predictors.
    Ranking metrics: HitRate@K (= Recall@K), Precision@K, MAP@K, NDCG@K, MRR and catalogue coverage.

Run:  python -m src.recommender
"""
from __future__ import annotations

import itertools
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import TruncatedSVD

from . import config as cfg
from .features import load_master
from .modeling_utils import user_split

warnings.filterwarnings("ignore")
POS = 4.0                                    # rating >= 4 counts as "liked"
COMPONENTS = ["context", "quality", "knn", "svd", "content"]
EXPLAIN = {
    "context": "Popular with travellers like you",
    "quality": "Consistently highly rated",
    "knn": "Liked by travellers who enjoyed your past visits",
    "svd": "Matches your travel taste profile",
    "content": "Similar to attractions you liked",
    "pref": "Matches the interests you selected",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def minmax_rows(S: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    """Row-wise min-max to [0,1], computed over ``allowed`` columns only."""
    S = np.asarray(S, dtype=float)
    a = np.ones_like(S, dtype=bool) if allowed is None else allowed
    lo = np.where(a, S, np.inf).min(axis=1, keepdims=True)
    hi = np.where(a, S, -np.inf).max(axis=1, keepdims=True)
    rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return np.where(a, (S - lo) / rng, 0.0)


def rank_metrics(scores: np.ndarray, target: np.ndarray, ks=(1, 3, 5, 10), item_quality=None) -> dict:
    """Metrics for ONE relevant item per query. Seen items must already be -inf in ``scores``."""
    n = len(scores)
    t = scores[np.arange(n), target]
    greater = (scores > t[:, None]).sum(1)
    equal = (scores == t[:, None]).sum(1) - 1
    rank = 1 + greater + equal / 2.0                      # average rank for ties
    out = {"MRR": float(np.mean(1.0 / rank))}
    for k in ks:
        hit = rank <= k
        out[f"HitRate@{k}"] = float(hit.mean())
        out[f"Precision@{k}"] = float(hit.mean() / k)
        out[f"MAP@{k}"] = float(np.where(hit, 1.0 / rank, 0).mean())
        out[f"NDCG@{k}"] = float(np.where(hit, 1.0 / np.log2(rank + 1), 0).mean())
    top5 = np.argsort(-scores, axis=1)[:, :5]
    out["Coverage@5"] = float(len(np.unique(top5)) / scores.shape[1])
    if item_quality is not None:
        out["AvgRating@5"] = float(np.asarray(item_quality)[top5].mean())
    return out


def simplex_grid(n: int, step: float = 0.25):
    steps = int(round(1 / step))
    for combo in itertools.product(range(steps + 1), repeat=n):
        if sum(combo) == steps:
            yield np.array(combo) * step


# --------------------------------------------------------------------------- #
# the recommender
# --------------------------------------------------------------------------- #
class HybridRecommender:
    def __init__(self, svd_k: int = 6, alpha: float = 30.0, m_quality: float = 50.0):
        self.svd_k, self.alpha, self.m_quality = svd_k, alpha, m_quality
        self.warm_weights = dict(context=0.25, quality=0.25, knn=0.25, svd=0.0, content=0.25)
        self.cold_weights = dict(context=0.8, quality=0.2)

    # ---- fitting -----------------------------------------------------------
    def fit(self, tx: pd.DataFrame) -> "HybridRecommender":
        tx = tx.copy()
        meta = (tx.drop_duplicates("AttractionId").set_index("AttractionId")
                  [["Attraction", "AttractionType", "AttractionTypeGroup", "AttractionCity"]].sort_index())
        self.items = meta.index.to_numpy()
        self.meta = meta
        self.n_items = len(meta)
        self.item_idx = {a: i for i, a in enumerate(self.items)}

        pairs = tx.groupby(["UserId", "AttractionId"])["Rating"].mean().unstack().reindex(columns=self.items)
        self.user_ids = pairs.index.to_numpy()
        self.user_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.R = pairs.to_numpy(dtype=float)                                   # users x items, NaN = unseen
        self.P = (np.nan_to_num(self.R, nan=0.0) >= POS).astype(float)         # liked matrix

        # quality prior (Bayesian average over ALL visits)
        g = tx.groupby("AttractionId")["Rating"].agg(["mean", "size"]).reindex(self.items)
        glob = tx["Rating"].mean()
        self.visits = g["size"].to_numpy()
        self.avg_rating = g["mean"].to_numpy()
        self.quality = (g["size"] * g["mean"] + self.m_quality * glob) / (g["size"] + self.m_quality)
        self.quality = self.quality.to_numpy()

        # item-kNN similarity on the liked matrix (cosine), zero diagonal
        G = self.P.T @ self.P
        nrm = np.sqrt(np.diag(G)); nrm[nrm == 0] = 1
        self.sim = G / np.outer(nrm, nrm)
        np.fill_diagonal(self.sim, 0)

        # PureSVD on the liked matrix
        k = min(self.svd_k, self.n_items - 1)
        svd = TruncatedSVD(k, random_state=cfg.RANDOM_STATE).fit(self.P)
        self.V = svd.components_                                                          # k x items
        # sigma^2-weighted reconstruction = rank-k approximation of the item co-occurrence matrix
        # (keeps the popularity signal that an unweighted projection throws away)
        self.svd_sim = (self.V.T * svd.singular_values_ ** 2) @ self.V

        # content features: attraction type (+ interest group, destination), L2-normalised
        F = pd.concat([pd.get_dummies(meta["AttractionType"]), pd.get_dummies(meta["AttractionTypeGroup"]) * 0.5,
                       pd.get_dummies(meta["AttractionCity"]) * 0.5], axis=1).astype(float)
        F = F.to_numpy()
        self.F = F / np.linalg.norm(F, axis=1, keepdims=True)
        self.type_of_item = meta["AttractionType"].to_numpy()
        self.group_of_item = meta["AttractionTypeGroup"].to_numpy()

        # context statistics from satisfied visits (Naive-Bayes lifts, additive smoothing)
        pos = tx[tx["Rating"] >= POS]
        n_i = pos.groupby("AttractionId").size().reindex(self.items).fillna(0).to_numpy()
        self.log_prior = np.log((n_i + 1) / (n_i + 1).sum())
        self.regions, self.modes = sorted(tx["Region"].unique()), cfg.MODE_ORDER
        self.L_region = self._log_lifts(pos, "Region", self.regions, n_i)
        self.L_mode = self._log_lifts(pos, "VisitMode", self.modes, n_i)
        return self

    def _log_lifts(self, pos: pd.DataFrame, col: str, levels: list, n_i: np.ndarray) -> pd.DataFrame:
        ct = pd.crosstab(pos["AttractionId"], pos[col]).reindex(index=self.items, columns=levels, fill_value=0).to_numpy(float)
        prior = ct.sum(0) / ct.sum()                                          # P(level)
        cond = (ct + self.alpha * prior) / (n_i[:, None] + self.alpha)       # smoothed P(level | item)
        return pd.DataFrame(np.log(cond / prior).T, index=levels, columns=self.items)   # levels x items

    # ---- scoring -----------------------------------------------------------
    def components(self, Phist: np.ndarray, regions=None, modes=None) -> dict:
        """Raw component scores (n_queries x n_items)."""
        n = len(Phist)
        ctx = np.tile(self.log_prior, (n, 1))
        if regions is not None:
            ctx = ctx + np.vstack([self.L_region.loc[r].to_numpy() if r in self.L_region.index else np.zeros(self.n_items)
                                   for r in regions])
        if modes is not None:
            ctx = ctx + np.vstack([self.L_mode.loc[m].to_numpy() if m in self.L_mode.index else np.zeros(self.n_items)
                                   for m in modes])
        prof = Phist @ self.F
        pn = np.linalg.norm(prof, axis=1, keepdims=True); pn[pn == 0] = 1
        return {"context": ctx,
                "quality": np.tile(self.quality, (n, 1)),
                "knn": Phist @ self.sim,
                "svd": Phist @ self.svd_sim,
                "content": (prof / pn) @ self.F.T}

    def blend(self, comp: dict, seen: np.ndarray, weights: dict, extra: dict | None = None) -> tuple[np.ndarray, dict]:
        allowed = ~seen
        parts = {c: weights.get(c, 0.0) * minmax_rows(comp[c], allowed) for c in comp if weights.get(c, 0.0) > 0}
        for c, (w, vec) in (extra or {}).items():
            parts[c] = w * minmax_rows(vec, allowed)
        total = sum(parts.values()) if parts else np.zeros_like(seen, dtype=float)
        total = np.where(seen, -np.inf, total)
        return total, parts

    # ---- public API for the app -------------------------------------------
    def weights_for(self, warm: bool, quality: float | None = None) -> dict:
        """Tuned weights, optionally re-balanced so that ``quality`` is the share given to the rating prior."""
        base = dict(self.warm_weights if warm else self.cold_weights)
        if quality is None:
            return base
        rest = {c: v for c, v in base.items() if c != "quality"}
        tot = sum(rest.values()) or 1.0
        out = {c: v / tot * (1 - quality) for c, v in rest.items()}
        out["quality"] = quality
        return out

    def recommend(self, user_id=None, region=None, mode=None, liked_types=None, liked_groups=None,
                  pref_weight: float = 0.3, k: int = 5, exclude_seen: bool = True,
                  quality_weight: float | None = None) -> pd.DataFrame:
        warm = user_id is not None and user_id in self.user_idx
        if warm:
            u = self.user_idx[user_id]
            Phist = self.P[u:u + 1]
            seen = (~np.isnan(self.R[u:u + 1])) if exclude_seen else np.zeros((1, self.n_items), bool)
            weights = self.weights_for(True, quality_weight)
        else:
            Phist = np.zeros((1, self.n_items))
            seen = np.zeros((1, self.n_items), bool)
            weights = self.weights_for(False, quality_weight)
        comp = self.components(Phist, [region] if region else None, [mode] if mode else None)
        extra = {}
        if liked_types or liked_groups:
            pref = np.array([[1.0 if t in (liked_types or []) else 0.5 if g in (liked_groups or []) else 0.0
                              for t, g in zip(self.type_of_item, self.group_of_item)]])
            extra["pref"] = (pref_weight, pref)
        total, parts = self.blend(comp, seen, weights, extra)
        order = np.argsort(-total[0])[:k]
        rows = []
        for i in order:
            if not np.isfinite(total[0, i]):
                continue
            contrib = {c: float(v[0, i]) for c, v in parts.items()}
            top = max(contrib, key=contrib.get) if contrib else "quality"
            rows.append({"AttractionId": int(self.items[i]), "Attraction": self.meta.iloc[i]["Attraction"],
                         "Type": self.meta.iloc[i]["AttractionType"], "Destination": self.meta.iloc[i]["AttractionCity"],
                         "AvgRating": round(float(self.avg_rating[i]), 2), "Visits": int(self.visits[i]),
                         "Score": float(total[0, i] / max(sum(weights.get(c, 0) for c in comp) + (extra["pref"][0] if extra else 0), 1e-9)),
                         "Why": EXPLAIN[top], "Contributions": contrib})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Evaluation: warm users (temporal leave-one-out)
# --------------------------------------------------------------------------- #
def prepare_tx(m: pd.DataFrame) -> pd.DataFrame:
    tx = m.copy()
    tx["t"] = tx["VisitYear"] * 12 + tx["VisitMonth"]
    return tx


def warm_holdout(tx: pd.DataFrame) -> pd.DataFrame:
    pairs = tx.groupby(["UserId", "AttractionId"]).agg(r=("Rating", "mean"), t=("t", "max"), tid=("TransactionId", "max")).reset_index()
    pairs = pairs[pairs.groupby("UserId")["AttractionId"].transform("nunique") >= 2].sort_values(["UserId", "t", "tid"])
    last = pairs.groupby("UserId").tail(1)
    return last[last["r"] >= POS][["UserId", "AttractionId"]].reset_index(drop=True)


def evaluate_warm(tx: pd.DataFrame, seed: int = cfg.RANDOM_STATE):
    held = warm_holdout(tx)
    key = pd.MultiIndex.from_frame(tx[["UserId", "AttractionId"]])
    train_tx = tx[~key.isin(pd.MultiIndex.from_frame(held))]
    rec = HybridRecommender().fit(train_tx)
    user_region = tx.drop_duplicates("UserId").set_index("UserId")["Region"]

    rng = np.random.RandomState(seed)
    is_val = rng.rand(len(held)) < 0.30
    u_idx = held["UserId"].map(rec.user_idx).to_numpy()
    target = held["AttractionId"].map(rec.item_idx).to_numpy()
    Phist = rec.P[u_idx]
    seen = ~np.isnan(rec.R[u_idx])
    comp = rec.components(Phist, regions=held["UserId"].map(user_region).tolist())
    print(f"  warm users evaluated: {len(held):,} (validation {is_val.sum():,} / test {(~is_val).sum():,})")

    def score_with(weights, subset):
        total, _ = rec.blend({c: v[subset] for c, v in comp.items()}, seen[subset], weights)
        return total

    # tune hybrid weights on validation users; quality weight chosen by the guardrail rule
    others = ["context", "knn", "svd", "content"]
    trade, cands = [], {}
    for qw in [0.0, 0.1, 0.2, 0.3]:
        best, best_w, best_m = -1, None, None
        for w in simplex_grid(4, 0.25):
            wd = dict(zip(others, w * (1 - qw))); wd["quality"] = qw
            m = rank_metrics(score_with(wd, is_val), target[is_val], item_quality=rec.avg_rating)
            if m["NDCG@5"] > best:
                best, best_w, best_m = m["NDCG@5"], wd, m
        cands[qw] = (best, best_w)
        trade.append({"QualityWeight": qw, "NDCG@5_val": best, "HitRate@5_val": best_m["HitRate@5"], "AvgRating@5": best_m["AvgRating@5"]})
    top = max(v[0] for v in cands.values())
    qw_star = max(q for q, v in cands.items() if v[0] >= 0.98 * top)
    best_w = cands[qw_star][1]
    pd.DataFrame(trade).round(4).to_csv(cfg.METRICS_DIR / "recommender_quality_tradeoff_warm.csv", index=False)
    print("  warm weights:", {k: round(float(v), 2) for k, v in best_w.items()}, f"(quality guardrail -> {qw_star})")

    te = ~is_val
    rm = lambda sc: rank_metrics(sc, target[te], item_quality=rec.avg_rating)
    rows = {}
    rows["Random"] = rm(np.where(seen[te], -np.inf, rng.rand(te.sum(), rec.n_items)))
    rows["Popularity (global)"] = rm(np.where(seen[te], -np.inf, np.tile(rec.log_prior, (te.sum(), 1))))
    rows["Quality prior (Bayesian rating)"] = rm(score_with(dict(quality=1.0), te))
    rows["Context popularity (origin region)"] = rm(score_with(dict(context=1.0), te))
    rows["Item-kNN CF"] = rm(score_with(dict(knn=1.0), te))
    rows["SVD CF"] = rm(score_with(dict(svd=1.0), te))
    rows["Content-based"] = rm(score_with(dict(content=1.0), te))
    rows["Hybrid (tuned, quality guardrail)"] = rm(score_with(best_w, te))
    return pd.DataFrame(rows).T, best_w


# --------------------------------------------------------------------------- #
# Evaluation: cold-start travellers (only origin region + trip type are known)
# --------------------------------------------------------------------------- #
def evaluate_cold(tx: pd.DataFrame, seed: int = cfg.RANDOM_STATE):
    tr, te = user_split(tx)
    tr_tx, te_tx = tx.iloc[tr], tx.iloc[te]
    users = tr_tx["UserId"].unique()
    rng = np.random.RandomState(seed)
    val_users = set(rng.choice(users, int(0.25 * len(users)), replace=False))
    fit_tx = tr_tx[~tr_tx["UserId"].isin(val_users)]
    val_tx = tr_tx[tr_tx["UserId"].isin(val_users)]

    def queries(df):
        q = df[df["Rating"] >= POS]
        return q["Region"].tolist(), q["VisitMode"].tolist(), q["AttractionId"].to_numpy()

    def scores(rec, regions, modes, mix):
        n = len(regions)
        comp = rec.components(np.zeros((n, rec.n_items)), regions, modes)
        tot, _ = rec.blend(comp, np.zeros((n, rec.n_items), bool), mix)
        return tot

    rec_fit = HybridRecommender().fit(fit_tx)
    vr, vm, vt = queries(val_tx)
    vt = np.array([rec_fit.item_idx[a] for a in vt])
    trade = []
    for wq in np.arange(0, 0.61, 0.1):
        m = rank_metrics(scores(rec_fit, vr, vm, dict(context=1.0 - wq, quality=wq)), vt, item_quality=rec_fit.avg_rating)
        trade.append({"QualityWeight": round(float(wq), 1), "NDCG@5_val": m["NDCG@5"], "HitRate@5_val": m["HitRate@5"], "AvgRating@5": m["AvgRating@5"]})
    tdf = pd.DataFrame(trade)
    top = tdf["NDCG@5_val"].max()
    best_w = float(tdf[tdf["NDCG@5_val"] >= 0.98 * top]["QualityWeight"].max())
    tdf.round(4).to_csv(cfg.METRICS_DIR / "recommender_quality_tradeoff_cold.csv", index=False)
    print(f"  cold-start: quality guardrail weight = {best_w:.1f} (best val NDCG@5={top:.4f})")

    rec = HybridRecommender().fit(tr_tx)
    qr, qm, qt = queries(te_tx)
    qt = np.array([rec.item_idx[a] for a in qt])
    n = len(qr)
    print(f"  cold-start queries (liked hold-out visits): {n:,}")
    rm = lambda sc: rank_metrics(sc, qt, item_quality=rec.avg_rating)
    rows = {
        "Random": rm(rng.rand(n, rec.n_items)),
        "Popularity (global)": rm(np.tile(rec.log_prior, (n, 1))),
        "Quality prior (Bayesian rating)": rm(np.tile(rec.quality, (n, 1))),
        "Context: origin region": rm(scores(rec, qr, None, dict(context=1.0))),
        "Context: origin region + trip type": rm(scores(rec, qr, qm, dict(context=1.0))),
        "Context + quality (guardrail)": rm(scores(rec, qr, qm, dict(context=1.0 - best_w, quality=best_w))),
    }
    return pd.DataFrame(rows).T, {"context": 1.0 - best_w, "quality": best_w}


# --------------------------------------------------------------------------- #
# Evaluation: rating prediction (RMSE / MAE), leave-one-pair-out
# --------------------------------------------------------------------------- #
def evaluate_rating(tx: pd.DataFrame, seed: int = cfg.RANDOM_STATE):
    rng = np.random.RandomState(seed)
    pairs = tx.groupby(["UserId", "AttractionId"])["Rating"].mean().reset_index()
    elig = pairs[pairs.groupby("UserId")["AttractionId"].transform("size") >= 2]
    held = elig.groupby("UserId").sample(1, random_state=seed).reset_index(drop=True)
    key = pd.MultiIndex.from_frame(pairs[["UserId", "AttractionId"]])
    tr_pairs = pairs[~key.isin(pd.MultiIndex.from_frame(held[["UserId", "AttractionId"]]))]
    rec_tx = tx.merge(tr_pairs[["UserId", "AttractionId"]], on=["UserId", "AttractionId"])
    rec = HybridRecommender().fit(rec_tx)

    R = rec.R.copy()
    mu_i = np.nanmean(R, axis=0)
    obs = ~np.isnan(R)
    dev = np.where(obs, R - mu_i, 0.0)                                  # user deviations from item mean
    lam = 5.0
    b_u = dev.sum(1) / (obs.sum(1) + lam)                                # user bias
    ui = held["UserId"].map(rec.user_idx).to_numpy()
    ii = held["AttractionId"].map(rec.item_idx).to_numpy()
    y = held["Rating"].to_numpy()

    preds = {}
    preds["Global mean"] = np.full(len(y), np.nanmean(R))
    preds["Item mean"] = mu_i[ii]
    preds["User + item bias"] = mu_i[ii] + b_u[ui]
    # item-kNN on mean-centred ratings (adjusted cosine, positive similarities only)
    nrm = np.sqrt((dev ** 2).sum(0)); nrm[nrm == 0] = 1
    S = np.clip((dev.T @ dev) / np.outer(nrm, nrm), 0, None); np.fill_diagonal(S, 0)
    num = np.einsum("ij,ij->i", dev[ui], S[ii]); den = np.einsum("ij,ij->i", obs[ui].astype(float), np.abs(S[ii]))
    preds["Item-kNN CF"] = mu_i[ii] + num / (den + 1.0)
    # SVD on baseline residuals
    resid = np.where(obs, R - mu_i - b_u[:, None], 0.0)
    svd = TruncatedSVD(4, random_state=seed).fit(resid)
    recon = svd.transform(resid) @ svd.components_
    preds["SVD CF"] = mu_i[ii] + b_u[ui] + recon[ui, ii]
    # content-based: deviations on similar attractions
    Sc = rec.F @ rec.F.T; np.fill_diagonal(Sc, 0)
    num = np.einsum("ij,ij->i", dev[ui], Sc[ii]); den = np.einsum("ij,ij->i", obs[ui].astype(float), Sc[ii])
    preds["Content-based"] = mu_i[ii] + num / (den + 1.0)

    # hybrid = item mean + non-negative blend of the models' deviations (fit on a validation half)
    is_val = rng.rand(len(y)) < 0.5
    names = ["User + item bias", "Item-kNN CF", "SVD CF", "Content-based"]
    A = np.column_stack([preds[n] - mu_i[ii] for n in names])
    w, _ = nnls(A[is_val], (y - mu_i[ii])[is_val])
    preds["Hybrid (blend)"] = mu_i[ii] + A @ w
    print("  rating-prediction blend weights:", dict(zip(names, np.round(w, 2))))

    te = ~is_val
    out = {}
    for n, p in preds.items():
        p = np.clip(p[te], 1, 5)
        out[n] = {"RMSE": float(np.sqrt(np.mean((y[te] - p) ** 2))), "MAE": float(np.mean(np.abs(y[te] - p)))}
    print(f"  rating-prediction test pairs: {te.sum():,}")
    return pd.DataFrame(out).T, dict(zip(names, map(float, w)))


# --------------------------------------------------------------------------- #
def plot_results(warm: pd.DataFrame, cold: pd.DataFrame, rate: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    for a, df, title in [(ax[0], warm, "Warm users (have history)"), (ax[1], cold, "Cold-start travellers (origin + trip type only)")]:
        d = df.sort_values("NDCG@5")
        cols = ["#E4572E" if i == d["NDCG@5"].idxmax() else "#8A8F98" if i == "Random" else "#1F6F8B" for i in d.index]
        a.barh(d.index, d["NDCG@5"], color=cols)
        for i, (v, h) in enumerate(zip(d["NDCG@5"], d["HitRate@5"])):
            a.text(v + 0.003, i, f"{v:.3f}  (HR@5 {h:.0%})", va="center", fontsize=8.5)
        a.set_xlim(0, d["NDCG@5"].max() * 1.45); a.set_title(f"{title}\nNDCG@5 (HitRate@5 in brackets)")
    d = rate.sort_values("RMSE", ascending=False)
    ax[2].barh(d.index, d["RMSE"], color=["#E4572E" if i == d["RMSE"].idxmin() else "#1F6F8B" for i in d.index])
    for i, v in enumerate(d["RMSE"]):
        ax[2].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax[2].set_xlim(d["RMSE"].min() * 0.9, d["RMSE"].max() * 1.04); ax[2].set_title("Rating prediction RMSE\n(users with ≥2 attractions; lower is better)")
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig19_recommender_evaluation.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def main() -> None:
    tx = prepare_tx(load_master())
    print("Warm-user evaluation (temporal leave-one-out) ...")
    warm, warm_w = evaluate_warm(tx)
    print("Cold-start evaluation ...")
    cold, cold_w = evaluate_cold(tx)
    print("Rating-prediction evaluation ...")
    rate, rate_w = evaluate_rating(tx)
    for name, df in [("warm", warm), ("cold", cold), ("rating", rate)]:
        df.round(4).to_csv(cfg.METRICS_DIR / f"recommender_{name}.csv", index_label="Model")
        print(f"\n[{name}]\n{df.round(4).to_string()}")
    plot_results(warm, cold, rate)

    # import by module path so the pickle references src.recommender (not __main__) and loads anywhere
    from src.recommender import HybridRecommender as _Deployable
    rec = _Deployable().fit(tx)
    rec.warm_weights, rec.cold_weights = warm_w, cold_w
    joblib.dump(rec, cfg.MODELS_DIR / "recommender.joblib")
    json.dump({"warm_weights": warm_w, "cold_weights": cold_w, "rating_blend_weights": rate_w},
              open(cfg.METRICS_DIR / "recommender_summary.json", "w"), indent=2)
    print("\nSaved recommender.")


if __name__ == "__main__":
    main()
