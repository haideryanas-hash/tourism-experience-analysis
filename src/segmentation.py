"""
Customer segmentation (business use case 3)
===========================================

Clusters travellers on BEHAVIOUR (visit-mode mix, interest mix, destination mix, satisfaction,
repeat visits) with K-Means. k is the silhouette-optimal value in 3..6 (k = 5 here).
Segments are named automatically from their centroids so the labels stay correct if the data changes.

Run:  python -m src.segmentation
"""
from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as cfg
from .features import build_user_profiles, load_master

MODE_PLAYBOOK = {
    "Family": "Family bundles, kids-free pricing, family-friendly amenities and school-holiday campaigns.",
    "Couples": "Romantic packages, sunset/experience add-ons, premium dining and spa upsell.",
    "Friends": "Group discounts, adventure/activity combos, shareable social-media itineraries.",
    "Solo": "Flexible single-traveller offers, small-group tours, safety and community-based content.",
    "Business": "Short-stay leisure add-ons, flexible bookings and loyalty perks for corporate travellers.",
}
GROUP_PLAYBOOK = {
    "Beach": "beach & water-sports experiences",
    "Nature & Outdoors": "nature, volcano, waterfall and wildlife itineraries",
    "Culture & Heritage": "temples, museums and heritage-site tours",
    "Urban & Leisure": "markets, neighbourhood walks, spas and water parks",
}


def feature_matrix(prof: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    prof = prof.copy()
    prof["log_visits"] = np.log1p(prof["n_visits"])
    feats = ["avg_rating", "log_visits"] + [c for c in prof if c.startswith(("mode_", "group_", "dest_"))]
    return prof, feats


def name_segments(centroids: pd.DataFrame) -> dict[int, str]:
    """Readable names from centroid values (dominant visit mode x dominant interest group)."""
    names, used = {}, set()
    for seg, r in centroids.iterrows():
        mode = r[[c for c in r.index if c.startswith("mode_")]].astype(float).idxmax().replace("mode_", "")
        grp = r[[c for c in r.index if c.startswith("group_")]].astype(float).idxmax().replace("group_", "")
        grp_short = {"Nature & Outdoors": "Nature", "Culture & Heritage": "Culture", "Urban & Leisure": "Urban & Leisure"}.get(grp, grp)
        prefix = "Repeat " if r["n_visits"] >= 2.5 else ""
        dest = r[[c for c in r.index if c.startswith("dest_")]].astype(float).idxmax().replace("dest_", "")
        name = f"{prefix}{mode} · {grp_short}"
        if name in used:
            name += f" ({dest})"
        used.add(name)
        names[seg] = name
    return names


def main() -> pd.DataFrame:
    prof = build_user_profiles(load_master())
    prof, feats = feature_matrix(prof)
    scaler = StandardScaler().fit(prof[feats])
    X = scaler.transform(prof[feats])
    idx = np.random.RandomState(cfg.RANDOM_STATE).choice(len(X), 8000, replace=False)

    sil = {}
    for k in range(3, 7):
        km = KMeans(k, n_init=10, random_state=cfg.RANDOM_STATE).fit(X)
        sil[k] = float(silhouette_score(X[idx], km.labels_[idx]))
        print(f"  k={k}  silhouette={sil[k]:.3f}")
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=20, random_state=cfg.RANDOM_STATE).fit(X)
    prof["Segment"] = km.labels_

    cent = prof.groupby("Segment")[["n_visits", "avg_rating"] + [c for c in feats if c.startswith(("mode_", "group_", "dest_"))]].mean()
    names = name_segments(cent)
    prof["SegmentName"] = prof["Segment"].map(names)

    summary = cent.copy()
    summary.insert(0, "SegmentName", pd.Series(names))
    summary.insert(1, "Users", prof.groupby("Segment").size())
    summary.insert(2, "Share", (summary["Users"] / len(prof)).round(3))
    top_cont = prof.groupby("Segment")["Continent"].agg(lambda s: s.value_counts().index[0])
    summary["TopContinent"] = top_cont
    playbook = {}
    for seg, r in summary.iterrows():
        mode = r[[c for c in summary.columns if c.startswith("mode_")]].astype(float).idxmax().replace("mode_", "")
        grp = r[[c for c in summary.columns if c.startswith("group_")]].astype(float).idxmax().replace("group_", "")
        playbook[int(seg)] = f"{MODE_PLAYBOOK[mode]} Lead with {GROUP_PLAYBOOK[grp]}."
    summary["Playbook"] = pd.Series(playbook)
    summary.round(3).to_csv(cfg.METRICS_DIR / "segment_profiles.csv", index_label="Segment")
    prof[["Segment", "SegmentName"]].to_csv(cfg.PROC_DIR / "user_segments.csv", index_label="UserId")
    joblib.dump({"scaler": scaler, "kmeans": km, "features": feats, "names": names, "playbook": playbook},
                cfg.MODELS_DIR / "segmenter.joblib")
    json.dump({"k": k, "silhouette": sil}, open(cfg.METRICS_DIR / "segmentation_summary.json", "w"))

    # ---- figure ----------------------------------------------------------
    order = summary.sort_values("Users", ascending=False).index
    cols = [c for c in cent.columns if c.startswith(("mode_", "group_", "dest_"))]
    hm = cent.loc[order, cols].copy()
    hm.columns = [c.split("_", 1)[1] for c in hm.columns]
    hm.index = [f"{names[i]}\n(n={summary.loc[i, 'Users']:,}, {summary.loc[i, 'Share']:.0%})" for i in order]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.6, 1]})
    sns.heatmap(hm * 100, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=ax[0], linewidths=0.5)
    ax[0].set_title("Segment profiles - average share of visits (%) by mode, interest and destination")
    ax[0].axvline(5, color="white", lw=4); ax[0].axvline(9, color="white", lw=4)
    side = summary.loc[order, ["avg_rating", "n_visits"]]
    side.index = [names[i] for i in order]
    side.plot(kind="barh", ax=ax[1], color=["#1F6F8B", "#F2A541"])
    ax[1].invert_yaxis(); ax[1].set_yticklabels([]); ax[1].set_title("Avg rating & visits per user")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(cfg.FIG_DIR / "fig18_segments.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    print(summary[["SegmentName", "Users", "Share", "n_visits", "avg_rating", "TopContinent"]].round(2).to_string())
    return summary


if __name__ == "__main__":
    main()
