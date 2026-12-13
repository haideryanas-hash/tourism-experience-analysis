"""
Exploratory Data Analysis
=========================

Produces the figures in ``reports/figures`` and the statistical-test table in
``reports/metrics/eda_stats.csv``. Every chart answers one business question; the
question is printed in the figure title so the report can reuse them as-is.

Run:  python -m src.eda
"""
from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config as cfg
from .features import load_master

warnings.filterwarnings("ignore")

# ---- consistent look -------------------------------------------------------
PALETTE = {"primary": "#1F6F8B", "accent": "#E4572E", "green": "#2E8B57", "grey": "#8A8F98", "gold": "#F2A541"}
MODE_COLORS = {"Business": "#6C757D", "Couples": "#E4572E", "Family": "#1F6F8B", "Friends": "#F2A541", "Solo": "#2E8B57"}
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}.png")


def cramers_v(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Chi-square test of independence + bias-corrected Cramer's V."""
    ct = pd.crosstab(a, b)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    phi2 = max(0, chi2 / n - (ct.shape[0] - 1) * (ct.shape[1] - 1) / (n - 1))
    r = ct.shape[0] - (ct.shape[0] - 1) ** 2 / (n - 1)
    k = ct.shape[1] - (ct.shape[1] - 1) ** 2 / (n - 1)
    v = np.sqrt(phi2 / max(1e-12, min(k - 1, r - 1)))
    return chi2, p, v


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_user_geography(m: pd.DataFrame) -> None:
    users = m.drop_duplicates("UserId")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    c = users["Continent"].value_counts()
    ax[0].barh(c.index[::-1], c.values[::-1], color=PALETTE["primary"])
    for i, v in enumerate(c.values[::-1]):
        ax[0].text(v, i, f" {v:,} ({v/len(users):.0%})", va="center", fontsize=9)
    ax[0].set_title("Travellers by continent"); ax[0].set_xlim(0, c.max() * 1.3)
    r = users["Region"].value_counts().head(10)
    ax[1].barh(r.index[::-1], r.values[::-1], color=PALETTE["accent"])
    ax[1].set_title("Top 10 regions")
    co = users["Country"].value_counts().head(10)
    ax[2].barh(co.index[::-1], co.values[::-1], color=PALETTE["green"])
    ax[2].set_title("Top 10 countries")
    fig.suptitle("Where do the travellers come from?", fontweight="bold", y=1.03)
    _save(fig, "fig01_user_geography")


def fig_ratings(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.7]})
    rc = m["Rating"].value_counts(normalize=True).sort_index()
    bars = ax[0].bar(rc.index, rc.values, color=[PALETTE["grey"]] * 3 + [PALETTE["primary"]] * 2)
    for b, v in zip(bars, rc.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    ax[0].set_title(f"Rating distribution (mean {m.Rating.mean():.2f})"); ax[0].set_xlabel("Rating"); ax[0].set_ylabel("Share of visits")
    ax[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    g = m.groupby("Attraction").agg(avg=("Rating", "mean"), n=("Rating", "size")).sort_values("avg")
    colors = [PALETTE["accent"] if v < m.Rating.mean() else PALETTE["primary"] for v in g["avg"]]
    ax[1].barh(g.index, g["avg"], color=colors)
    ax[1].axvline(m.Rating.mean(), color="k", ls="--", lw=1)
    for i, (a, n) in enumerate(zip(g["avg"], g["n"])):
        ax[1].text(a + 0.01, i, f"{a:.2f}  (n={n:,})", va="center", fontsize=8)
    ax[1].set_xlim(3.4, 4.9); ax[1].set_title("Average rating per attraction (dashed = overall mean)")
    fig.suptitle("How satisfied are travellers?", fontweight="bold", y=1.02)
    _save(fig, "fig02_ratings")


def fig_popularity(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.4))
    g = m.groupby(["Attraction", "AttractionCity"]).size().reset_index(name="visits").sort_values("visits")
    city_col = {"Bali": PALETTE["primary"], "Malang": PALETTE["gold"], "Yogyakarta": PALETTE["accent"]}
    ax[0].barh(g["Attraction"], g["visits"], color=g["AttractionCity"].map(city_col))
    ax[0].set_title("Visits per attraction"); ax[0].set_xlabel("Visits")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in city_col.values()]
    ax[0].legend(handles, city_col.keys(), title="Destination", loc="lower right")
    t = m.groupby("AttractionType").agg(visits=("Rating", "size"), avg=("Rating", "mean")).sort_values("visits")
    sc = ax[1].barh(t.index, t["visits"], color=sns.color_palette("crest", len(t)))
    for i, (v, a) in enumerate(zip(t["visits"], t["avg"])):
        ax[1].text(v, i, f" ★ {a:.2f}", va="center", fontsize=8)
    ax[1].set_xlim(0, t["visits"].max() * 1.15)
    ax[1].set_title("Visits per attraction type (label = average rating)")
    fig.suptitle("Which attractions and attraction types are the hotspots?", fontweight="bold", y=1.02)
    _save(fig, "fig03_popularity")


def fig_visit_mode(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.8]})
    vc = m["VisitMode"].value_counts().reindex(cfg.MODE_ORDER)
    ax[0].bar(vc.index, vc.values, color=[MODE_COLORS[k] for k in vc.index])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v/len(m):.1%}", ha="center", va="bottom", fontsize=9)
    ax[0].set_title("Visit mode mix"); ax[0].set_ylabel("Visits")
    ct = pd.crosstab(m["Continent"], m["VisitMode"], normalize="index")[cfg.MODE_ORDER]
    ct = ct.loc[m["Continent"].value_counts().index]
    ct.plot(kind="barh", stacked=True, ax=ax[1], color=[MODE_COLORS[k] for k in ct.columns], width=0.75)
    ax[1].invert_yaxis(); ax[1].xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax[1].set_title("Visit mode by traveller continent"); ax[1].set_ylabel("")
    ax[1].legend(ncol=5, bbox_to_anchor=(0.5, -0.12), loc="upper center", frameon=False)
    fig.suptitle("Who do travellers visit with?", fontweight="bold", y=1.03)
    _save(fig, "fig04_visit_mode")


def fig_mode_by_type(m: pd.DataFrame) -> None:
    ct = pd.crosstab(m["AttractionType"], m["VisitMode"], normalize="index")[cfg.MODE_ORDER]
    overall = m["VisitMode"].value_counts(normalize=True)[cfg.MODE_ORDER]
    lift = ct.div(overall, axis=1)
    order = ct["Family"].sort_values(ascending=False).index
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    sns.heatmap(ct.loc[order] * 100, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax[0], linewidths=0.5)
    ax[0].set_title("Visit-mode mix per attraction type (% of visits)"); ax[0].set_ylabel("")
    sns.heatmap(lift.loc[order], annot=True, fmt=".2f", cmap="RdBu_r", center=1, vmin=0.4, vmax=1.6, cbar=False,
                ax=ax[1], linewidths=0.5)
    ax[1].set_title("Lift vs overall mix (>1 = over-represented)"); ax[1].set_ylabel("")
    fig.suptitle("Which attraction types attract which kind of travel party?", fontweight="bold", y=1.02)
    _save(fig, "fig05_mode_by_attraction_type")


def fig_seasonality(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    mo = m.groupby("VisitMonth").size()
    ax[0].bar(mo.index, mo.values, color=[PALETTE["accent"] if v == mo.max() else PALETTE["primary"] for v in mo.values])
    ax[0].set_xticks(range(1, 13)); ax[0].set_xticklabels(list("JFMAMJJASOND"))
    ax[0].set_title("Visits by month"); ax[0].set_ylabel("Visits")
    mm = pd.crosstab(m["VisitMonth"], m["VisitMode"], normalize="index")[cfg.MODE_ORDER]
    for k in cfg.MODE_ORDER:
        ax[1].plot(mm.index, mm[k] * 100, marker="o", ms=4, label=k, color=MODE_COLORS[k])
    ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels(list("JFMAMJJASOND"))
    ax[1].set_title("Visit-mode share by month (%)")
    ax[1].legend(ncol=5, bbox_to_anchor=(0.5, -0.12), loc="upper center", frameon=False, fontsize=8)
    yr = m.groupby("VisitYear").size()
    ax[2].bar(yr.index, yr.values, color=PALETTE["primary"])
    ax[2].axvspan(2019.5, 2022.5, color=PALETTE["accent"], alpha=0.12)
    ax[2].text(2021, yr.max() * 0.55, "COVID-19\nperiod", ha="center", color=PALETTE["accent"], fontsize=9)
    ax[2].set_title("Visits by year"); ax[2].set_xticks(yr.index); ax[2].tick_params(axis="x", rotation=45)
    fig.suptitle("When do people travel?", fontweight="bold", y=1.03)
    _save(fig, "fig06_seasonality")


def fig_rating_drivers(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, col, title in zip(ax, ["VisitMode", "Continent", "AttractionTypeGroup"],
                             ["By visit mode", "By traveller continent", "By attraction interest group"]):
        g = m.groupby(col)["Rating"].agg(["mean", "std", "size"])
        g["ci"] = 1.96 * g["std"] / np.sqrt(g["size"])
        g = g.sort_values("mean")
        a.errorbar(g["mean"], range(len(g)), xerr=g["ci"], fmt="o", color=PALETTE["primary"], capsize=3)
        a.set_yticks(range(len(g))); a.set_yticklabels(g.index)
        a.axvline(m.Rating.mean(), color="k", ls="--", lw=1)
        a.set_title(title); a.set_xlabel("Mean rating (95% CI)")
    fig.suptitle("What drives satisfaction? (dashed = overall mean)", fontweight="bold", y=1.03)
    _save(fig, "fig07_rating_drivers")


def fig_origin_destination(m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ct = pd.crosstab(m["Region"], m["AttractionCity"], normalize="index") * 100
    ct = ct.loc[m["Region"].value_counts().head(12).index]
    sns.heatmap(ct, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=ax[0], linewidths=0.5)
    ax[0].set_title("Destination mix by origin region (% of visits)"); ax[0].set_ylabel(""); ax[0].set_xlabel("")
    gt = pd.crosstab(m["Continent"], m["AttractionTypeGroup"], normalize="index")[cfg.TYPE_GROUPS] * 100
    sns.heatmap(gt, annot=True, fmt=".0f", cmap="YlOrRd", cbar=False, ax=ax[1], linewidths=0.5)
    ax[1].set_title("Interest-group mix by origin continent (%)"); ax[1].set_ylabel(""); ax[1].set_xlabel("")
    fig.suptitle("Where do they go?  Origin → destination patterns", fontweight="bold", y=1.03)
    _save(fig, "fig08_origin_destination")


def fig_rating_trend(m: pd.DataFrame) -> None:
    g = m.groupby("VisitYear")["Rating"].agg(["mean", "std", "size"])
    g["ci"] = 1.96 * g["std"] / np.sqrt(g["size"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.errorbar(g.index, g["mean"], yerr=g["ci"], marker="o", color=PALETTE["primary"], capsize=3)
    ax.set_ylim(3.6, 4.8); ax.set_ylabel("Mean rating (95% CI)"); ax.set_xticks(g.index)
    ax2 = ax.twinx(); ax2.bar(g.index, g["size"], alpha=0.15, color=PALETTE["grey"]); ax2.set_ylabel("Visits"); ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Has satisfaction changed over time?")
    _save(fig, "fig09_rating_trend")


def fig_association(m: pd.DataFrame, stat_rows: list) -> None:
    feats = ["Continent", "Region", "Country", "AttractionType", "AttractionCity", "VisitMonth", "VisitYear"]
    vals = []
    for f in feats:
        chi2, p, v = cramers_v(m[f], m["VisitMode"])
        vals.append((f, v, p))
        stat_rows.append({"Test": "Chi-square (Cramér's V)", "Variables": f"VisitMode × {f}", "Statistic": round(chi2, 1),
                          "EffectSize": round(v, 3), "p_value": p})
    d = pd.DataFrame(vals, columns=["f", "v", "p"]).sort_values("v")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(d["f"], d["v"], color=PALETTE["primary"])
    for i, v in enumerate(d["v"]):
        ax.text(v, i, f" {v:.3f}", va="center")
    ax.set_xlim(0, d["v"].max() * 1.25); ax.set_xlabel("Cramér's V (0 = independent, 1 = perfectly associated)")
    ax.set_title("Which features are associated with Visit Mode?")
    _save(fig, "fig10_visit_mode_association")


def fig_correlation(m: pd.DataFrame) -> None:
    d = m[["Rating", "VisitYear", "VisitMonth", "VisitModeId", "AttractionTypeId"]].copy()
    d["AttractionAvgRating"] = m.groupby("AttractionId")["Rating"].transform("mean")
    d["AttractionVisits"] = m.groupby("AttractionId")["Rating"].transform("size")
    d["CountryAvgRating"] = m.groupby("Country")["Rating"].transform("mean")
    d["UserVisits"] = m.groupby("UserId")["Rating"].transform("size")
    corr = d.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.5,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation of numeric features")
    _save(fig, "fig11_correlation")


# --------------------------------------------------------------------------- #
# Statistical tests & headline numbers
# --------------------------------------------------------------------------- #
def run_tests(m: pd.DataFrame, rows: list) -> None:
    for col in ["AttractionType", "VisitMode", "Continent", "VisitMonth"]:
        groups = [g["Rating"].values for _, g in m.groupby(col)]
        h, p = stats.kruskal(*groups)
        eps2 = (h - len(groups) + 1) / (len(m) - len(groups))   # epsilon-squared effect size
        rows.append({"Test": "Kruskal-Wallis (Rating)", "Variables": f"Rating ~ {col}", "Statistic": round(h, 1),
                     "EffectSize": round(eps2, 4), "p_value": p})
    for col in ["VisitYear", "VisitMonth"]:
        rho, p = stats.spearmanr(m[col], m["Rating"])
        rows.append({"Test": "Spearman correlation", "Variables": f"Rating ~ {col}", "Statistic": round(rho, 4),
                     "EffectSize": round(rho, 4), "p_value": p})


def headline_numbers(m: pd.DataFrame) -> dict:
    a = m.groupby("Attraction").agg(visits=("Rating", "size"), avg=("Rating", "mean"))
    big = a[a.visits >= 100].sort_values("avg")
    t = m.groupby("AttractionType").agg(visits=("Rating", "size"), avg=("Rating", "mean")).sort_values("visits", ascending=False)
    users = m.drop_duplicates("UserId")
    mode = m["VisitMode"].value_counts(normalize=True)
    return {
        "visits": len(m), "users": int(m.UserId.nunique()), "attractions": int(m.AttractionId.nunique()),
        "countries": int(users.Country.nunique()), "avg_rating": round(m.Rating.mean(), 3),
        "pct_rating_4plus": round((m.Rating >= 4).mean(), 3), "pct_rating_1_2": round((m.Rating <= 2).mean(), 3),
        "top_attractions": a.sort_values("visits", ascending=False).head(5).round(3).reset_index().to_dict("records"),
        "best_rated_100plus": big.tail(3).round(3).reset_index().to_dict("records"),
        "worst_rated_100plus": big.head(3).round(3).reset_index().to_dict("records"),
        "top_types": t.head(5).round(3).reset_index().to_dict("records"),
        "continent_share": users.Continent.value_counts(normalize=True).round(3).to_dict(),
        "top_countries": users.Country.value_counts().head(8).to_dict(),
        "mode_share": mode.round(3).to_dict(),
        "dest_share": m.AttractionCity.value_counts(normalize=True).round(3).to_dict(),
        "peak_month": int(m.groupby("VisitMonth").size().idxmax()),
        "low_month": int(m.groupby("VisitMonth").size().idxmin()),
        "visits_by_year": m.groupby("VisitYear").size().to_dict(),
        "multi_visit_users_pct": round((m.groupby("UserId").size() >= 2).mean(), 3),
        "rating_by_mode": m.groupby("VisitMode").Rating.mean().round(3).to_dict(),
        "rating_by_continent": m.groupby("Continent").Rating.mean().round(3).to_dict(),
        "rating_by_group": m.groupby("AttractionTypeGroup").Rating.mean().round(3).to_dict(),
        "rating_by_year": m.groupby("VisitYear").Rating.mean().round(3).to_dict(),
        "family_share_waterpark": round(float((m[m.AttractionType == "Water Parks"].VisitMode == "Family").mean()), 3),
        "mode_share_by_continent": pd.crosstab(m.Continent, m.VisitMode, normalize="index").round(3).to_dict("index"),
        "mode_share_by_type": pd.crosstab(m.AttractionType, m.VisitMode, normalize="index").round(3).to_dict("index"),
    }


def main() -> dict:
    print("EDA ...")
    m = load_master()
    stat_rows: list = []
    fig_user_geography(m); fig_ratings(m); fig_popularity(m); fig_visit_mode(m); fig_mode_by_type(m)
    fig_seasonality(m); fig_rating_drivers(m); fig_origin_destination(m); fig_rating_trend(m)
    fig_association(m, stat_rows); fig_correlation(m)
    run_tests(m, stat_rows)
    st = pd.DataFrame(stat_rows)
    st["p_value"] = st["p_value"].map(lambda p: "<1e-300" if p < 1e-300 else f"{p:.2e}")
    st.to_csv(cfg.METRICS_DIR / "eda_stats.csv", index=False)
    summary = headline_numbers(m)
    with open(cfg.METRICS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(st.to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
