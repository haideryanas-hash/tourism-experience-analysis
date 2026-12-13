"""
Tourism Experience Analytics - Streamlit application
=====================================================

Run from the project root:   streamlit run app/streamlit_app.py

Tabs
----
1. Overview            interactive dashboard (filters, KPIs, maps, charts)
2. Visit-mode predictor  who will they travel with?        (classification)
3. Rating predictor      how satisfied will they be?       (regression)
4. Recommendations       what should they visit next?      (hybrid recommender)
5. Segments              behavioural traveller segments    (K-Means)
6. Models & data quality evaluation results + cleaning log
"""
from __future__ import annotations

import calendar
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg                                   # noqa: E402
from src.geo import COUNTRY_ISO3, DESTINATION_COORDS            # noqa: E402
from src.inference import MODE_TIPS, MODES, TourismEngine       # noqa: E402

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🧭", layout="wide")

MODE_COLORS = {"Business": "#6C757D", "Couples": "#E4572E", "Family": "#1F6F8B", "Friends": "#F2A541", "Solo": "#2E8B57"}
COMP_COLORS = {"context": "#1F6F8B", "quality": "#F2A541", "knn": "#2E8B57", "svd": "#8E6BBF", "content": "#E4572E", "pref": "#C2185B"}
COMP_LABELS = {"context": "Popular with similar travellers", "quality": "Rating quality", "knn": "Collaborative (similar visitors)",
               "svd": "Latent taste profile", "content": "Content similarity", "pref": "Your selected interests"}
MONTHS = list(calendar.month_name)[1:]

st.markdown("""
<style>
    .block-container {padding-top: 4rem;}
    /* translucent grey card: readable on BOTH light and dark themes (text colour comes from the theme) */
    div[data-testid="stMetric"] {background: rgba(128,128,128,0.10); border: 1px solid rgba(128,128,128,0.30);
                                 padding: 12px 14px; border-radius: 10px;}
    .hero {font-size:2.0rem; font-weight:800; letter-spacing:-0.5px; margin-bottom:0; line-height:1.25;}
    .sub {opacity:0.70; margin-top:-2px; margin-bottom:12px;}
    .answer {background:linear-gradient(135deg,#1F6F8B,#2E8B57); color:white; padding:18px 22px; border-radius:14px;}
    .answer h2 {margin:0; color:white;} .answer p {margin:2px 0 0 0; opacity:.92; color:white;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# helpers (tolerate Streamlit API differences between versions)
# --------------------------------------------------------------------------- #
def wide(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def show_plot(fig, **kw):
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), font=dict(size=12), title_font=dict(size=15))
    return wide(st.plotly_chart, fig, **kw)


def show_df(df, **kw):
    return wide(st.dataframe, df, hide_index=True, **kw)


def show_img(path: Path, caption: str | None = None):
    if path.exists():
        wide(st.image, str(path), caption=caption)


@st.cache_resource(show_spinner="Loading models …")
def get_engine() -> TourismEngine:
    return TourismEngine()


@st.cache_data
def load_json(name: str) -> dict:
    p = cfg.METRICS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    p = cfg.METRICS_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


try:
    eng = get_engine()
except Exception as exc:  # most common cause: scikit-learn / lightgbm version differs from the one used to train
    st.error("The trained models could not be loaded. This usually means your library versions differ from the ones "
             "used for training. Fix: `pip install -r requirements-lock.txt`, or retrain with `python run_pipeline.py` "
             "(models are rebuilt in ~15 minutes).")
    st.exception(exc)
    st.stop()
df_all = eng.master


# --------------------------------------------------------------------------- #
# shared widgets
# --------------------------------------------------------------------------- #
def traveller_inputs(key: str, need_mode: bool = False):
    """Traveller + trip inputs shared by the two predictor tabs. Returns a dict of the choices."""
    who = st.radio("Traveller", ["New traveller", "Existing traveller (UserId)"], horizontal=True, key=f"{key}_who")
    user_id, history, profile = None, eng.history_features(None), None
    if who.startswith("Existing"):
        user_id = int(st.number_input("UserId", min_value=0, value=16, step=1, key=f"{key}_uid",
                                      help="Try 14, 16, 20 … any UserId from the dataset"))
        if eng.user_exists(user_id):
            r = eng.users.loc[user_id]
            profile = {"Continent": r["Continent"], "Region": r["Region"], "Country": r["Country"]}
            history = eng.history_features(user_id)
            st.caption(f"📍 {r['Country']} · {r['Region']} · {history['prior_visits']} recorded visit(s) · "
                       f"segment: **{eng.segment_of(user_id)}**")
        else:
            st.warning("UserId not found - using the manual profile below.")
            user_id = None
    if profile is None:
        countries = sorted(eng.geo["Country"].unique())
        country = st.selectbox("Home country", countries, index=countries.index("Australia"), key=f"{key}_country")
        cont, reg = eng.region_of(country)
        profile = {"Continent": cont, "Region": reg, "Country": country}
        st.caption(f"{reg} · {cont}")
    c1, c2 = st.columns(2)
    month = MONTHS.index(c1.selectbox("Visit month", MONTHS, index=6, key=f"{key}_month")) + 1
    year = c2.selectbox("Visit year", list(range(2022, 2012, -1)), index=3, key=f"{key}_year")
    out = {"profile": profile, "history": history, "user_id": user_id, "month": month, "year": int(year)}
    if need_mode:
        out["mode"] = st.selectbox("Travelling with", MODES, index=2, key=f"{key}_mode")
    return out


def attraction_picker(key: str) -> tuple[str, int]:
    a = eng.attractions
    name = st.selectbox("Attraction", a["Attraction"].tolist(), index=a["Attraction"].tolist().index("Waterbom Bali"), key=key)
    row = a[a["Attraction"] == name].iloc[0]
    st.caption(f"{row['AttractionType']} · {row['AttractionCity']}")
    return name, int(row["AttractionId"])


# --------------------------------------------------------------------------- #
# header
# --------------------------------------------------------------------------- #
st.markdown('<p class="hero">🧭 Tourism Experience Analytics</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">Predict satisfaction · anticipate who travels with whom · recommend the next attraction · '
            'understand traveller segments</p>', unsafe_allow_html=True)

tabs = st.tabs(["📊 Overview", "🎯 Visit-mode predictor", "⭐ Rating predictor", "🧭 Recommendations",
                "👥 Segments", "🧪 Models & data quality"])

# =========================================================================== #
# 1. OVERVIEW
# =========================================================================== #
with tabs[0]:
    with st.expander("🔎 Filters", expanded=False):
        f1, f2, f3 = st.columns(3)
        yrs = f1.slider("Visit years", 2013, 2022, (2013, 2022))
        conts = f2.multiselect("Traveller continent", sorted(df_all["Continent"].unique()), default=[])
        modes_sel = f3.multiselect("Visit mode", MODES, default=[])
    d = df_all[df_all["VisitYear"].between(*yrs)]
    if conts:
        d = d[d["Continent"].isin(conts)]
    if modes_sel:
        d = d[d["VisitMode"].isin(modes_sel)]
    if d.empty:
        st.warning("No data for the selected filters.")
        st.stop()

    k = st.columns(5)
    k[0].metric("Visits", f"{len(d):,}")
    k[1].metric("Travellers", f"{d['UserId'].nunique():,}")
    k[2].metric("Average rating", f"{d['Rating'].mean():.2f} ★")
    k[3].metric("Satisfied (4–5★)", f"{(d['Rating'] >= 4).mean():.0%}")
    k[4].metric("Origin countries", f"{d['Country'].nunique()}")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        g = d.groupby(["Attraction", "AttractionCity"]).agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index()
        g = g.sort_values("Visits")
        fig = px.bar(g, x="Visits", y="Attraction", color="AvgRating", color_continuous_scale="RdYlGn", range_color=[3.4, 4.7],
                     hover_data={"AvgRating": ":.2f", "AttractionCity": True}, orientation="h",
                     title="Attraction performance - visits, coloured by average rating", height=640)
        fig.update_layout(coloraxis_colorbar=dict(title="Avg ★", len=0.5))
        show_plot(fig)
    with c2:
        u = d.drop_duplicates("UserId").groupby("Country").size().reset_index(name="Travellers")
        u["ISO3"] = u["Country"].map(COUNTRY_ISO3)
        mapped = u.dropna(subset=["ISO3"])
        mapped["log10"] = np.log10(mapped["Travellers"])
        fig = px.choropleth(mapped, locations="ISO3", color="log10", hover_name="Country", hover_data={"Travellers": True, "log10": False, "ISO3": False},
                            color_continuous_scale="Blues", title="Where travellers come from (log colour scale)", height=330)
        fig.update_layout(coloraxis_showscale=False)
        fig.update_geos(bgcolor="rgba(0,0,0,0)", showframe=False, showcoastlines=False, projection_type="natural earth",
                        showland=True, landcolor="rgba(128,128,128,0.25)", showcountries=True, countrycolor="rgba(128,128,128,0.45)")
        show_plot(fig)
        dest = d.groupby("AttractionCity").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index()
        dest["lat"] = dest["AttractionCity"].map(lambda c: DESTINATION_COORDS[c][0])
        dest["lon"] = dest["AttractionCity"].map(lambda c: DESTINATION_COORDS[c][1])
        fig = px.scatter_geo(dest, lat="lat", lon="lon", size="Visits", color="AvgRating", text="AttractionCity",
                             color_continuous_scale="RdYlGn", range_color=[3.8, 4.6], size_max=45,
                             title="The three destinations (Indonesia)", height=290)
        fig.update_geos(fitbounds="locations", bgcolor="rgba(0,0,0,0)", showcountries=True, countrycolor="rgba(128,128,128,0.55)",
                        showland=True, landcolor="rgba(128,128,128,0.25)", showocean=False, showframe=False)
        fig.update_traces(textposition="top center")
        fig.update_layout(coloraxis_colorbar=dict(title="Avg ★", len=0.7))
        show_plot(fig)

    c3, c4 = st.columns(2)
    with c3:
        ct = pd.crosstab(d["Continent"], d["VisitMode"], normalize="index").reindex(columns=MODES, fill_value=0).reset_index().melt(id_vars="Continent", var_name="Mode", value_name="Share")
        fig = px.bar(ct, x="Share", y="Continent", color="Mode", orientation="h", color_discrete_map=MODE_COLORS,
                     title="Visit mode by traveller continent", barmode="stack", height=360)
        fig.update_xaxes(tickformat=".0%")
        show_plot(fig)
    with c4:
        m = d.groupby("VisitMonth").agg(Visits=("Rating", "size"), Family=("VisitMode", lambda s: (s == "Family").mean())).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=[MONTHS[i - 1][:3] for i in m["VisitMonth"]], y=m["Visits"], name="Visits", marker_color="#1F6F8B")
        fig.add_scatter(x=[MONTHS[i - 1][:3] for i in m["VisitMonth"]], y=m["Family"], name="Family share", mode="lines+markers",
                        line=dict(color="#E4572E", width=3), secondary_y=True)
        fig.update_yaxes(tickformat=".0%", secondary_y=True)
        fig.update_layout(title="Seasonality - visits and family share by month", height=360, legend=dict(orientation="h", y=-0.15))
        show_plot(fig)

    c5, c6 = st.columns(2)
    with c5:
        y = d.groupby("VisitYear").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=y["VisitYear"], y=y["Visits"], name="Visits", marker_color="#9CC5D6")
        fig.add_scatter(x=y["VisitYear"], y=y["AvgRating"], name="Avg rating", mode="lines+markers", line=dict(color="#E4572E", width=3), secondary_y=True)
        fig.update_yaxes(range=[3.6, 4.8], secondary_y=True)
        fig.update_layout(title="Yearly volume and satisfaction", height=340, legend=dict(orientation="h", y=-0.2))
        show_plot(fig)
    with c6:
        # filters can leave some visit modes out, so always reindex to all five (missing -> 0 / blank)
        ct = pd.crosstab(d["AttractionType"], d["VisitMode"], normalize="index").reindex(columns=MODES, fill_value=0)
        overall = d["VisitMode"].value_counts(normalize=True).reindex(MODES)
        lift = ct.div(overall.where(overall > 0), axis=1)
        fig = px.imshow(lift.round(2), color_continuous_scale="RdBu_r", color_continuous_midpoint=1, zmin=0.3, zmax=1.8, aspect="auto",
                        title="Who visits what? Lift of visit mode per attraction type (>1 = over-represented)", text_auto=True, height=340)
        fig.update_layout(coloraxis_showscale=False)
        show_plot(fig)
    st.caption(f"Map note: {mapped['Travellers'].sum() / u['Travellers'].sum():.1%} of travellers are shown (countries without an ISO code are omitted).")

# =========================================================================== #
# 2. VISIT-MODE PREDICTOR
# =========================================================================== #
with tabs[1]:
    st.subheader("Who will they travel with?")
    left, right = st.columns([1, 1.5])
    with left:
        sel = traveller_inputs("vm")
        a_name, a_id = attraction_picker("vm_attr")
    pred = eng.predict_mode(sel["profile"], sel["month"], sel["year"], [a_id], sel["history"]).iloc[0]
    probs = pred[MODES].astype(float)
    label = pred["Predicted"]
    top2 = probs.sort_values(ascending=False).index[:2].tolist()
    with right:
        st.markdown(f'<div class="answer"><p>Predicted travel party for <b>{a_name}</b></p><h2>{label}</h2>'
                    f'<p>Most probable: {top2[0]} ({probs[top2[0]]:.0%}) · runner-up: {top2[1]} ({probs[top2[1]]:.0%})</p></div>',
                    unsafe_allow_html=True)
        fig = px.bar(pd.DataFrame({"Mode": MODES, "Probability": probs.values}), x="Probability", y="Mode",
                     orientation="h", color="Mode", color_discrete_map=MODE_COLORS, title="Model probability by visit mode",
                     height=300, text_auto=".0%")
        fig.update_layout(showlegend=False, yaxis=dict(categoryorder="array", categoryarray=MODES[::-1]))
        fig.update_xaxes(tickformat=".0%")
        show_plot(fig)
        st.info(f"💡 **Marketing action for {label} travellers:** {MODE_TIPS[label]}")
    with st.expander("How the prediction changes across all attractions for this traveller"):
        allp = eng.predict_mode(sel["profile"], sel["month"], sel["year"], eng.attractions["AttractionId"].tolist(), sel["history"])
        fig = px.imshow(allp[MODES].astype(float).sort_values("Family"), color_continuous_scale="Blues", aspect="auto", text_auto=".0%",
                        height=720, title="Visit-mode probability per attraction")
        fig.update_layout(coloraxis_showscale=False)
        show_plot(fig)
    st.caption("The **label** uses a decision rule tuned for macro-F1 so that small groups (e.g. Business, ~1% of visits) are not ignored; "
               "the **bars** are the underlying probabilities. Typical hold-out performance is shown in the *Models* tab.")

# =========================================================================== #
# 3. RATING PREDICTOR
# =========================================================================== #
with tabs[2]:
    st.subheader("How satisfied will they be?")
    reg = load_json("regression_summary.json")
    left, right = st.columns([1, 1.5])
    with left:
        sel = traveller_inputs("rt", need_mode=True)
        a_name, a_id = attraction_picker("rt_attr")
    p = float(eng.predict_rating(sel["profile"], sel["month"], sel["year"], [a_id], sel["mode"], sel["history"]).iloc[0])
    avg = float(df_all.loc[df_all["AttractionId"] == a_id, "Rating"].mean())
    with right:
        stars = "★" * int(round(p)) + "☆" * (5 - int(round(p)))
        st.markdown(f'<div class="answer"><p>Expected rating for <b>{a_name}</b></p><h2>{p:.2f} / 5 &nbsp; {stars}</h2>'
                    f'<p>Attraction average: {avg:.2f} · this traveller vs average: {p - avg:+.2f}</p></div>', unsafe_allow_html=True)
        by_mode = eng.rating_by_mode(sel["profile"], sel["month"], sel["year"], a_id, sel["history"]).reset_index()
        by_mode.columns = ["Mode", "Rating"]
        fig = px.bar(by_mode, x="Mode", y="Rating", color="Mode", color_discrete_map=MODE_COLORS, text_auto=".2f",
                     title="Predicted rating by travel party (same traveller, same attraction)", height=300)
        fig.update_yaxes(range=[max(1, by_mode["Rating"].min() - 0.5), min(5, by_mode["Rating"].max() + 0.3)])
        fig.update_layout(showlegend=False)
        show_plot(fig)
    allr = eng.predict_rating(sel["profile"], sel["month"], sel["year"], eng.attractions["AttractionId"].tolist(), sel["mode"], sel["history"])
    allr = allr.sort_values().reset_index(); allr.columns = ["Attraction", "Predicted"]
    fig = px.bar(allr, x="Predicted", y="Attraction", orientation="h", color="Predicted", color_continuous_scale="RdYlGn", range_color=[3.3, 4.8],
                 title="Expected rating across all attractions for this traveller", height=700)
    fig.update_xaxes(range=[3, 5]); fig.update_layout(coloraxis_showscale=False)
    show_plot(fig)
    if reg:
        h = reg["holdout"]
        st.caption(f"⚠️ Ratings are noisy: on unseen travellers the model's typical error is ±{h['RMSE']:.2f}★ (RMSE) and it explains "
                   f"{h['R2']:.0%} of rating variance - use it to compare options and spot risk, not as an exact forecast.")

# =========================================================================== #
# 4. RECOMMENDATIONS
# =========================================================================== #
with tabs[3]:
    st.subheader("What should they visit next?")
    rs = load_json("recommender_summary.json")
    left, right = st.columns([1, 1.7])
    with left:
        who = st.radio("Traveller", ["New traveller", "Existing traveller (UserId)"], horizontal=True, key="rc_who")
        uid, country, mode = None, None, None
        if who.startswith("Existing"):
            uid = int(st.number_input("UserId", min_value=0, value=16, step=1, key="rc_uid"))
            if eng.user_exists(uid):
                r = eng.users.loc[uid]
                st.caption(f"📍 {r['Country']} · segment **{eng.segment_of(uid)}**")
                hist = eng.user_history(uid)
                with st.expander(f"Visit history ({len(hist)})"):
                    show_df(hist.assign(VisitDate=hist["VisitDate"].dt.strftime("%Y-%m")))
            else:
                st.warning("UserId not found - treating as a new traveller.")
                uid = None
        if uid is None:
            countries = sorted(eng.geo["Country"].unique())
            country = st.selectbox("Home country", countries, index=countries.index("Australia"), key="rc_country")
            mode = st.selectbox("Travelling with", ["(not specified)"] + MODES, index=3, key="rc_mode")
            mode = None if mode.startswith("(") else mode
        groups = st.multiselect("Interests (optional)", cfg.TYPE_GROUPS, key="rc_groups",
                                help="Boosts attractions of these interest groups")
        pref_w = st.slider("Interest boost", 0.0, 1.0, 0.3, 0.05, key="rc_pw") if groups else 0.0
        base_q = (rs.get("warm_weights", {}) if uid else rs.get("cold_weights", {})).get("quality", 0.15)
        q = st.slider("Rating-quality emphasis", 0.0, 0.5, float(round(base_q, 2)), 0.05,
                      help="Higher = favour attractions with better ratings, even if less typical for this traveller")
        n = st.slider("How many recommendations", 3, 10, 5)
    recs = eng.recommend(user_id=uid, country=country, mode=mode, liked_groups=groups, pref_weight=pref_w, k=n, quality_weight=q)
    with right:
        if recs.empty:
            st.info("No unseen attractions left to recommend for this traveller.")
        else:
            recs.insert(0, "Rank", range(1, len(recs) + 1))
            top = recs.iloc[0]
            st.markdown(f'<div class="answer"><p>Top recommendation</p><h2>{top["Attraction"]}</h2>'
                        f'<p>{top["Type"]} · {top["Destination"]} · ★ {top["AvgRating"]:.2f} · {top["Why"]}</p></div>', unsafe_allow_html=True)
            show_df(recs[["Rank", "Attraction", "Type", "Destination", "AvgRating", "Visits", "Score", "Why"]],
                    column_config={"Score": st.column_config.ProgressColumn("Match", min_value=0, max_value=1, format="%.2f"),
                                   "AvgRating": st.column_config.NumberColumn("Avg ★", format="%.2f")})
            rows = [{"Attraction": r["Attraction"], "Signal": COMP_LABELS[c], "Contribution": v, "key": c}
                    for _, r in recs.iterrows() for c, v in r["Contributions"].items() if v > 0]
            fig = px.bar(pd.DataFrame(rows), x="Contribution", y="Attraction", color="key", orientation="h", color_discrete_map=COMP_COLORS,
                         title="Why these attractions? Contribution of each signal", height=max(320, 55 * len(recs)),
                         hover_data={"Signal": True, "key": False})
            fig.update_layout(yaxis=dict(categoryorder="array", categoryarray=recs["Attraction"].tolist()[::-1]), legend_title="Signal")
            fig.for_each_trace(lambda t: t.update(name=COMP_LABELS.get(t.name, t.name)))
            show_plot(fig)
    w = load_csv("recommender_warm.csv"); c = load_csv("recommender_cold.csv")
    if not w.empty and not c.empty:
        hw, hc = w.iloc[-1], c.iloc[c["NDCG@5"].idxmax()]
        rw, pw = w[w["Model"] == "Random"].iloc[0], w[w["Model"].str.startswith("Popularity")].iloc[0]
        st.caption(f"📏 **Offline evaluation** - returning travellers: the hybrid ranks the next liked attraction in its top-5 "
                   f"{hw['HitRate@5']:.0%} of the time (NDCG@5 {hw['NDCG@5']:.2f}; popularity {pw['NDCG@5']:.2f}; random {rw['NDCG@5']:.2f}). "
                   f"New travellers (origin + trip type only): NDCG@5 {hc['NDCG@5']:.2f}.")

# =========================================================================== #
# 5. SEGMENTS
# =========================================================================== #
with tabs[4]:
    st.subheader("Behavioural traveller segments")
    sp = load_csv("segment_profiles.csv")
    if sp.empty:
        st.info("Run `python -m src.segmentation` to create the segments.")
    else:
        c1, c2 = st.columns([1, 1.6])
        with c1:
            fig = px.pie(sp, names="SegmentName", values="Users", hole=0.55, title="Segment sizes (travellers)", height=360,
                         color_discrete_sequence=px.colors.qualitative.Safe)
            fig.update_traces(textinfo="percent")
            show_plot(fig)
        with c2:
            cols = [c for c in sp.columns if c.startswith(("mode_", "group_", "dest_"))]
            hm = sp.set_index("SegmentName")[cols]
            hm.columns = [c.split("_", 1)[1] for c in hm.columns]
            fig = px.imshow(hm.round(2), color_continuous_scale="YlGnBu", aspect="auto", text_auto=".0%", height=360,
                            title="Average share of visits by visit mode · interest · destination")
            fig.update_layout(coloraxis_showscale=False)
            show_plot(fig)
        seg_tbl = sp[["SegmentName", "Users", "Share", "n_visits", "avg_rating", "TopContinent", "Playbook"]].rename(
            columns={"SegmentName": "Segment", "n_visits": "Visits / user", "avg_rating": "Avg ★", "TopContinent": "Main origin"})
        seg_tbl["Share"] = (seg_tbl["Share"] * 100).round(1)
        show_df(seg_tbl,
            column_config={"Share": st.column_config.ProgressColumn("Share of travellers", min_value=0, max_value=100, format="%.0f%%"),
                           "Playbook": st.column_config.TextColumn("Marketing playbook", width="large"),
                           "Avg ★": st.column_config.NumberColumn(format="%.2f"), "Visits / user": st.column_config.NumberColumn(format="%.2f")})
        st.markdown("**Find a traveller's segment**")
        sid = int(st.number_input("UserId", min_value=0, value=14, step=1, key="seg_uid"))
        seg = eng.segment_of(sid)
        if seg:
            st.success(f"UserId {sid} → **{seg}**. {eng.segment_playbook.get(seg, '')}")
        else:
            st.warning("UserId not found.")

# =========================================================================== #
# 6. MODELS & DATA QUALITY
# =========================================================================== #
with tabs[5]:
    sub = st.tabs(["⭐ Rating regression", "🎯 Visit-mode classification", "🧭 Recommender", "🧹 Data cleaning"])
    fig_dir = cfg.FIG_DIR
    with sub[0]:
        reg = load_json("regression_summary.json")
        if reg:
            m = st.columns(4)
            m[0].metric("Selected model", reg["selected_model"])
            m[1].metric("Hold-out R²", f"{reg['holdout']['R2']:.3f}")
            m[2].metric("Hold-out RMSE", f"{reg['holdout']['RMSE']:.3f}", delta=f"{reg['holdout']['RMSE'] - reg['baseline_rmse']:+.3f} vs mean baseline", delta_color="inverse")
            m[3].metric("Hold-out MAE", f"{reg['holdout']['MAE']:.3f} ★")
            st.caption(f"Attraction-mean benchmark: R² {reg['attraction_mean_r2']:.3f}. The model adds visit context, traveller geography and history on top.")
        t = load_csv("regression_comparison.csv")
        if not t.empty:
            show_df(t[["Model", "CV_R2", "CV_RMSE", "Test_R2", "Test_RMSE", "Test_MAE"]].round(3))
        for f in ["fig12_regression_comparison.png", "fig13_regression_diagnostics.png", "fig14_regression_importance.png"]:
            show_img(fig_dir / f)
    with sub[1]:
        cl = load_json("classification_summary.json")
        if cl:
            m = st.columns(4)
            m[0].metric("Selected model", "LightGBM + decision weights")
            m[1].metric("Hold-out accuracy", f"{cl['holdout']['Accuracy']:.1%}", delta=f"{cl['holdout']['Accuracy'] - cl['majority_accuracy']:+.1%} vs majority class")
            m[2].metric("Macro-F1", f"{cl['holdout']['F1_macro']:.3f}")
            m[3].metric("Top-2 accuracy", f"{cl['holdout']['Top2_Accuracy']:.1%}")
        t = load_csv("classification_comparison.csv")
        if not t.empty:
            show_df(t[["Model", "CV_Accuracy", "CV_F1_macro", "Test_Accuracy", "Test_F1_macro", "Test_AUC_ovr", "Test_Top2_Accuracy"]].round(3))
        for f in ["fig15_classification_comparison.png", "fig16_classification_diagnostics.png", "fig17_classification_importance.png"]:
            show_img(fig_dir / f)
    with sub[2]:
        for nm, title in [("recommender_warm.csv", "Returning travellers (temporal leave-one-out)"),
                          ("recommender_cold.csv", "New travellers (origin + trip type only)"),
                          ("recommender_rating.csv", "Rating prediction (RMSE / MAE)")]:
            t = load_csv(nm)
            if not t.empty:
                st.markdown(f"**{title}**")
                keep = [c for c in ["Model", "HitRate@1", "HitRate@5", "Precision@5", "MAP@5", "NDCG@5", "MRR", "Coverage@5", "AvgRating@5", "RMSE", "MAE"] if c in t.columns]
                show_df(t[keep].round(3))
        show_img(fig_dir / "fig19_recommender_evaluation.png")
        tr = load_csv("recommender_quality_tradeoff_cold.csv")
        if not tr.empty:
            st.markdown("**Accuracy vs. quality trade-off (new travellers, validation)**")
            show_df(tr.round(3))
    with sub[3]:
        log = load_csv("cleaning_log.csv")
        if not log.empty:
            st.markdown("Every cleaning step applied to the raw files, with the number of rows affected.")
            show_df(log, column_config={"Issue": st.column_config.TextColumn(width="large"), "Action": st.column_config.TextColumn(width="large")})
        dd = load_csv("data_dictionary.csv")
        if not dd.empty:
            with st.expander("Data dictionary (master dataset)"):
                show_df(dd)
