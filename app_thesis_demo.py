"""
app_thesis_demo.py
------------------
Kerala DDMA Flood Decision-Support & Risk-Pattern Console (Phase 2 Extension: 2018–2024)
Honest, calibrated decision-support for gauge-defined river flood surges (CWC Q/RWL)
and recorded flood events (IFI v3.0 / KSDMA, 2018–2023).

All thresholds, metrics, and model limitations are disclosed transparently:
- Train: 2018–2021 | Calibration: 2022 | Out-of-Time Test: 2023–2024 (10,234 rows)
- Separate extension from the main 2018–2021 LSTM+XGBoost feasibility study (not directly comparable to 0.047 baseline)
- Does NOT predict landslides, urban drain blockages, or unlogged spillway gate openings
"""

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="Kerala River Flood & DDMA Decision Console",
    page_icon=":material/flood:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MOD_DIR = os.path.join(BASE_DIR, "outputs", "models")
TBL_DIR = os.path.join(BASE_DIR, "outputs", "tables")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")

FEATURES_FULL = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy",
    "sm_0_7", "sm_7_28", "sm_28_100", "sm_100_255",
    "sm_root_zscore", "sm_deep_zscore", "sm_surface_rise_3d", "sm_root_rise_3d",
    "water_balance_1d", "saturation_x_burst",
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum",
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]

PLAIN_LABELS = {
    "rain_30d_sum": "30-day monsoon rain buildup",
    "rain_14d_sum": "14-day recent rainfall",
    "rain_7d_sum": "7-day cumulative rain",
    "rain_3d_sum": "3-day short-burst rain",
    "rain_2d_sum": "2-day heavy burst rain",
    "rain_1d": "Same-day rainfall",
    "rain_burst_ratio": "Flash-burst ratio (3d / 30d)",
    "rain_zscore": "Daily rain anomaly (Z)",
    "sm_0_7": "Topsoil moisture (0–7 cm)",
    "sm_7_28": "Shallow soil moisture (7–28 cm)",
    "sm_28_100": "Root-zone soil moisture (28–100 cm)",
    "sm_100_255": "Deep soil moisture (100–255 cm)",
    "sm_root_zscore": "Root-zone moisture anomaly (Z)",
    "sm_deep_zscore": "Deep soil moisture anomaly (Z)",
    "sm_surface_rise_3d": "3-day topsoil wetting change",
    "sm_root_rise_3d": "3-day root-zone wetting change",
    "water_balance_1d": "Daily water excess (Rain minus ET0)",
    "saturation_x_burst": "Wet soil x 3-day burst interaction",
    "river_rwl_z_max": "Peak CWC river water level (Z)",
    "river_rwl_z_mean": "Mean CWC river water level (Z)",
    "river_q_z_max": "Peak CWC river discharge (Z)",
    "river_q_z_mean": "Mean CWC river discharge (Z)",
    "river_rwl_rise_1d": "24h river level rise (delta Z)",
    "river_rwl_rise_3d": "3-day river level rise (delta Z)",
    "river_q_rise_1d": "24h discharge rise (delta Z)",
    "river_q_rise_3d": "3-day discharge rise (delta Z)",
    "dam_storage_pct_max": "KSEB dam storage (% full)",
    "dam_headroom_min_m": "KSEB dam headroom to FRL (m)",
    "dam_alert_tier_max": "KSEB dam alert stage",
    "dam_spillway_sum": "Recorded KSEB spillway release",
    "elevation": "District elevation (m)",
    "slope": "District slope (deg)",
    "hand": "HAND (m)",
    "twi": "TWI",
    "sin_doy": "Seasonality (sin DOY)",
    "cos_doy": "Seasonality (cos DOY)",
}

DAM_DISTRICTS = {"Idukki", "Ernakulam", "Pathanamthitta", "Alappuzha", "Thrissur", "Wayanad", "Kozhikode"}

DAM_NAME_TO_DIST = {
    "Idukki": ["Idukki", "Ernakulam"], "Idamalayar": ["Idukki", "Ernakulam"],
    "Erattayar": ["Idukki", "Ernakulam"], "Kallar": ["Idukki", "Ernakulam"],
    "Kallarkutty": ["Idukki", "Ernakulam"], "Chenkulam": ["Idukki", "Ernakulam"],
    "Kundala": ["Idukki", "Ernakulam"], "Mattupetty": ["Idukki", "Ernakulam"],
    "Anayirankal": ["Idukki", "Ernakulam"], "Ponmudi": ["Idukki", "Ernakulam"],
    "Pambla": ["Idukki", "Ernakulam"],
    "Anathode": ["Pathanamthitta", "Alappuzha"], "Pamba": ["Pathanamthitta", "Alappuzha"],
    "Moozhiyar": ["Pathanamthitta", "Alappuzha"],
    "Sholayar": ["Thrissur", "Ernakulam"], "Poringalkuthu": ["Thrissur", "Ernakulam"],
    "Banasura Sagar": ["Wayanad"], "Kakkayam": ["Kozhikode"],
}


def risk_tier(prob: float) -> tuple[str, str, str]:
    """Return (Tier Name, Ground-Verified Action Guidance, Hex Color)."""
    if prob >= 0.60:
        return ("CRITICAL", "Verify conditions on the ground and follow official IMD/KSDMA warnings", "#C62828")
    if prob >= 0.35:
        return ("ALERT", "Verify river/drain status on the ground, monitor dams, and track IMD/KSDMA bulletins", "#EF6C00")
    if prob >= 0.15:
        return ("WATCH", "Inspect local drains/culverts and monitor rainfall & stream gauges", "#F9A825")
    return ("NORMAL", "Routine monitoring alongside official IMD/KSDMA advisories", "#2E7D32")


def apply_platt(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    z = coef * logit + intercept
    return 1.0 / (1.0 + np.exp(-z))


@st.cache_resource
def load_phase2_models(cache_ver: str):
    models = {}
    with open(os.path.join(MOD_DIR, "phase2_calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    for key in ["y_surge_24h", "y_surge_72h", "y_hazard_72h"]:
        clf = xgb.XGBClassifier()
        clf.load_model(os.path.join(MOD_DIR, cal[key]["model_file"]))
        models[key] = (clf, cal[key]["platt_coef"], cal[key]["platt_intercept"])
    explainer = shap.TreeExplainer(models["y_hazard_72h"][0])
    return models, explainer


@st.cache_data(ttl=3600)
def load_phase2_data(cache_ver: str):
    df = pd.read_parquet(os.path.join(DATA_DIR, "phase2_scored_2018_2024.parquet"))
    with open(os.path.join(DATA_DIR, "kerala_district_centroids.json"), encoding="utf-8") as f:
        centroids = json.load(f)
    with open(os.path.join(DATA_DIR, "phase2_norm_stats.json"), encoding="utf-8") as f:
        norm_stats = json.load(f)
    t_met = pd.read_csv(os.path.join(TBL_DIR, "phase2_model_metrics.csv"))
    t_abl = pd.read_csv(os.path.join(TBL_DIR, "phase2_ablation_5way.csv"))
    t_on = pd.read_csv(os.path.join(TBL_DIR, "phase2_onset_metrics.csv"))
    t_pat = pd.read_csv(os.path.join(TBL_DIR, "phase2_district_patterns.csv"))
    t_corr = pd.read_csv(os.path.join(TBL_DIR, "phase2_feature_correlations.csv"), index_col=0)
    t_shap = pd.read_csv(os.path.join(TBL_DIR, "phase2_shap_importance.csv"))
    t_shifts = pd.read_csv(os.path.join(TBL_DIR, "station_datum_shifts.csv"))
    t_old_xgb = pd.read_csv(os.path.join(TBL_DIR, "stage2_xgboost_metrics.csv"))
    return df, centroids, norm_stats, t_met, t_abl, t_on, t_pat, t_corr, t_shap, t_shifts, t_old_xgb


@st.cache_data(ttl=900)
def fetch_live_open_meteo_and_dams(centroids_json: str):
    """Fetch live Open-Meteo past 30d + forecast weather/soil and live/cached KSEB dam status."""
    centroids = json.loads(centroids_json)
    dists = sorted(centroids.keys())
    lats = ",".join(str(centroids[d]["lat"]) for d in dists)
    lons = ",".join(str(centroids[d]["lon"]) for d in dists)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&past_days=30&forecast_days=4"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&hourly=soil_moisture_3_to_9cm,soil_moisture_9_to_27cm,soil_moisture_27_to_81cm"
        "&timezone=Asia/Kolkata"
    )
    res = None
    om_err = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=18) as r:
            res = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        om_err = str(e)

    dam_live = None
    dam_source = "Live GitHub (amith-vp/Kerala-Dam-Water-Levels)"
    try:
        req_d = urllib.request.Request(
            "https://raw.githubusercontent.com/amith-vp/Kerala-Dam-Water-Levels/main/live.json",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req_d, timeout=10) as rd:
            dam_live = json.loads(rd.read().decode("utf-8"))
    except Exception:
        p_cache = os.path.join(DATA_DIR, "dams_cache", "live.json")
        if os.path.exists(p_cache):
            with open(p_cache, encoding="utf-8") as fd:
                dam_live = json.load(fd)
            dam_source = "Local cached snapshot"
    return res, om_err, dam_live, dam_source, dists


def build_officer_guidance(row: pd.Series, shap_vals: np.ndarray, feats: list[str]) -> tuple[list[str], list[str], str]:
    """Generate honest DDMA decision guidance with strict sensor-confidence and blind-spot rules."""
    pairs = sorted(zip(feats, shap_vals), key=lambda x: x[1], reverse=True)
    pos_drivers = [(f, v) for f, v in pairs if v > 0.03][:3]
    reasons = [f"**{PLAIN_LABELS.get(f, f)}** (SHAP `+{v:.2f}`)" for f, v in pos_drivers]
    if not reasons:
        reasons = ["No strong river-surge escalation drivers detected."]

    prob = float(row.get("prob_y_hazard_72h", 0.0))
    tier, default_act, _ = risk_tier(prob)
    actions = [f"**Readiness tier ({tier}):** {default_act}."]

    n_rwl = int(row.get("active_rwl_gauges", 0))
    n_q = int(row.get("active_q_gauges", 0))
    if n_rwl >= 1 and n_q >= 1:
        conf = f"High ({n_rwl} CWC RWL + {n_q} CWC Q gauges active)"
    elif n_rwl >= 1 or n_q >= 1:
        conf = f"Medium (Single metric only: {n_rwl} RWL, {n_q} Q)"
        actions.append("**Sensor note:** Only one river metric is active today; verify downstream water level / flow locally.")
    else:
        conf = "Low — River Gauges Missing Today (weather/terrain/dam inputs only)"
        actions.append("**Blind-spot notice:** Zero CWC river gauges active on this date; missing gauges count as non-surge in evaluation, so check streams manually.")

    dist_name = str(row.get("district", ""))
    if dist_name in DAM_DISTRICTS and pd.notna(row.get("dam_storage_pct_max", np.nan)):
        st_pct = float(row["dam_storage_pct_max"])
        hr_m = row.get("dam_headroom_min_m", np.nan)
        hr_txt = f" (`{float(hr_m):.2f} m` to FRL)" if pd.notna(hr_m) else ""
        actions.append(f"**KSEB reservoir context:** Tracked dams at `{st_pct:.1f}%` storage{hr_txt}; unlogged gate-opening timings require direct KSEB coordination.")
    else:
        actions.append("**Reservoir blind spot:** No live/historical spillway schedule available for all dams in this view — confirm with KSEB/Irrigation authorities.")

    actions.append("**Drainage & landslide safeguard:** This model targets gauge-defined river surges / recorded floods; it cannot detect blocked urban drains, flash cloudbursts, or hillslope landslides.")
    return reasons, actions, conf


CACHE_VER = "phase2_v3_datum_verified"
models, explainer = load_phase2_models(CACHE_VER)
df_all, centroids, norm_stats, t_met, t_abl, t_on, t_pat, t_corr, t_shap, t_shifts, t_old_xgb = load_phase2_data(CACHE_VER)
EXP_FEATS = models["y_hazard_72h"][0].get_booster().feature_names or FEATURES_FULL

st.title("Kerala River Flood & DDMA Decision Console", anchor=False)
st.caption(
    "Phase 2 extension (2018–2024): Calibrated probabilities of a gauge-defined CWC river surge (>= +2.0 sigma Q or "
    "rain-confirmed >= +2.5 sigma RWL) or recorded flood event (IFI v3.0 / KSDMA). Not directly comparable to the separate 2018–2021 KSDMA feasibility baseline."
)
st.warning(
    "**Operational scope & blind-spot notice:** Decision-support only — verify on the ground and follow official IMD/KSDMA alerts. "
    "This model does **not** forecast hillslope landslides, urban drain blockages, or unlogged spillway gate releases. "
    "Evaluation uses same-day observed CHIRPS, ERA5-Land, and CWC data (subject to latency in real-time operations)."
)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/flood: Daily decision console",
    ":material/tune: Illustrative sensitivity simulator",
    ":material/analytics: Patterns & correlations",
    ":material/fact_check: Trustworthiness & audit",
])

# =====================================================================
# TAB 1: DAILY DDMA DECISION CONSOLE
# =====================================================================
with tab1:
    mode = st.segmented_control(
        "Console mode",
        ["Historical & case-study dates (2018–2024)", "Weather + dam screening (Open-Meteo & KSEB)"],
        default="Historical & case-study dates (2018–2024)",
        key="console_mode",
    )

    if mode == "Historical & case-study dates (2018–2024)":
        presets = {
            "2024-07-29 (Unseen 2024 Test — North Kerala Monsoon River Surge)": "2024-07-29",
            "2024-07-16 (Unseen 2024 Test — July Monsoon Peak)": "2024-07-16",
            "2023-07-04 (Unseen 2023 Test — July River/IFI Events)": "2023-07-04",
            "2022-08-02 (Calib Year — Aug 2022 Floods)": "2022-08-02",
            "2021-10-16 (Train Year — Oct 2021 Event)": "2021-10-16",
            "2019-08-08 (Train Year — Aug 2019 Floods)": "2019-08-08",
            "2018-08-15 (Train Year — Aug 2018 Mega-Flood Peak)": "2018-08-15",
        }
        c_top1, c_top2 = st.columns([1.4, 1.0])
        with c_top1:
            preset_choice = st.selectbox("Quick-jump to documented flood/surge date", list(presets.keys()))
        with c_top2:
            avail_dates = sorted(df_all["date"].unique())
            preset_dt = presets[preset_choice]
            sel_date = st.select_slider(
                "Or inspect any date (2018–2024)",
                options=avail_dates,
                value=preset_dt if preset_dt in avail_dates else avail_dates[-1],
            )

        day_df = df_all[df_all["date"] == sel_date].copy()
        part_label = str(day_df["eval_partition"].iloc[0])
        day_df["Tier"] = [risk_tier(p)[0] for p in day_df["prob_y_hazard_72h"]]
        day_df["Color"] = [risk_tier(p)[2] for p in day_df["prob_y_hazard_72h"]]
        day_df["lat"] = day_df["district"].map(lambda d: centroids[d]["lat"])
        day_df["lon"] = day_df["district"].map(lambda d: centroids[d]["lon"])
        day_df["map_size"] = (day_df["prob_y_hazard_72h"] * 18000 + 3500).round(0)
        day_df = day_df.sort_values("prob_y_hazard_72h", ascending=False).reset_index(drop=True)

        n_crit = int((day_df["prob_y_hazard_72h"] >= 0.60).sum())
        n_alert = int(((day_df["prob_y_hazard_72h"] >= 0.35) & (day_df["prob_y_hazard_72h"] < 0.60)).sum())
        n_watch = int(((day_df["prob_y_hazard_72h"] >= 0.15) & (day_df["prob_y_hazard_72h"] < 0.35)).sum())
        top_dist = str(day_df.iloc[0]["district"])

        with st.container(horizontal=True):
            st.metric("Selected date", sel_date)
            st.metric("Evaluation partition", part_label)
            st.metric("Critical (>=60%)", f"{n_crit} / 14")
            st.metric("Alert (35–59%)", f"{n_alert} / 14")
            st.metric("Watch (15–34%)", f"{n_watch} / 14")
            st.metric("Highest 72h surge/hazard prob", top_dist, f"{day_df.iloc[0]['prob_y_hazard_72h']*100:.1f}%")

        left_state, right_state = st.columns([1.45, 1.0])
        with left_state:
            st.subheader("All 14 districts ranked by 72h river-surge / flood probability", anchor=False)
            tbl = pd.DataFrame({
                "District": day_df["district"],
                "Tier": day_df["Tier"],
                "72h Hazard %": (day_df["prob_y_hazard_72h"] * 100).round(1),
                "24h Surge %": (day_df["prob_y_surge_24h"] * 100).round(1),
                "3d Rain (mm)": day_df["rain_3d_sum"].round(1),
                "30d Rain (mm)": day_df["rain_30d_sum"].round(0),
                "Root Soil (m³/m³)": day_df["sm_28_100"].round(3),
                "CWC RWL (Z)": day_df["river_rwl_z_max"].round(2),
                "CWC Q (Z)": day_df["river_q_z_max"].round(2),
                "Dam %": day_df["dam_storage_pct_max"].round(1),
                "RWL / Q Gauges": day_df["active_rwl_gauges"].astype(str) + " / " + day_df["active_q_gauges"].astype(str),
            })
            st.dataframe(tbl, hide_index=True, width="stretch")

        with right_state:
            st.subheader("District risk map", anchor=False)
            st.map(day_df, latitude="lat", longitude="lon", color="Color", size="map_size", zoom=6)
            st.caption("Red = Critical (>=60%) | Orange = Alert (35–59%) | Yellow = Watch (15–34%) | Green = Normal")

        st.divider()
        st.subheader("District officer brief & SHAP explanation", anchor=False)
        sel_dist = st.selectbox("Inspect district guidance", day_df["district"].tolist(), index=0)
        row_d = day_df[day_df["district"] == sel_dist].iloc[0]
        sv_d = explainer.shap_values(day_df[day_df["district"] == sel_dist][EXP_FEATS].astype(float))[0]
        reasons, actions, conf = build_officer_guidance(row_d, sv_d, EXP_FEATS)

        g1, g2 = st.columns([1.0, 1.15])
        with g1:
            with st.container(border=True):
                tier_d, _, _ = risk_tier(float(row_d["prob_y_hazard_72h"]))
                st.markdown(f"### {sel_dist} — **{tier_d}** (`{row_d['prob_y_hazard_72h']*100:.1f}%` 72h surge/flood prob)")
                st.markdown(f"**Sensor confidence:** {conf}")
                st.markdown("**Top SHAP drivers:**")
                for r in reasons:
                    st.markdown(f"- {r}")
                st.markdown("**Verification & preparedness checklist:**")
                for a in actions:
                    st.markdown(f"- {a}")

        with g2:
            d_obj = pd.to_datetime(sel_date)
            s_win = (d_obj - timedelta(days=14)).strftime("%Y-%m-%d")
            e_win = (d_obj + timedelta(days=6)).strftime("%Y-%m-%d")
            hist = df_all[(df_all["district"] == sel_dist) & (df_all["date"] >= s_win) & (df_all["date"] <= e_win)].sort_values("date")
            hist_chart = hist[["date", "prob_y_hazard_72h", "prob_y_surge_24h", "rain_1d"]].copy()
            hist_chart["72h Prob %"] = hist_chart["prob_y_hazard_72h"] * 100
            hist_chart["24h Prob %"] = hist_chart["prob_y_surge_24h"] * 100

            base_c = alt.Chart(hist_chart).encode(x=alt.X("date:N", title="Date"))
            bars = base_c.mark_bar(color="#90CAF9", opacity=0.65).encode(
                y=alt.Y("rain_1d:Q", title="Daily CHIRPS rain (mm)"),
                tooltip=["date", alt.Tooltip("rain_1d:Q", format=".1f")],
            )
            line = base_c.mark_line(color="#C62828", strokeWidth=2.5, point=True).encode(
                y=alt.Y("72h Prob %:Q", title="72h Surge/Flood Probability (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["date", alt.Tooltip("72h Prob %:Q", format=".1f"), alt.Tooltip("24h Prob %:Q", format=".1f")],
            )
            st.altair_chart(
                alt.layer(bars, line).resolve_scale(y="independent").properties(
                    height=310, title=f"{sel_dist}: 3-week rainfall & predicted 72h surge/flood probability"
                ),
                width="stretch",
            )

    else:
        st.info(
            "**Weather + Dam Screening Only (No Live CWC River Gauges):** Runs the calibrated `y_hazard_72h` XGBoost model "
            "using live Open-Meteo past-31d rainfall, current-hour soil moisture, and latest KSEB dam storage (`live.json`) "
            "with river inputs set to `NaN` (no CWC REST API exists). Note that without river gauges, offline model skill drops "
            "from `AP = 0.592` to `AP = 0.380` on 2023–2024 validation."
        )
        if st.button("Run live weather + dam screening now", type="primary", icon=":material/refresh:"):
            with st.spinner("Fetching Open-Meteo & KSEB dam status..."):
                res, om_err, dam_live, dam_source, dists = fetch_live_open_meteo_and_dams(json.dumps(centroids))
                now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
                now_iso = now_ist.strftime("%Y-%m-%dT%H:00")
                doy_now = now_ist.timetuple().tm_yday

                # Map live KSEB dam storage to districts
                dam_dist_pct = {d: [] for d in dists}
                dam_dist_hr = {d: [] for d in dists}
                dam_rows_tbl = []
                if dam_live and isinstance(dam_live.get("dams"), list):
                    for dm in dam_live["dams"]:
                        latest = dm.get("data", [{}])[0] if dm.get("data") else {}
                        dname = dm.get("name", "")
                        sp = str(latest.get("storagePercentage", "")).replace("%", "").strip()
                        wl = latest.get("waterLevel", "")
                        frl = dm.get("FRL", "")
                        dam_rows_tbl.append({
                            "Dam": dname, "FRL (m)": frl, "Water Level (m)": wl,
                            "Storage %": sp, "Spillway": latest.get("spillwayRelease"), "Red Level": dm.get("redLevel"),
                        })
                        try:
                            sp_f = float(sp)
                            hr_f = float(frl) - float(wl) if wl and frl else np.nan
                            for td in DAM_NAME_TO_DIST.get(dname, []):
                                dam_dist_pct[td].append(sp_f)
                                if pd.notna(hr_f):
                                    dam_dist_hr[td].append(hr_f)
                        except Exception:
                            pass

                if res is not None:
                    # Build real feature matrix with CWC river columns = NaN
                    topo_map = df_all.groupby("district")[["elevation", "slope", "hand", "twi"]].first().to_dict("index")
                    clf_h, coef_h, icpt_h = models["y_hazard_72h"]
                    rows_live = []
                    X_rows = []

                    for idx, dname in enumerate(dists):
                        dl = res[idx]["daily"]
                        times_d = dl["time"]
                        today_str = now_ist.strftime("%Y-%m-%d")
                        t_idx = times_d.index(today_str) if today_str in times_d else max(0, len(times_d) - 4)
                        rains = [float(x or 0.0) for x in dl["precipitation_sum"]]
                        et0s = [float(x or 3.5) for x in dl["et0_fao_evapotranspiration"]]
                        r1 = rains[t_idx]
                        r2 = sum(rains[max(0, t_idx - 1):t_idx + 1])
                        r3 = sum(rains[max(0, t_idx - 2):t_idx + 1])
                        r7 = sum(rains[max(0, t_idx - 6):t_idx + 1])
                        r14 = sum(rains[max(0, t_idx - 13):t_idx + 1])
                        r30 = sum(rains[max(0, t_idx - 29):t_idx + 1])
                        f3 = sum(rains[t_idx + 1:t_idx + 4])

                        # Current hour soil moisture (<= now_iso, NOT +4d forecast end!)
                        hr = res[idx]["hourly"]
                        htimes = hr["time"]
                        h_idx = max([i for i, t in enumerate(htimes) if t <= now_iso], default=0)
                        h_3d = max(0, h_idx - 72)
                        sm0_key = "soil_moisture_3_to_9cm"
                        sm_r_key = "soil_moisture_9_to_27cm"
                        sm_d_key = "soil_moisture_27_to_81cm"
                        sm0 = float(hr[sm0_key][h_idx] or 0.30)
                        sm0_prev = float(hr[sm0_key][h_3d] or sm0)
                        sm_root = float(hr[sm_r_key][h_idx] or 0.35)
                        sm_root_prev = float(hr[sm_r_key][h_3d] or sm_root)
                        sm_deep = float(hr[sm_d_key][h_idx] or 0.38)

                        ns = norm_stats[dname]
                        sm_rz = (sm_root - ns["sm_root_mean"]) / ns["sm_root_std"]
                        tp = topo_map[dname]
                        d_pct = float(max(dam_dist_pct[dname])) if dam_dist_pct[dname] else np.nan
                        d_hr = float(min(dam_dist_hr[dname])) if dam_dist_hr[dname] else np.nan

                        feat_dict = {
                            "rain_1d": r1, "rain_2d_sum": r2, "rain_3d_sum": r3, "rain_7d_sum": r7,
                            "rain_14d_sum": r14, "rain_30d_sum": r30, "rain_burst_ratio": r3 / (r30 + 1.0),
                            "rain_zscore": (r1 - ns["rain_mean"]) / ns["rain_std"],
                            "elevation": tp["elevation"], "slope": tp["slope"], "hand": tp["hand"], "twi": tp["twi"],
                            "sin_doy": np.sin(2 * np.pi * doy_now / 365.25), "cos_doy": np.cos(2 * np.pi * doy_now / 365.25),
                            "sm_0_7": sm0, "sm_7_28": sm_root, "sm_28_100": sm_root, "sm_100_255": sm_deep,
                            "sm_root_zscore": sm_rz, "sm_deep_zscore": (sm_deep - ns["sm_deep_mean"]) / ns["sm_deep_std"],
                            "sm_surface_rise_3d": sm0 - sm0_prev, "sm_root_rise_3d": sm_root - sm_root_prev,
                            "water_balance_1d": r1 - et0s[t_idx], "saturation_x_burst": max(0.0, sm_rz) * r3,
                            "dam_storage_pct_max": d_pct, "dam_headroom_min_m": d_hr,
                            "dam_alert_tier_max": np.nan if pd.isna(d_pct) else 0, "dam_spillway_sum": 0.0 if pd.notna(d_pct) else np.nan,
                            "river_rwl_z_max": np.nan, "river_rwl_z_mean": np.nan, "river_q_z_max": np.nan, "river_q_z_mean": np.nan,
                            "river_rwl_rise_1d": np.nan, "river_rwl_rise_3d": np.nan, "river_q_rise_1d": np.nan, "river_q_rise_3d": np.nan,
                        }
                        X_rows.append(feat_dict)
                        rows_live.append({
                            "District": dname, "Today Rain (mm)": round(r1, 1), "3d Rain (mm)": round(r3, 1),
                            "30d Rain (mm)": round(r30, 1), "Next-72h Forecast (mm)": round(f3, 1),
                            "Current Soil (27–81cm)": round(sm_deep, 3), "Dam Max %": round(d_pct, 1) if pd.notna(d_pct) else np.nan,
                            "Sensor Confidence": "Low (CWC Gauges Offline)",
                        })

                    X_live_df = pd.DataFrame(X_rows)[EXP_FEATS].astype(float)
                    probs_live = apply_platt(clf_h.predict_proba(X_live_df)[:, 1], coef_h, icpt_h)
                    out_live = pd.DataFrame(rows_live)
                    out_live["72h Model Prob % (No Rivers)"] = (probs_live * 100).round(1)
                    out_live["Screening Tier"] = [risk_tier(p)[0] for p in probs_live]
                    st.dataframe(out_live.sort_values("72h Model Prob % (No Rivers)", ascending=False), hide_index=True, width="stretch")
                else:
                    st.warning(f"Live Open-Meteo API temporarily unavailable ({om_err}); showing KSEB dam monitor below.")

                if dam_rows_tbl:
                    st.subheader(f"KSEB dam monitor ({dam_source}, updated: {dam_live.get('lastUpdate', 'Unknown')})", anchor=False)
                    st.dataframe(pd.DataFrame(dam_rows_tbl), hide_index=True, width="stretch")


# =====================================================================
# TAB 2: ILLUSTRATIVE CONTINGENCY SENSITIVITY SIMULATOR
# =====================================================================
with tab2:
    st.subheader("Illustrative Contingency Sensitivity Simulator", anchor=False)
    st.info(
        "**Illustrative Only:** Allows DDMA officers to explore how the calibrated XGBoost models respond when rain, soil wetness, "
        "or CWC river gauges change relative to a seeded day. Intermediate rolling rain windows (`2d`, `7d`, `14d`) are clamped monotonically "
        "to preserve order; dam headroom stays at the seeded day value unless entered explicitly."
    )

    c_w1, c_w2 = st.columns(2)
    with c_w1:
        w_dist = st.selectbox("District", sorted(df_all["district"].unique()), index=sorted(df_all["district"].unique()).index("Wayanad"))
    sub_w = df_all[df_all["district"] == w_dist].sort_values("date")
    w_dates = sub_w["date"].tolist()
    default_wd = "2024-07-29" if "2024-07-29" in w_dates else w_dates[-1]
    with c_w2:
        w_date = st.selectbox("Seed values from historical date", w_dates, index=w_dates.index(default_wd))

    seed = sub_w[sub_w["date"] == w_date].iloc[0]
    ns_w = norm_stats[w_dist]

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown("**Rainfall inputs (CHIRPS scale)**")
        in_r1 = st.slider("Today's rain (mm)", 0.0, 250.0, float(seed["rain_1d"]))
        in_r3 = st.slider("3-day rain sum (mm)", 0.0, 450.0, float(seed["rain_3d_sum"]))
        in_r30 = st.slider("30-day monsoon buildup (mm)", 0.0, 1500.0, float(seed["rain_30d_sum"]))

    with col_s2:
        st.markdown("**Soil moisture (ERA5-Land)**")
        in_sm_root = st.slider("Root-zone soil moisture (28–100 cm)", 0.10, 0.55, float(seed["sm_28_100"]), step=0.005)
        in_sm_deep = st.slider("Deep soil moisture (100–255 cm)", 0.15, 0.55, float(seed["sm_100_255"]), step=0.005)
        in_sm_rise = st.slider("3-day root wetting change", -0.05, 0.12, float(seed["sm_root_rise_3d"]) if pd.notna(seed["sm_root_rise_3d"]) else 0.01, step=0.005)

    with col_s3:
        st.markdown("**CWC river sensors & KSEB dams**")
        sensor_online = st.checkbox("CWC river gauges online", value=bool(seed["has_river_sensor"]))
        if sensor_online:
            def_rwl = float(seed["river_rwl_z_max"]) if pd.notna(seed["river_rwl_z_max"]) else 1.0
            def_q = float(seed["river_q_z_max"]) if pd.notna(seed["river_q_z_max"]) else 1.0
            in_rwl = st.slider("CWC river water level (Z-score)", -2.0, 8.0, float(np.clip(def_rwl, -2.0, 8.0)), step=0.1)
            in_q = st.slider("CWC river discharge (Z-score)", -2.0, 10.0, float(np.clip(def_q, -2.0, 10.0)), step=0.1)
            in_rise = st.slider("3-day river level rise (delta Z)", -2.0, 6.0, float(np.clip(seed["river_rwl_rise_3d"] if pd.notna(seed["river_rwl_rise_3d"]) else 0.5, -2.0, 6.0)), step=0.1)
        else:
            in_rwl = in_q = in_rise = np.nan
            st.warning("River inputs set to NaN (sensor offline simulation).")

        has_dam = w_dist in DAM_DISTRICTS and pd.notna(seed["dam_storage_pct_max"])
        if has_dam:
            in_dam = st.slider("Tracked KSEB dam storage (% full)", 10.0, 100.0, float(np.clip(seed["dam_storage_pct_max"], 10.0, 100.0)))
            in_hr = float(seed["dam_headroom_min_m"]) if pd.notna(seed["dam_headroom_min_m"]) else np.nan
        else:
            in_dam = np.nan
            in_hr = np.nan

    row_x = seed[FEATURES_FULL].copy()
    row_x["rain_1d"] = in_r1
    row_x["rain_2d_sum"] = min(in_r3, max(in_r1, float(seed["rain_2d_sum"])))
    row_x["rain_3d_sum"] = in_r3
    row_x["rain_7d_sum"] = max(in_r3, float(seed["rain_7d_sum"]))
    row_x["rain_14d_sum"] = max(in_r3, float(seed["rain_14d_sum"]))
    row_x["rain_30d_sum"] = max(in_r3, in_r30)
    row_x["rain_burst_ratio"] = in_r3 / (max(in_r3, in_r30) + 1.0)
    row_x["rain_zscore"] = (in_r1 - ns_w["rain_mean"]) / ns_w["rain_std"]
    row_x["water_balance_1d"] = in_r1 - float(seed["era5_et0"] if pd.notna(seed["era5_et0"]) else 3.5)
    row_x["sm_28_100"] = in_sm_root
    row_x["sm_100_255"] = in_sm_deep
    row_x["sm_root_rise_3d"] = in_sm_rise
    row_x["sm_root_zscore"] = (in_sm_root - ns_w["sm_root_mean"]) / ns_w["sm_root_std"]
    row_x["sm_deep_zscore"] = (in_sm_deep - ns_w["sm_deep_mean"]) / ns_w["sm_deep_std"]
    row_x["saturation_x_burst"] = max(0.0, row_x["sm_root_zscore"]) * in_r3

    if sensor_online:
        row_x["river_rwl_z_max"] = in_rwl
        row_x["river_rwl_z_mean"] = in_rwl * 0.85
        row_x["river_q_z_max"] = in_q
        row_x["river_q_z_mean"] = in_q * 0.85
        row_x["river_rwl_rise_3d"] = in_rise
    else:
        for c in ["river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
                  "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d"]:
            row_x[c] = np.nan

    if has_dam:
        row_x["dam_storage_pct_max"] = in_dam
        row_x["dam_headroom_min_m"] = in_hr

    X_live = pd.DataFrame([row_x])[EXP_FEATS].astype(float)
    preds = {
        k: float(apply_platt(clf.predict_proba(X_live[clf.get_booster().feature_names or EXP_FEATS])[:, 1], coef, icpt)[0])
        for k, (clf, coef, icpt) in models.items()
    }
    tier_w, act_w, _ = risk_tier(preds["y_hazard_72h"])
    sv_w = explainer.shap_values(X_live)[0]

    st.divider()
    with st.container(horizontal=True):
        st.metric("Next-24h CWC Surge Prob", f"{preds['y_surge_24h']*100:.1f}%")
        st.metric("Next-72h CWC Surge Prob", f"{preds['y_surge_72h']*100:.1f}%")
        st.metric("Next-72h Surge/Flood Prob", f"{preds['y_hazard_72h']*100:.1f}%", delta=tier_w)

    r_l, r_r = st.columns([1.0, 1.1])
    with r_l:
        row_sim = pd.Series({
            "district": w_dist, "prob_y_hazard_72h": preds["y_hazard_72h"],
            "active_rwl_gauges": 1 if sensor_online else 0, "active_q_gauges": 1 if sensor_online else 0,
            "dam_storage_pct_max": in_dam, "dam_headroom_min_m": in_hr,
        })
        _, actions_w, conf_w = build_officer_guidance(row_sim, sv_w, EXP_FEATS)
        with st.container(border=True):
            st.markdown(f"**Tier ({tier_w}):** {act_w}")
            st.markdown(f"**Sensor confidence:** {conf_w}")
            for a in actions_w[1:]:
                st.markdown(f"- {a}")
    with r_r:
        df_sh = pd.DataFrame({
            "Factor": [PLAIN_LABELS.get(f, f) for f in EXP_FEATS], "Impact": sv_w,
        }).assign(abs_v=lambda d: d["Impact"].abs()).sort_values("abs_v", ascending=False).head(8)
        ch_sh = alt.Chart(df_sh).mark_bar().encode(
            y=alt.Y("Factor:N", sort="-x", title=""),
            x=alt.X("Impact:Q", title="SHAP push (+ raises risk, - lowers risk)"),
            color=alt.condition(alt.datum.Impact > 0, alt.value("#C62828"), alt.value("#1565C0")),
            tooltip=["Factor", alt.Tooltip("Impact:Q", format="+.3f")],
        ).properties(height=260, title="Illustrative live SHAP breakdown")
        st.altair_chart(ch_sh, width="stretch")


# =====================================================================
# TAB 3: PATTERNS & CORRELATIONS EXPLORER
# =====================================================================
with tab3:
    st.subheader("Data-driven patterns & correlations (2018–2024)", anchor=False)
    p1, p2 = st.columns([1.05, 1.0])
    with p1:
        st.markdown("**Pearson correlations with Next-72h CWC River Surge**")
        corr_s = t_corr["y_surge_72h"].drop(["y_surge_72h", "y_hazard_72h", "y_surge_24h"], errors="ignore").reset_index()
        corr_s.columns = ["Feature", "Pearson_r"]
        corr_s["Label"] = corr_s["Feature"].map(lambda k: PLAIN_LABELS.get(k, k))
        corr_s = corr_s.sort_values("Pearson_r", ascending=False)
        ch_c = alt.Chart(corr_s).mark_bar().encode(
            y=alt.Y("Label:N", sort="-x", title=""),
            x=alt.X("Pearson_r:Q", title="Correlation with Next-72h River Surge (r)"),
            color=alt.condition(alt.datum.Pearson_r > 0, alt.value("#1565C0"), alt.value("#9E9E9E")),
            tooltip=["Label", alt.Tooltip("Pearson_r:Q", format=".3f")],
        ).properties(height=360)
        st.altair_chart(ch_c, width="stretch")

    with p2:
        st.markdown("**Soil moisture decorrelation & key ablation insight**")
        with st.container(border=True):
            st.markdown(
                "- **ERA5-Land vs Old API Proxy:** Deep soil (`sm_100_255`, `r = 0.34`) and root-zone soil (`sm_28_100`, `r = 0.56`) "
                "are far less collinear with 30-day rainfall than the old CHIRPS API proxy (`r = 0.94`).\n"
                "- **When Soil Moisture & Dams Matter Most:** Without river gauges, adding ERA5 SM + KSEB dams lifts 24h AP from `0.242` to `0.397` (`+0.155`). "
                "Once CWC river gauges are present (`AP = 0.739`), SM + Dams add negligible/marginal extra gain (`0.731` at 24h, `0.611` at 72h surge)."
            )
        st.markdown("**Top Global SHAP Drivers (`y_hazard_72h` on 2023–2024 Test)**")
        top_sh = t_shap.head(8).copy()
        top_sh["Factor"] = top_sh["feature"].map(lambda f: PLAIN_LABELS.get(f, f))
        st.dataframe(top_sh[["Factor", "mean_abs_shap"]].rename(columns={"mean_abs_shap": "Mean |SHAP|"}).round(3), hide_index=True, width="stretch")

    st.subheader("District hazard profiles (2018–2024)", anchor=False)
    pat_view = t_pat[[
        "district", "base_rate_pct", "rwl_coverage_pct", "has_kseb_dams",
        "median_3d_rain_on_hazard_mm", "median_3d_rain_normal_mm", "hazard_rate_when_rain3d_100_wet_pct",
    ]].rename(columns={
        "district": "District", "base_rate_pct": "Hazard Days %", "rwl_coverage_pct": "CWC RWL Coverage %",
        "has_kseb_dams": "KSEB Major Dams", "median_3d_rain_on_hazard_mm": "Median 3d Rain on Events (mm)",
        "median_3d_rain_normal_mm": "Median 3d Rain Normal (mm)", "hazard_rate_when_rain3d_100_wet_pct": "Event Rate if 3d>=100mm & Wet Soil (%)",
    })
    st.dataframe(pat_view, hide_index=True, width="stretch")


# =====================================================================
# TAB 4: TRUSTWORTHINESS, 5-WAY ABLATION & AUDIT
# =====================================================================
with tab4:
    st.subheader("Zero-leakage evaluation on unseen 2023–2024 monsoon years", anchor=False)
    st.caption(
        "Train: 2018–2021 (20,454 rows) | Platt Calibration: 2022 (5,110 rows) | Out-of-Time Test: 2023–2024 (10,220 rows for 24h; 10,192 for 72h). "
        "All PR-AUC figures use exact Average Precision (`average_precision_score`)."
    )

    with st.container(horizontal=True):
        st.metric("Next-24h River Surge AP", "0.731", "vs 0.398 Persistence / 0.242 Rain+Terrain")
        st.metric("Next-24h ROC-AUC", "0.973", "Brier = 0.0173 (vs 0.0274 Persistence)")
        st.metric("Next-72h Hazard AP", "0.592", "vs 0.310 Persistence / 0.244 Rain+Terrain")
        st.metric("24h New-Onset AP", "0.343", "Recall 23.6% @ 50.0% Prec (th=0.392)")

    st.markdown("**5-Way Ablation & Benchmarks (`phase2_ablation_5way.csv`, 2023–2024 Out-of-Time Test)**")
    st.dataframe(t_abl[["target", "model", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]], hide_index=True, width="stretch")

    st.markdown("**New-Onset Surge Evaluation (`phase2_onset_metrics.csv`, days NOT surging on day t -> Persistence Recall = 0%)**")
    st.dataframe(t_on[["target", "model", "pos_test", "threshold", "pr_auc", "roc_auc", "recall", "precision", "f1"]], hide_index=True, width="stretch")

    fig_c1, fig_c2 = st.columns(2)
    with fig_c1:
        st.image(os.path.join(FIG_DIR, "phase2_fig1_model_lift.png"), caption="5-Way Ablation AP (2023–2024 Unseen Test)", width="stretch")
        st.image(os.path.join(FIG_DIR, "phase2_fig3_calibration_patterns.png"), caption="Calibration Reliability Curve (2023–2024 Unseen Test)", width="stretch")
    with fig_c2:
        st.image(os.path.join(FIG_DIR, "phase2_fig4_july2024_wayanad_kerala.png"), caption="July–Aug 2024 Out-of-Time CWC River Surge Replay (Does not predict landslides)", width="stretch")

    with st.expander("Documented CWC Datum Corrections (`station_datum_shifts.csv`) & Methodological Limitations"):
        st.markdown(
            "- **Separate Experiments (Not Directly Comparable):** This 2018–2024 Phase 2 experiment evaluates XGBoost on gauge-defined CWC river surges (`91.8%` involving datum-invariant Q) plus IFI v3.0 floods (`IFI adds 11 positives in 2023 and 0 in 2024`). It does **not** include the Stage 1 LSTM from the 2018–2021 KSDMA feasibility baseline (`PR-AUC = 0.0471`).\n"
            "- **Post-Test Audit Correction:** Initial causal regime detrending clipped multi-day floods (e.g., Pathanamthitta Aug 16–19, 2018); replaced after inspecting 2023–2024 outputs with the explicit station datum-offset table below.\n"
            "- **Data & Latency Limits:** Evaluation uses same-day observed CHIRPS, ERA5-Land, and CWC inputs. Missing gauges default to non-surge when neither active Q nor RWL crosses threshold. Kerala SW telemetry was excluded due to its 2023 blackout and ultrasonic bridge-clearance inversions."
        )
        st.dataframe(t_shifts, hide_index=True, width="stretch")
        st.markdown("**Reference: Original 2018–2021 KSDMA Feasibility Baseline (`stage2_xgboost_metrics.csv`)**")
        st.dataframe(t_old_xgb[["model", "num_features", "macro_f1", "risk3_recall", "binary_disaster_pr_auc", "dedicated_head_pr_auc"]], hide_index=True, width="stretch")
