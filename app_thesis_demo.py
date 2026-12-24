"""
app_thesis_demo.py
------------------
Kerala DDMA Flood Decision-Support & Feasibility System (2018–2024)
Simple, honest, calibrated multi-source decision console powered by:
- CHIRPS Daily Rain + rolling monsoon buildup
- Open-Meteo ERA5-Land Root-Zone & Deep Soil Moisture (plus optional live 7-day forecast)
- CWC (Basin-031 + Basin-009 Cauvery) & Kerala SW datum-cleaned river sensors (66 RWL + 40 Q stations)
- KSEB 18 Major Dam storage & alert headroom (Aug 2020 – present)
- Plotted 3-stage DDMA workflow: (1) Daily Decision Console, (2) What-If Tester,
  (3) Patterns & Correlations, (4) Trustworthiness & Audit
"""

import json
import os
import urllib.request
from datetime import datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="Kerala Flood DDMA Decision Console",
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
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum",
]

PLAIN_LABELS = {
    "rain_30d_sum": "30-day monsoon rain buildup",
    "rain_14d_sum": "14-day recent rainfall",
    "rain_7d_sum": "7-day cumulative rain",
    "rain_3d_sum": "3-day short-burst rain",
    "rain_2d_sum": "2-day heavy burst rain",
    "rain_1d": "Today's rainfall",
    "rain_burst_ratio": "Flash-burst ratio (3d / 30d)",
    "rain_zscore": "Unusual daily rain anomaly",
    "sm_0_7": "Topsoil wetness (0–7 cm)",
    "sm_7_28": "Shallow soil moisture (7–28 cm)",
    "sm_28_100": "Root-zone saturation (28–100 cm)",
    "sm_100_255": "Deep groundwater soil saturation (1–2.5 m)",
    "sm_root_zscore": "Abnormal root-zone wetness",
    "sm_deep_zscore": "Abnormal deep soil wetness",
    "sm_surface_rise_3d": "3-day topsoil wetting jump",
    "sm_root_rise_3d": "3-day root-zone wetting jump",
    "water_balance_1d": "Daily water excess (Rain minus ET)",
    "saturation_x_burst": "Wet ground x heavy rain interaction",
    "river_rwl_z_max": "Peak river water level anomaly",
    "river_rwl_z_mean": "Average district river level anomaly",
    "river_q_z_max": "Peak river discharge flow",
    "river_q_z_mean": "Average district river discharge",
    "river_rwl_rise_1d": "24h river water level rise",
    "river_rwl_rise_3d": "3-day river water level rise",
    "river_q_rise_1d": "24h discharge surge",
    "river_q_rise_3d": "3-day discharge surge",
    "dam_storage_pct_max": "Dam storage (% full)",
    "dam_headroom_min_m": "Dam flood cushion remaining (m)",
    "dam_alert_tier_max": "Dam alert stage (Blue/Orange/Red)",
    "dam_spillway_sum": "Active dam spillway release",
    "elevation": "District terrain elevation",
    "slope": "Hillslope steepness",
    "hand": "Height above drainage",
    "twi": "Terrain wetness tendency",
    "sin_doy": "Monsoon season timing (sin)",
    "cos_doy": "Monsoon season timing (cos)",
}

DAM_DISTRICTS = {"Idukki", "Ernakulam", "Pathanamthitta", "Alappuzha", "Thrissur", "Wayanad", "Kozhikode"}


def risk_tier(prob: float) -> tuple[str, str, str]:
    """Return (Tier Name, Short Action, Hex Color)."""
    if prob >= 0.60:
        return ("CRITICAL", "Evacuate flood-prone zones & open relief camps", "#C62828")
    if prob >= 0.35:
        return ("ALERT", "Deploy rescue/pump crews & monitor upstream dams/rivers", "#EF6C00")
    if prob >= 0.15:
        return ("WATCH", "Clear local storm drains & put field teams on standby", "#F9A825")
    return ("NORMAL", "Routine monitoring", "#2E7D32")


def apply_platt(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    z = coef * logit + intercept
    return 1.0 / (1.0 + np.exp(-z))


@st.cache_resource
def load_phase2_models():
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
def load_phase2_data():
    df = pd.read_parquet(os.path.join(DATA_DIR, "phase2_scored_2018_2024.parquet"))
    with open(os.path.join(DATA_DIR, "kerala_district_centroids.json"), encoding="utf-8") as f:
        centroids = json.load(f)
    t_met = pd.read_csv(os.path.join(TBL_DIR, "phase2_model_metrics.csv"))
    t_on = pd.read_csv(os.path.join(TBL_DIR, "phase2_onset_metrics.csv"))
    t_pat = pd.read_csv(os.path.join(TBL_DIR, "phase2_district_patterns.csv"))
    t_corr = pd.read_csv(os.path.join(TBL_DIR, "phase2_feature_correlations.csv"), index_col=0)
    t_shap = pd.read_csv(os.path.join(TBL_DIR, "phase2_shap_importance.csv"))
    t_old_xgb = pd.read_csv(os.path.join(TBL_DIR, "stage2_xgboost_metrics.csv"))
    return df, centroids, t_met, t_on, t_pat, t_corr, t_shap, t_old_xgb


@st.cache_data(ttl=900)
def fetch_live_open_meteo_and_dams(centroids_json: str):
    """Fetch live Open-Meteo 7-day forecast + past 30d weather/soil + cached/live KSEB dam status."""
    centroids = json.loads(centroids_json)
    dists = sorted(centroids.keys())
    lats = ",".join(str(centroids[d]["lat"]) for d in dists)
    lons = ",".join(str(centroids[d]["lon"]) for d in dists)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&past_days=31&forecast_days=4"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&hourly=soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,soil_moisture_28_to_100cm,soil_moisture_81_to_243cm"
        "&timezone=Asia/Kolkata"
    )
    # Fallback cleanly if soil_moisture_81_to_243cm is named differently in forecast API
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            res = json.loads(r.read().decode("utf-8"))
    except Exception:
        url2 = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
            "&past_days=31&forecast_days=4"
            "&daily=precipitation_sum,et0_fao_evapotranspiration"
            "&hourly=soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm,soil_moisture_27_to_81cm"
            "&timezone=Asia/Kolkata"
        )
        req = urllib.request.Request(url2, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            res = json.loads(r.read().decode("utf-8"))

    # Parse live KSEB dams (GitHub raw -> fallback local cache)
    dam_live = None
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

    return res, dam_live, dists


def build_officer_guidance(row: pd.Series, shap_vals: np.ndarray, feats: list[str]) -> tuple[list[str], list[str], str]:
    """Convert raw SHAP values and sensor availability into simple, honest DDMA guidance."""
    pairs = sorted(zip(feats, shap_vals), key=lambda x: x[1], reverse=True)
    pos_drivers = [(f, v) for f, v in pairs if v > 0.03][:3]
    reasons = [f"**{PLAIN_LABELS.get(f, f)}** (impact `+{v:.2f}`)" for f, v in pos_drivers]
    if not reasons:
        reasons = ["No strong flood escalation signals right now."]

    actions = []
    prob = float(row.get("prob_y_hazard_72h", 0.0))
    tier, default_act, _ = risk_tier(prob)
    actions.append(f"**Readiness tier ({tier}):** {default_act}.")

    has_river = (int(row.get("active_rwl_gauges", 0)) + int(row.get("active_q_gauges", 0))) > 0
    if not has_river:
        conf = "Low — River Gauge Missing Today"
        actions.append("**Blind-spot safeguard:** No active CWC/Kerala-SW gauge reading on this day. Inspect local streams and urban storm drains directly.")
    elif int(row.get("active_rwl_gauges", 0)) == 0:
        conf = "Medium — Discharge Only (No Stage Sensor)"
        actions.append("**Sensor note:** Relying on daily discharge (`Q`) without hourly water level (`RWL`). Verify bridge clearances manually.")
    else:
        conf = f"High ({int(row.get('active_rwl_gauges', 0))} RWL + {int(row.get('active_q_gauges', 0))} Q gauges active)"

    dist_name = str(row.get("district", ""))
    if dist_name in DAM_DISTRICTS:
        st_pct = row.get("dam_storage_pct_max", np.nan)
        hr_m = row.get("dam_headroom_min_m", np.nan)
        if pd.notna(st_pct):
            if st_pct >= 85 or (pd.notna(hr_m) and hr_m <= 2.0):
                actions.append(f"**Dam alert:** Upstream dam at `{st_pct:.1f}%` storage (`{hr_m:.2f} m` to FRL). Coordinate with KSEB before gate releases.")
            else:
                actions.append(f"**Dam cushion:** Upstream KSEB dams at `{st_pct:.1f}%` storage (`{hr_m:.2f} m` headroom).")
        else:
            actions.append("**Dam note:** Upstream dams govern downstream rivers, but live spillway schedule is not in feed — check KSEB bulletin.")
    else:
        actions.append("**Unregulated flash/drainage note:** No major KSEB storage dams buffer runoff here; urban drain blockages and short cloudbursts can spike water quickly.")

    if float(row.get("slope", 0.0)) >= 11.0 and float(row.get("rain_3d_sum", 0.0)) >= 60.0:
        actions.append("**Steep terrain check:** High hillslope gradient + heavy 3-day rain (`>=60 mm`). Monitor landslide-prone wards alongside river flooding.")

    return reasons, actions, conf


models, explainer = load_phase2_models()
df_all, centroids, t_met, t_on, t_pat, t_corr, t_shap, t_old_xgb = load_phase2_data()

st.title("Kerala Flood DDMA Decision & Risk-Pattern Console", anchor=False)
st.caption(
    "Honest, calibrated flood decision-support across all 14 Kerala districts (2018–2024 CHIRPS rain, "
    "Open-Meteo ERA5-Land soil moisture, 66 river stage + 40 discharge gauges, and 18 KSEB dams)."
)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/flood: Daily decision console",
    ":material/tune: What-if scenario tester",
    ":material/analytics: Patterns & correlations",
    ":material/fact_check: Trustworthiness & audit",
])

# =====================================================================
# TAB 1: SIMPLE DDMA DAILY DECISION CONSOLE
# =====================================================================
with tab1:
    mode = st.segmented_control(
        "Console mode",
        ["Historical & case-study dates (2018–2024)", "Live weather + dam outlook (Open-Meteo & KSEB)"],
        default="Historical & case-study dates (2018–2024)",
        key="console_mode",
    )

    if mode == "Historical & case-study dates (2018–2024)":
        presets = {
            "2024-07-29 (Wayanad / North Kerala — Unseen 2024 Test)": "2024-07-29",
            "2024-07-16 (July 2024 Monsoon Peak — Unseen Test)": "2024-07-16",
            "2023-07-04 (July 2023 Floods — Unseen Test)": "2023-07-04",
            "2022-08-02 (Aug 2022 Floods — Calib Year)": "2022-08-02",
            "2021-10-16 (Oct 2021 Kottayam / Idukki Flash Event)": "2021-10-16",
            "2019-08-08 (Aug 2019 Malappuram / Wayanad)": "2019-08-08",
            "2018-08-15 (Aug 2018 Kerala Mega-Flood Peak)": "2018-08-15",
        }
        c_top1, c_top2 = st.columns([1.4, 1.0])
        with c_top1:
            preset_choice = st.selectbox("Quick-jump to major disaster date", list(presets.keys()))
        with c_top2:
            avail_dates = sorted(df_all["date"].unique())
            preset_dt = presets[preset_choice]
            sel_date = st.select_slider(
                "Or inspect any calendar date (2018–2024)",
                options=avail_dates,
                value=preset_dt if preset_dt in avail_dates else avail_dates[-1],
            )

        day_df = df_all[df_all["date"] == sel_date].copy()
        part_label = str(day_df["eval_partition"].iloc[0])
        day_df["Tier"] = [risk_tier(p)[0] for p in day_df["prob_y_hazard_72h"]]
        day_df["Action"] = [risk_tier(p)[1] for p in day_df["prob_y_hazard_72h"]]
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
            st.metric("Selected date", sel_date, help=f"Evaluation split: {part_label}")
            st.metric("Data split", part_label)
            st.metric("Critical districts (>=60%)", f"{n_crit} / 14")
            st.metric("Alert districts (35–59%)", f"{n_alert} / 14")
            st.metric("Watch districts (15–34%)", f"{n_watch} / 14")
            st.metric("Highest-risk district", top_dist, f"{day_df.iloc[0]['prob_y_hazard_72h']*100:.0f}% (72h)")

        left_state, right_state = st.columns([1.45, 1.0])
        with left_state:
            st.subheader("All 14 districts ranked by 72h flood risk", anchor=False)
            tbl = pd.DataFrame({
                "District": day_df["district"],
                "Tier": day_df["Tier"],
                "72h Hazard %": (day_df["prob_y_hazard_72h"] * 100).round(1),
                "24h Surge %": (day_df["prob_y_surge_24h"] * 100).round(1),
                "3d Rain (mm)": day_df["rain_3d_sum"].round(1),
                "30d Rain (mm)": day_df["rain_30d_sum"].round(0),
                "Root Soil (m³/m³)": day_df["sm_28_100"].round(3),
                "River Level Z": day_df["river_rwl_z_max"].round(2),
                "Discharge Z": day_df["river_q_z_max"].round(2),
                "Dam %": day_df["dam_storage_pct_max"].round(1),
                "Gauges Active": day_df["active_rwl_gauges"] + day_df["active_q_gauges"],
            })
            st.dataframe(tbl, hide_index=True, width="stretch")

        with right_state:
            st.subheader("District risk map", anchor=False)
            st.map(day_df, latitude="lat", longitude="lon", color="Color", size="map_size", zoom=6)
            st.caption("Red = Critical (>=60%) | Orange = Alert (35–59%) | Yellow = Watch (15–34%) | Green = Normal")

        st.divider()
        st.subheader("District officer brief & plain-English explanation", anchor=False)
        sel_dist = st.selectbox(
            "Inspect district guidance for selected date",
            day_df["district"].tolist(),
            index=0,
        )
        row_d = day_df[day_df["district"] == sel_dist].iloc[0]
        sv_d = explainer.shap_values(day_df[day_df["district"] == sel_dist][FEATURES_FULL])[0]
        reasons, actions, conf = build_officer_guidance(row_d, sv_d, FEATURES_FULL)

        g1, g2 = st.columns([1.0, 1.15])
        with g1:
            with st.container(border=True):
                tier_d, _, _ = risk_tier(float(row_d["prob_y_hazard_72h"]))
                st.markdown(f"### {sel_dist} — **{tier_d}** (`{row_d['prob_y_hazard_72h']*100:.1f}%` 72h risk)")
                st.markdown(f"**Sensor confidence:** {conf}")
                st.markdown("**Why the model flagged this district:**")
                for r in reasons:
                    st.markdown(f"- {r}")
                st.markdown("**Recommended DDMA actions:**")
                for a in actions:
                    st.markdown(f"- {a}")

        with g2:
            # 21-day context timeline around selected date
            d_obj = pd.to_datetime(sel_date)
            s_win = (d_obj - timedelta(days=14)).strftime("%Y-%m-%d")
            e_win = (d_obj + timedelta(days=6)).strftime("%Y-%m-%d")
            hist = df_all[(df_all["district"] == sel_dist) & (df_all["date"] >= s_win) & (df_all["date"] <= e_win)].sort_values("date")
            hist_chart = hist[["date", "prob_y_hazard_72h", "prob_y_surge_24h", "rain_1d"]].copy()
            hist_chart["72h Risk %"] = hist_chart["prob_y_hazard_72h"] * 100
            hist_chart["24h Surge %"] = hist_chart["prob_y_surge_24h"] * 100

            base_c = alt.Chart(hist_chart).encode(x=alt.X("date:N", title="Date"))
            bars = base_c.mark_bar(color="#90CAF9", opacity=0.65).encode(
                y=alt.Y("rain_1d:Q", title="Daily rain (mm)"),
                tooltip=["date", alt.Tooltip("rain_1d:Q", format=".1f")],
            )
            line = base_c.mark_line(color="#C62828", strokeWidth=2.5, point=True).encode(
                y=alt.Y("72h Risk %:Q", title="72h Hazard Probability (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["date", alt.Tooltip("72h Risk %:Q", format=".1f"), alt.Tooltip("24h Surge %:Q", format=".1f")],
            )
            st.altair_chart(
                alt.layer(bars, line).resolve_scale(y="independent").properties(
                    height=300,
                    title=f"{sel_dist}: 3-week rainfall & 72h risk trajectory",
                ),
                width="stretch",
            )

    else:
        # LIVE WEATHER & KSEB DAM CHECK (Honest limits clearly disclosed)
        st.info(
            "**Live operational disclaimer:** Rainfall (past 30 days + next 72h outlook), root-zone soil moisture (Open-Meteo), "
            "and KSEB dam storage (`live.json`) update automatically. Live automated CWC river water levels are not publicly available via REST API; "
            "enter local gauge stage in **Tab 2** if flooding is reported on the ground."
        )
        if st.button("Fetch live Open-Meteo & KSEB dam status now", type="primary", icon=":material/refresh:"):
            with st.spinner("Fetching live weather & dam levels..."):
                res, dam_live, dists = fetch_live_open_meteo_and_dams(json.dumps(centroids))
                rows_live = []
                for idx, dname in enumerate(dists):
                    dl = res[idx]["daily"]
                    rains = [float(x or 0.0) for x in dl["precipitation_sum"]]
                    # Today index is len - 4 (since forecast_days=4 -> today + 3 forecast days)
                    t_idx = max(0, len(rains) - 4)
                    r1 = rains[t_idx]
                    r3 = sum(rains[max(0, t_idx - 2):t_idx + 1])
                    r30 = sum(rains[max(0, t_idx - 29):t_idx + 1])
                    f3 = sum(rains[t_idx + 1:t_idx + 4])
                    hr = res[idx]["hourly"]
                    sm_key = next((k for k in hr if "28_to_100" in k or "27_to_81" in k), None)
                    sm_val = float(pd.Series(hr[sm_key]).dropna().iloc[-1]) if sm_key else 0.35
                    rows_live.append({
                        "District": dname,
                        "Today Rain (mm)": round(r1, 1),
                        "3-Day Rain (mm)": round(r3, 1),
                        "30-Day Rain (mm)": round(r30, 1),
                        "Next-72h Forecast (mm)": round(f3, 1),
                        "Current Root Soil": round(sm_val, 3),
                        "Watch Trigger": "ALERT" if (r3 >= 100 or f3 >= 100) else ("WATCH" if r3 >= 50 else "NORMAL"),
                    })
                st.dataframe(pd.DataFrame(rows_live).sort_values("Next-72h Forecast (mm)", ascending=False), hide_index=True, width="stretch")

                if dam_live and isinstance(dam_live.get("dams"), list):
                    st.subheader(f"Live KSEB dam monitor (Updated: {dam_live.get('lastUpdate', 'Unknown')})", anchor=False)
                    d_rows = []
                    for dm in dam_live["dams"]:
                        latest = dm.get("data", [{}])[0] if dm.get("data") else {}
                        d_rows.append({
                            "Dam": dm.get("name"),
                            "FRL (m)": dm.get("FRL"),
                            "Water Level (m)": latest.get("waterLevel"),
                            "Storage %": latest.get("storagePercentage"),
                            "Spillway Release": latest.get("spillwayRelease"),
                            "Red Level (m)": dm.get("redLevel"),
                        })
                    st.dataframe(pd.DataFrame(d_rows), hide_index=True, width="stretch")


# =====================================================================
# TAB 2: SIMPLE WHAT-IF CONTINGENCY TESTER
# =====================================================================
with tab2:
    st.subheader("Live Contingency & What-If Simulator", anchor=False)
    st.caption(
        "Test how the calibrated XGBoost models respond if heavy rain arrives on wet soil, "
        "or if local river gauges rise / go offline."
    )

    c_w1, c_w2 = st.columns(2)
    with c_w1:
        w_dist = st.selectbox("District", sorted(df_all["district"].unique()), index=sorted(df_all["district"].unique()).index("Wayanad"))
    sub_w = df_all[df_all["district"] == w_dist].sort_values("date")
    w_dates = sub_w["date"].tolist()
    default_wd = "2024-07-29" if "2024-07-29" in w_dates else w_dates[-1]
    with c_w2:
        w_date = st.selectbox("Seed values from historical day", w_dates, index=w_dates.index(default_wd))

    seed = sub_w[sub_w["date"] == w_date].iloc[0]

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown("**Rainfall conditions**")
        in_r1 = st.slider("Today's rain (mm)", 0.0, 250.0, float(seed["rain_1d"]))
        in_r3 = st.slider("3-day rain sum (mm)", 0.0, 450.0, float(seed["rain_3d_sum"]))
        in_r30 = st.slider("30-day monsoon rain buildup (mm)", 0.0, 1500.0, float(seed["rain_30d_sum"]))

    with col_s2:
        st.markdown("**Soil wetness (ERA5-Land)**")
        in_sm_root = st.slider("Root-zone soil moisture (m³/m³)", 0.10, 0.55, float(seed["sm_28_100"]), step=0.005)
        in_sm_deep = st.slider("Deep soil moisture (m³/m³)", 0.15, 0.55, float(seed["sm_100_255"]), step=0.005)
        in_sm_rise = st.slider("3-day soil wetting jump", -0.05, 0.12, float(seed["sm_root_rise_3d"]) if pd.notna(seed["sm_root_rise_3d"]) else 0.01, step=0.005)

    with col_s3:
        st.markdown("**River sensors & upstream dams**")
        sensor_online = st.checkbox("River gauges online", value=bool(seed["has_river_sensor"]))
        if sensor_online:
            def_rwl = float(seed["river_rwl_z_max"]) if pd.notna(seed["river_rwl_z_max"]) else 1.5
            def_q = float(seed["river_q_z_max"]) if pd.notna(seed["river_q_z_max"]) else 1.5
            in_rwl = st.slider("River water level Z-score", -2.0, 6.0, float(np.clip(def_rwl, -2.0, 6.0)), step=0.1)
            in_q = st.slider("River discharge flow Z-score", -2.0, 8.0, float(np.clip(def_q, -2.0, 8.0)), step=0.1)
            in_rise = st.slider("3-day river level rise (sigma)", -2.0, 5.0, float(np.clip(seed["river_rwl_rise_3d"] if pd.notna(seed["river_rwl_rise_3d"]) else 0.5, -2.0, 5.0)), step=0.1)
        else:
            in_rwl = in_q = in_rise = np.nan
            st.warning("River telemetry set to NaN (blind-spot mode).")

        has_dam = w_dist in DAM_DISTRICTS
        def_dam = float(seed["dam_storage_pct_max"]) if pd.notna(seed["dam_storage_pct_max"]) else 75.0
        in_dam = st.slider("Upstream KSEB dam storage (% full)", 10.0, 100.0, float(np.clip(def_dam, 10.0, 100.0)), disabled=not has_dam)

    # Construct aligned 36-feature vector preserving baseline anomalies cleanly
    row_x = seed[FEATURES_FULL].copy()
    row_x["rain_1d"] = in_r1
    row_x["rain_2d_sum"] = min(in_r3, in_r1 * 1.6)
    row_x["rain_3d_sum"] = in_r3
    row_x["rain_7d_sum"] = max(in_r3, float(seed["rain_7d_sum"]))
    row_x["rain_14d_sum"] = max(in_r3, float(seed["rain_14d_sum"]))
    row_x["rain_30d_sum"] = max(in_r3, in_r30)
    row_x["rain_burst_ratio"] = in_r3 / (max(in_r3, in_r30) + 1.0)
    row_x["water_balance_1d"] = in_r1 - float(seed["era5_et0"] if pd.notna(seed["era5_et0"]) else 3.5)
    row_x["sm_28_100"] = in_sm_root
    row_x["sm_100_255"] = in_sm_deep
    row_x["sm_root_rise_3d"] = in_sm_rise
    row_x["sm_root_zscore"] = (in_sm_root - 0.36) / 0.09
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
        row_x["dam_headroom_min_m"] = max(0.0, (100.0 - in_dam) * 0.25)
        row_x["dam_alert_tier_max"] = 3 if in_dam >= 95 else (2 if in_dam >= 90 else (1 if in_dam >= 82 else 0))

    X_live = pd.DataFrame([row_x])[FEATURES_FULL]
    preds = {}
    for k, (clf, coef, icpt) in models.items():
        raw = clf.predict_proba(X_live)[:, 1]
        preds[k] = float(apply_platt(raw, coef, icpt)[0])

    tier_w, act_w, _ = risk_tier(preds["y_hazard_72h"])
    sv_w = explainer.shap_values(X_live)[0]

    st.divider()
    with st.container(horizontal=True):
        st.metric("Next-24h River Surge %", f"{preds['y_surge_24h']*100:.1f}%")
        st.metric("Next-72h River Surge %", f"{preds['y_surge_72h']*100:.1f}%")
        st.metric("Next-72h Hydro Hazard %", f"{preds['y_hazard_72h']*100:.1f}%", delta=tier_w)

    r_l, r_r = st.columns([1.0, 1.1])
    with r_l:
        row_sim = pd.Series({
            "district": w_dist,
            "prob_y_hazard_72h": preds["y_hazard_72h"],
            "active_rwl_gauges": 1 if sensor_online else 0,
            "active_q_gauges": 1 if sensor_online else 0,
            "dam_storage_pct_max": in_dam if has_dam else np.nan,
            "dam_headroom_min_m": row_x["dam_headroom_min_m"] if has_dam else np.nan,
            "slope": float(seed["slope"]),
            "rain_3d_sum": in_r3,
        })
        reasons_w, actions_w, conf_w = build_officer_guidance(row_sim, sv_w, FEATURES_FULL)
        with st.container(border=True):
            st.markdown(f"**Decision verdict:** `{tier_w}` — {act_w}")
            st.markdown(f"**Sensor confidence:** {conf_w}")
            for a in actions_w[1:]:
                st.markdown(f"- {a}")
    with r_r:
        df_sh = pd.DataFrame({
            "Factor": [PLAIN_LABELS.get(f, f) for f in FEATURES_FULL],
            "Impact": sv_w,
        }).assign(abs_v=lambda d: d["Impact"].abs()).sort_values("abs_v", ascending=False).head(8)
        ch_sh = alt.Chart(df_sh).mark_bar().encode(
            y=alt.Y("Factor:N", sort="-x", title=""),
            x=alt.X("Impact:Q", title="Risk push (+ raises risk, - lowers risk)"),
            color=alt.condition(alt.datum.Impact > 0, alt.value("#C62828"), alt.value("#1565C0")),
            tooltip=["Factor", alt.Tooltip("Impact:Q", format="+.3f")],
        ).properties(height=260, title="Live decision drivers")
        st.altair_chart(ch_sh, width="stretch")


# =====================================================================
# TAB 3: PATTERNS & CORRELATIONS EXPLORER
# =====================================================================
with tab3:
    st.subheader("Data-driven patterns & correlations (2018–2024)", anchor=False)
    st.caption("Helps district planners see which signals move together before floods and what rainfall thresholds trigger trouble per district.")

    p1, p2 = st.columns([1.05, 1.0])
    with p1:
        st.markdown("**Which indicators correlate strongest with Next-72h River Surge?**")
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
        st.markdown("**Why ERA5-Land Soil Moisture beats API Wetness Proxy**")
        with st.container(border=True):
            st.markdown(
                "- **Old Baseline (`rainfall_api_k92`):** Derived purely from CHIRPS rain, so it correlated at **`r = 0.94`** with 30-day rain (redundant).\n"
                "- **New Phase 2 (`sm_28_100` & `sm_100_255`):** Independent physical soil moisture correlates at only **`r = 0.56`** (root-zone) and **`r = 0.34`** (deep layer) with 30-day rain, adding genuine watershed saturation memory."
            )
        st.markdown("**Top Global Drivers (SHAP on Unseen 2023–2024 Test)**")
        top_sh = t_shap.head(8).copy()
        top_sh["Factor"] = top_sh["feature"].map(lambda f: PLAIN_LABELS.get(f, f))
        st.dataframe(top_sh[["Factor", "mean_abs_shap"]].rename(columns={"mean_abs_shap": "Mean |SHAP|"}).round(3), hide_index=True, width="stretch")

    st.subheader("District flood trigger profiles (2018–2024)", anchor=False)
    pat_view = t_pat[[
        "district", "base_rate_pct", "rwl_coverage_pct", "has_kseb_dams",
        "median_3d_rain_on_hazard_mm", "median_3d_rain_normal_mm",
        "hazard_rate_when_rain3d_100_wet_pct",
    ]].rename(columns={
        "district": "District",
        "base_rate_pct": "Hazard Days %",
        "rwl_coverage_pct": "RWL Sensor Coverage %",
        "has_kseb_dams": "KSEB Major Dams",
        "median_3d_rain_on_hazard_mm": "Median 3d Rain on Floods (mm)",
        "median_3d_rain_normal_mm": "Median 3d Rain Normal (mm)",
        "hazard_rate_when_rain3d_100_wet_pct": "Flood Rate if 3d Rain>=100mm & Wet Soil (%)",
    })
    st.dataframe(pat_view, hide_index=True, width="stretch")


# =====================================================================
# TAB 4: TRUSTWORTHINESS, BENCHMARKS & AUDIT
# =====================================================================
with tab4:
    st.subheader("Zero-leakage evaluation on unseen 2023–2024 monsoon years", anchor=False)
    st.caption("Train: 2018–2021 (20,454 rows) | Probability Calibration: 2022 (5,110 rows) | Out-of-Time Test: 2023–2024 (10,234 rows)")

    with st.container(horizontal=True):
        st.metric("Next-24h River Surge PR-AUC", "0.831", "+0.488 vs Rain+Terrain (0.343)")
        st.metric("Next-24h ROC-AUC", "0.980", "Brier = 0.022 (vs 0.033 Persistence)")
        st.metric("Next-72h Hydro Hazard PR-AUC", "0.736", "+0.374 vs Rain+Terrain (0.363)")
        st.metric("New-Onset 24h Lift", "4.7x PR-AUC", "0.381 vs 0.080 Baseline (0% Persistence)")

    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.markdown("**Overall 2023–2024 Benchmark (`phase2_model_metrics.csv`)**")
        st.dataframe(t_met[["target", "model", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]], hide_index=True, width="stretch")
    with c_m2:
        st.markdown("**New-Onset Surge Detection (`phase2_onset_metrics.csv`)**")
        st.caption("Tested strictly on days when the river is NOT surging yet today (Persistence Recall = 0%).")
        st.dataframe(t_on[["target", "model", "pos_test", "pr_auc", "roc_auc", "recall", "precision", "f1"]], hide_index=True, width="stretch")

    fig_c1, fig_c2 = st.columns(2)
    with fig_c1:
        st.image(os.path.join(FIG_DIR, "phase2_fig1_model_lift.png"), caption="Phase 2 Multi-Source Lift (2023–2024 Unseen Test)", width="stretch")
        st.image(os.path.join(FIG_DIR, "phase2_fig3_calibration_patterns.png"), caption="Calibration Reliability Curve (2023–2024 Unseen Test)", width="stretch")
    with fig_c2:
        st.image(os.path.join(FIG_DIR, "phase2_fig4_july2024_wayanad_kerala.png"), caption="July–Aug 2024 Out-of-Time Replay (Wayanad, Kozhikode, Idukki, Pathanamthitta)", width="stretch")

    with st.expander("Before vs. After Upgrade & Original 2018–2021 Thesis Baseline"):
        st.markdown(
            "- **Original 2018–2021 Feasibility Baseline:** PR-AUC `0.0471` at `t+0` (`0.0188` at `t+3`), `0/4` Class 3 recall, `0%` RWL in Kottayam & Wayanad, `r = 0.94` collinear API, tested on 1 week of Oct 2021.\n"
            "- **Upgraded 2018–2024 DDMA System:** Recovered Cauvery Basin-009 (`MUTHANKERA` Wayanad) + Kerala SW (`Kottayam`, `Alappuzha`), filtered 37 gauge datum jumps, added Open-Meteo ERA5-Land 4-layer soil moisture (`r = 0.56` root-zone) and 18 KSEB dams, and verified on **2 full unseen years (2023–2024)**."
        )
        st.dataframe(t_old_xgb[["model", "num_features", "macro_f1", "risk3_recall", "binary_disaster_pr_auc", "dedicated_head_pr_auc"]], hide_index=True, width="stretch")
