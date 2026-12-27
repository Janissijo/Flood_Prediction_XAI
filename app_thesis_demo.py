"""
app_thesis_demo.py
------------------
Simple, Visual-First Kerala River Flood & DDMA Decision Console (Phase 2.1: 2018-2025)
- Interactive 14-district Kerala map -> click or select any district for a Zoomed-In District View
  with CWC river gauge & KSEB dam locations, clear readiness guidance, and visual SHAP explanation.
- Unified River-Dropout XGBoost models trained on Open-Meteo rain + terrain + KSEB dams + CWC rivers,
  calibrated separately on 2022 for River-Present and River-Missing operations, and verified ONCE on
  sealed 2025 data.
"""

import json
import math
import os
import urllib.request
from datetime import datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st
import xgboost as xgb

from live_helpers import (
    apply_missing_rain_risk_guard,
    build_live_log_snapshot,
    check_headroom_verified,
    compute_dashboard_metrics,
    compute_live_rain_windows,
    find_missing_mapped_dams,
    parse_float_series,
    parse_gate_status,
    select_latest_dam_record,
    validate_open_meteo_payload,
    validate_previous_runs_payload,
)

st.set_page_config(
    page_title="Kerala Flood & DDMA Decision Console",
    page_icon=":material/flood:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MOD_DIR = os.path.join(BASE_DIR, "outputs", "models")
TBL_DIR = os.path.join(BASE_DIR, "outputs", "tables")
FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures")
LOG_DIR = os.environ.get("FLOOD_LOG_DIR") or os.path.join(BASE_DIR, "logs")

FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]

PLAIN_LABELS = {
    "rain_30d_sum": "30-day rain buildup",
    "rain_14d_sum": "14-day recent rain",
    "rain_7d_sum": "7-day cumulative rain",
    "rain_3d_sum": "3-day heavy burst rain",
    "rain_2d_sum": "2-day rain burst",
    "rain_1d": "Today rainfall",
    "rain_burst_ratio": "Flash-burst ratio (3d/30d)",
    "rain_zscore": "Daily rain anomaly",
    "water_balance_1d": "Daily water excess (Rain - ET0)",
    "dam_storage_pct_max": "KSEB dam storage (% full)",
    "dam_headroom_min_m": "Dam headroom to FRL (m)",
    "dam_rule_headroom_min_m": "Dam headroom to rule curve (m)",
    "dam_alert_tier_max": "KSEB dam alert stage",
    "dam_spillway_sum": "KSEB spillway release",
    "dam_inflow_max": "KSEB reservoir inflow",
    "dam_outflow_sum": "KSEB total outflow",
    "dam_net_inflow_max": "Net reservoir filling (in - out)",
    "river_rwl_z_max": "Peak CWC river water level",
    "river_rwl_z_mean": "Mean CWC river water level",
    "river_q_z_max": "Peak CWC river flow (Q)",
    "river_q_z_mean": "Mean CWC river flow (Q)",
    "river_rwl_rise_1d": "24h river level rise",
    "river_rwl_rise_3d": "3-day river level rise",
    "river_q_rise_1d": "24h river flow rise",
    "river_q_rise_3d": "3-day river flow rise",
    "elevation": "District elevation",
    "slope": "District slope",
    "hand": "Height above drainage (HAND)",
    "twi": "Topographic wetness (TWI)",
    "sin_doy": "Monsoon season timing (sin)",
    "cos_doy": "Monsoon season timing (cos)",
}

TIER_COLORS = {
    "CRITICAL": "#C62828",
    "ALERT": "#EF6C00",
    "WATCH": "#F9A825",
    "NORMAL": "#2E7D32",
    "Risk unavailable": "#78909C",
}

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
    if pd.isna(prob):
        return ("Risk unavailable", "Risk unavailable: missing required rainfall inputs — verify local gauges and official IMD/KSDMA bulletins directly.", "#78909C")
    if prob >= 0.60:
        return ("CRITICAL", "High river-surge readiness: verify gauges & ground conditions, follow official IMD/KSDMA alerts.", "#C62828")
    if prob >= 0.35:
        return ("ALERT", "Alert status: inspect vulnerable reaches & reservoirs, monitor official IMD/KSDMA updates.", "#EF6C00")
    if prob >= 0.15:
        return ("WATCH", "Watch status: check local drains/culverts and track incoming rainfall & dam levels.", "#F9A825")
    return ("NORMAL", "Routine monitoring alongside official IMD/KSDMA bulletins.", "#2E7D32")


def apply_platt(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def norm_dist(s: str) -> str:
    s = str(s).strip().title()
    alias = {
        "Palghat": "Palakkad", "Trichur": "Thrissur", "Pattanamtitta": "Pathanamthitta",
        "Kasargod": "Kasaragod", "Allepey": "Alappuzha", "Trivandrum": "Thiruvananthapuram",
        "Quilon": "Kollam", "Calicut": "Kozhikode", "Cannanore": "Kannur", "Cochin": "Ernakulam",
    }
    return alias.get(s, s)


@st.cache_resource
def load_models(cache_ver: str):
    with open(os.path.join(MOD_DIR, "phase2_1_calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    models = {}
    for key in ["y_surge_24h", "y_surge_72h"]:
        clf = xgb.XGBClassifier()
        clf.load_model(os.path.join(MOD_DIR, cal[key]["model_file"]))
        models[key] = (clf, cal[key])
    explainer = shap.TreeExplainer(models["y_surge_72h"][0])
    features = cal["y_surge_72h"]["features"]
    return models, explainer, features


@st.cache_data(ttl=3600)
def load_assets(cache_ver: str):
    df = pd.read_parquet(os.path.join(DATA_DIR, "phase2_1_scored_2018_2025.parquet"))
    with open(os.path.join(DATA_DIR, "kerala_district_centroids.json"), encoding="utf-8") as f:
        centroids = json.load(f)
    with open(os.path.join(DATA_DIR, "phase2_1_norm_stats.json"), encoding="utf-8") as f:
        norm_stats = json.load(f)
    with open(os.path.join(DATA_DIR, "kerala_districts_wgs84.geojson"), encoding="utf-8") as f:
        geojson = json.load(f)
    with open(os.path.join(DATA_DIR, "kerala_sensors_map.json"), encoding="utf-8") as f:
        sensors_map = json.load(f)

    df_topo = pd.read_csv(os.path.join(DATA_DIR, "kerala_districts_fixed_topographic_features.csv"))
    df_topo["district"] = df_topo["ADM2_NAME"].map(norm_dist)
    topo_map = df_topo.set_index("district")[["elevation", "slope", "hand", "twi"]].to_dict("index")

    t_s25 = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_sealed_2025.csv"))
    t_on25 = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_onset_2025.csv"))
    t_v22 = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_val_2022.csv"))
    t_shap = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_shap_importance.csv"))
    t_corr = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_feature_correlations.csv"), index_col=0)
    t_pat = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_district_patterns.csv"))
    t_shifts = pd.read_csv(os.path.join(TBL_DIR, "station_datum_shifts.csv"))
    t_rain_seas = pd.read_csv(os.path.join(TBL_DIR, "phase2_2_rain_seasonal_eval_2025.csv"))
    t_kseb_rain = pd.read_csv(os.path.join(TBL_DIR, "phase2_2_kseb_gauge_check.csv"))
    return df, centroids, norm_stats, geojson, sensors_map, topo_map, t_s25, t_on25, t_v22, t_shap, t_corr, t_pat, t_shifts, t_rain_seas, t_kseb_rain


@st.cache_data(ttl=900)
def fetch_live_feeds(centroids_json: str):
    centroids = json.loads(centroids_json)
    dists = sorted(centroids.keys())
    lats = ",".join(str(centroids[d]["lat"]) for d in dists)
    lons = ",".join(str(centroids[d]["lon"]) for d in dists)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&past_days=30&forecast_days=4"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&timezone=Asia/Kolkata"
    )
    om_res, om_err = None, None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=18) as r:
            om_res = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        om_err = str(e)

    # Fetch past 15d archived Previous-Runs (Day-0 realized vs Lead-1d expected) for live 14d adaptive bias calibration
    pr_res = None
    try:
        now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        s_pr = (now_ist - timedelta(days=15)).strftime("%Y-%m-%d")
        e_pr = (now_ist - timedelta(days=1)).strftime("%Y-%m-%d")
        u_pr = (
            f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
            f"&start_date={s_pr}&end_date={e_pr}"
            "&hourly=precipitation,precipitation_previous_day1"
            "&timezone=Asia/Kolkata"
        )
        req_pr = urllib.request.Request(u_pr, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_pr, timeout=15) as rp:
            pr_res = json.loads(rp.read().decode("utf-8"))
    except Exception:
        pr_res = None

    dam_live, dam_src = None, "Live KSEB Feed"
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
            dam_src = "Local cached KSEB snapshot (fallback)"
    return om_res, om_err, pr_res, dam_live, dam_src, dists


@st.cache_data(ttl=900)
def fetch_gdacs_nio_cyclones():
    """Fetch active North Indian Ocean tropical cyclones from GDACS (display-only awareness)."""
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    checked_ist = now_ist.strftime("%Y-%m-%d %H:%M IST")
    now_utc = datetime.now(timezone.utc)
    s_dt = (now_utc - timedelta(days=10)).strftime("%Y-%m-%d")
    e_dt = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    url = f"https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=TC&fromDate={s_dt}&toDate={e_dt}"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if r.status_code == 204 or (r.status_code == 200 and not r.text.strip()):
            return {"status": "none", "checked_ist": checked_ist, "storms": []}
        if r.status_code != 200:
            return {"status": "unavailable", "checked_ist": checked_ist, "error": f"HTTP {r.status_code}", "storms": []}
        gj = r.json()
    except Exception as e:
        return {"status": "unavailable", "checked_ist": checked_ist, "error": str(e), "storms": []}

    active_storms = []
    for feat in gj.get("features", []):
        coords = feat.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        props = feat.get("properties", {})
        is_cur = str(props.get("iscurrent", "")).lower() == "true"
        # Filter strictly to active storms in the North Indian Ocean (Arabian Sea & Bay of Bengal)
        if not is_cur or not (45.0 <= lon <= 100.0 and 0.0 <= lat <= 30.0):
            continue

        track_segments = []
        geom_url = (props.get("url") or {}).get("geometry")
        if geom_url:
            try:
                gr = requests.get(geom_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
                if gr.status_code == 200 and gr.text.strip():
                    for gfeat in gr.json().get("features", []):
                        geom = gfeat.get("geometry", {})
                        gtype = geom.get("type")
                        gp = gfeat.get("properties", {})
                        seg_kind = "Forecast Track" if str(gp.get("forecast", "")).lower() == "true" else "Observed Track"
                        lines = []
                        if gtype == "LineString":
                            lines = [geom.get("coordinates", [])]
                        elif gtype == "MultiLineString":
                            lines = geom.get("coordinates", [])
                        for ln_idx, line in enumerate(lines):
                            for pt_idx, pt in enumerate(line):
                                if len(pt) >= 2:
                                    track_segments.append({
                                        "storm": props.get("name", "Cyclone"),
                                        "seg_id": f"{props.get('eventid')}_{len(track_segments)}_{ln_idx}",
                                        "order": pt_idx,
                                        "lon": float(pt[0]),
                                        "lat": float(pt[1]),
                                        "kind": seg_kind,
                                    })
            except Exception:
                pass

        sev = props.get("severitydata") or {}
        active_storms.append({
            "eventid": props.get("eventid"),
            "name": props.get("name", "Unnamed Cyclone"),
            "alertlevel": props.get("alertlevel", "Unknown"),
            "severity": sev.get("severitytext") or "N/A",
            "lat": lat,
            "lon": lon,
            "fromdate": str(props.get("fromdate", ""))[:16].replace("T", " "),
            "datemodified": str(props.get("datemodified", ""))[:16].replace("T", " "),
            "report_url": (props.get("url") or {}).get("report", ""),
            "track_points": track_segments,
        })

    if not active_storms:
        return {"status": "none", "checked_ist": checked_ist, "storms": []}
    return {"status": "active", "checked_ist": checked_ist, "storms": active_storms}


def render_gdacs_cyclone_panel(gdacs_info: dict, kerala_gj: dict):
    """Render display-only North Indian Ocean cyclone awareness panel from GDACS."""
    with st.container(border=True):
        st.subheader("North Indian Ocean Cyclone Awareness (Display-Only — GDACS)", anchor=False)
        st.caption(
            "Informational context only from GDACS (Global Disaster Alert and Coordination System): "
            "does not alter model features, probabilities, or district alert tiers."
        )
        status = gdacs_info.get("status", "unavailable")
        checked = gdacs_info.get("checked_ist", "Unknown")

        if status == "unavailable":
            err = gdacs_info.get("error", "Feed error")
            st.warning(f"**GDACS cyclone feed: Data unavailable** ({err}). Checked: `{checked}` | Source: GDACS (`gdacs.org`).")
        elif status == "none":
            st.info(f"**No active North Indian Ocean tropical cyclone** currently reported by GDACS. Checked: `{checked}` | Source: GDACS (`gdacs.org`).")
        else:
            storms = gdacs_info.get("storms", [])
            pt_rows = []
            cent_rows = []
            for s in storms:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Active Storm", s["name"], f"Alert: {s['alertlevel']}")
                c2.metric("Current Position", f"{s['lat']:.2f} N, {s['lon']:.2f} E")
                c3.metric("GDACS Last Updated", s["datemodified"] or "Unknown", "UTC")
                c4.markdown(f"**Severity:** {s['severity']}\n\n**Source:** GDACS ([Official report]({s['report_url']}))")
                cent_rows.append({"name": s["name"], "lat": s["lat"], "lon": s["lon"], "alert": s["alertlevel"]})
                pt_rows.extend(s.get("track_points", []))

            nio_center, nio_scale = mercator_center_scale(48.0, 96.0, 2.0, 26.0, 620, 280, fill_frac=0.90)
            kl_bg = alt.Chart(alt.Data(values=kerala_gj["features"])).mark_geoshape(
                clip=True, fill="#2E7D32", opacity=0.75, stroke="#FFFFFF", strokeWidth=1.0
            )
            nio_layers = [kl_bg]
            if pt_rows:
                df_trk = pd.DataFrame(pt_rows)
                trk_layer = alt.Chart(df_trk).mark_line(clip=True, strokeWidth=2.5).encode(
                    longitude="lon:Q",
                    latitude="lat:Q",
                    detail="seg_id:N",
                    order="order:Q",
                    color=alt.Color("kind:N", scale=alt.Scale(domain=["Observed Track", "Forecast Track"], range=["#FFB74D", "#EF5350"]), legend=alt.Legend(orient="bottom", title="Official GDACS Track")),
                    strokeDash=alt.condition(alt.datum.kind == "Forecast Track", alt.value([5, 4]), alt.value([1, 0])),
                )
                nio_layers.append(trk_layer)
            df_c = pd.DataFrame(cent_rows)
            cent_layer = alt.Chart(df_c).mark_point(clip=True, filled=True, size=180, color="#FF5252", stroke="#FFFFFF", strokeWidth=1.5).encode(
                longitude="lon:Q", latitude="lat:Q", tooltip=["name:N", "alert:N", "lat:Q", "lon:Q"]
            )
            cent_txt = alt.Chart(df_c).mark_text(clip=True, dy=-12, fontSize=10, fontWeight="bold", color="#FFFFFF", stroke="#111111", strokeWidth=0.5).encode(
                longitude="lon:Q", latitude="lat:Q", text="name:N"
            )
            nio_layers.extend([cent_layer, cent_txt])
            st.altair_chart(
                alt.layer(*nio_layers).project(type="mercator", center=nio_center, scale=nio_scale).properties(height=280, title="Official GDACS North Indian Ocean Cyclone Track vs Kerala"),
                width="stretch",
            )
            st.caption(f"Checked: `{checked}` | Source: GDACS (`gdacs.org`)")


def mercator_center_scale(mnx: float, mxx: float, mny: float, mxy: float, width_px: float, height_px: float, fill_frac: float = 0.88):
    """Deterministic Mercator center & scale (avoids D3 spherical fitSize clipping)."""
    x_rad = math.radians(max(mxx - mnx, 0.05))
    y_max = math.asinh(math.tan(math.radians(min(mxy, 80.0))))
    y_min = math.asinh(math.tan(math.radians(max(mny, -80.0))))
    y_rad = max(y_max - y_min, 1e-4)
    scale = fill_frac * min(width_px / x_rad, height_px / y_rad)
    c_lon = 0.5 * (mnx + mxx)
    c_lat = math.degrees(math.atan(math.sinh(0.5 * (y_max + y_min))))
    return [round(c_lon, 4), round(c_lat, 4)], round(float(scale), 1)


def district_center_scale(sel_feat: dict, pts_df: pd.DataFrame, width_px: float, height_px: float, pad: float = 0.14):
    coords = []
    def collect(c):
        if isinstance(c[0], (int, float)):
            coords.append(c)
        else:
            for item in c:
                collect(item)
    collect(sel_feat["geometry"]["coordinates"])
    lons = [p[0] for p in coords]
    lats = [p[1] for p in coords]
    if len(pts_df):
        lons.extend(pts_df["lon"].tolist())
        lats.extend(pts_df["lat"].tolist())
    return mercator_center_scale(min(lons) - pad, max(lons) + pad, min(lats) - pad, max(lats) + pad, width_px, height_px, fill_frac=0.86)


def parse_num(v):
    if v is None:
        return np.nan
    s = str(v).replace("%", "").strip()
    if s in ("", "-", "NA", "null"):
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


def parse_dam_age_hours(date_str: str, now_ist: datetime):
    """Parse KSEB date string (date-only treated as 08:00 IST) and return age in hours."""
    s = str(date_str or "").strip()
    for fmt in ("%d.%m.%Y %H:%M", "%d.%m.%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(s, fmt)
            if fmt in ("%d.%m.%Y", "%Y-%m-%d"):
                parsed = parsed.replace(hour=8, minute=0)
            ref_dt = parsed.replace(tzinfo=timezone(timedelta(hours=5, minutes=30)))
            return (now_ist - ref_dt).total_seconds() / 3600.0
        except Exception:
            continue
    return None


def summarize_district_dams(d_entries: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Split a district's dam entries into (flagged, confirmed_clear, unknown_or_stale)."""
    flagged = [d for d in d_entries if d["is_flagged"]]
    confirmed_clear = [d for d in d_entries if d["is_confirmed_clear"]]
    unknown_or_stale = [d for d in d_entries if (not d["is_flagged"]) and (not d["is_confirmed_clear"])]
    return flagged, confirmed_clear, unknown_or_stale


def build_live_scored_frame(om_res, pr_res, dam_live, dists, norm_stats, topo_map, models, feats):
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    today_iso = now_ist.strftime("%Y-%m-%d")
    doy = now_ist.timetuple().tm_yday

    ok_om, om_schema_err = validate_open_meteo_payload(om_res, len(dists), today_iso)
    if not ok_om:
        return None, {}, {}, {
            "available": False,
            "last_update": "Unavailable",
            "age_hours": None,
            "is_stale": True,
            "om_error": om_schema_err,
        }

    # Compute 14-day adaptive forecast bias multipliers per district + statewide blend
    pr_daily_by_dist = {}
    st_act, st_fc = 0.0, 0.0
    if validate_previous_runs_payload(pr_res, len(dists)):
        for idx, dname in enumerate(dists):
            hr = pr_res[idx].get("hourly", {})
            df_h = pd.DataFrame({
                "date": [str(t)[:10] for t in hr.get("time", [])],
                "act": pd.to_numeric(hr.get("precipitation", []), errors="coerce"),
                "exp": pd.to_numeric(hr.get("precipitation_previous_day1", []), errors="coerce"),
            }).dropna()
            if len(df_h):
                dd = df_h.groupby("date", as_index=False)[["act", "exp"]].sum()
                pr_daily_by_dist[dname] = dd
                st_act += float(dd["act"].tail(14).sum())
                st_fc += float(dd["exp"].tail(14).sum())
    state_ratio = float(np.clip((st_act + 50.0) / (st_fc + 50.0), 0.75, 2.35)) if pr_daily_by_dist else float("nan")

    dam_upd_str = str(dam_live.get("lastUpdate", "")).strip() if isinstance(dam_live, dict) else ""
    has_dams_list = isinstance(dam_live, dict) and isinstance(dam_live.get("dams"), list) and len(dam_live["dams"]) > 0
    dam_age_hours = parse_dam_age_hours(dam_upd_str, now_ist) if has_dams_list else None
    dam_meta = {
        "available": has_dams_list,
        "last_update": dam_upd_str if dam_upd_str else "Unavailable",
        "age_hours": round(dam_age_hours, 1) if dam_age_hours is not None else None,
        "is_stale": (not has_dams_list) or (dam_age_hours is None) or (dam_age_hours > 24.0),
        "missing_dams": [],
        "om_error": None,
    }

    # Aggregate latest KSEB dam metrics per district cleanly (keep model inputs unchanged)
    dam_rows = {d: [] for d in dists}
    dam_details = {d: [] for d in dists}
    present_dams = set()
    if has_dams_list:
        for dm in dam_live["dams"]:
            latest = select_latest_dam_record(dm.get("data"))
            dname = dm.get("name", "")
            if dname:
                present_dams.add(dname)
            phys_dist = dm.get("district", "")
            obs_dt = str(latest.get("date", "")).strip() or "Unavailable"
            obs_age = parse_dam_age_hours(obs_dt, now_ist)
            obs_stale = (obs_age is None) or (obs_age > 24.0)
            frl = parse_num(dm.get("FRL"))
            rule_lvl = parse_num(dm.get("ruleLevel"))
            blue, orange, red = parse_num(dm.get("blueLevel")), parse_num(dm.get("orangeLevel")), parse_num(dm.get("redLevel"))
            hr_ok, hr_note = check_headroom_verified(frl, blue, orange, red, rule_lvl)
            wl = parse_num(latest.get("waterLevel"))
            if pd.notna(wl) and dname == "Anathode" and wl > 2000.0:
                wl /= 100.0
            if pd.notna(wl) and pd.notna(frl) and (wl <= 10.0 or wl > frl + 25.0 or wl < frl - 95.0):
                wl = np.nan
            spct = parse_num(latest.get("storagePercentage"))
            if pd.notna(spct) and (spct < 0.0 or spct > 110.0):
                spct = np.nan
            inflow = parse_num(latest.get("inflow"))
            outflow = parse_num(latest.get("totalOutflow"))
            spill = parse_num(latest.get("spillwayRelease"))
            remarks = str(latest.get("remarks", "") or "").strip()
            tier = 0
            stage_lbl = "Unavailable"
            if pd.notna(wl):
                if pd.notna(red) and wl >= red:
                    tier, stage_lbl = 3, "Red"
                elif pd.notna(orange) and wl >= orange:
                    tier, stage_lbl = 2, "Orange"
                elif pd.notna(blue) and wl >= blue:
                    tier, stage_lbl = 1, "Blue"
                elif pd.notna(blue):
                    stage_lbl = "Below Blue"
                elif pd.notna(red) or pd.notna(orange):
                    stage_lbl = "Below Red"
            spill_txt = f"{spill:.2f} cumecs" if pd.notna(spill) else "unavailable"
            gate_status = parse_gate_status(spill, remarks)
            gate_open = gate_status == "open"
            is_flagged = (stage_lbl in ("Blue", "Orange", "Red")) or gate_open
            is_confirmed_clear = (not is_flagged) and (stage_lbl in ("Below Blue", "Below Red")) and (gate_status == "closed") and pd.notna(spill) and (not obs_stale)
            for td in DAM_NAME_TO_DIST.get(dname, []):
                dam_rows[td].append({
                    "spct": spct,
                    "hr": (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan,
                    "rule_hr": (rule_lvl - wl) if (pd.notna(rule_lvl) and pd.notna(wl)) else np.nan,
                    "tier": tier,
                    "spill": spill if pd.notna(spill) else 0.0,
                    "inflow": inflow,
                    "outflow": outflow,
                    "net": (inflow - outflow) if (pd.notna(inflow) and pd.notna(outflow)) else np.nan,
                })
                dam_details[td].append({
                    "name": dname,
                    "phys_dist": phys_dist,
                    "obs_date": obs_dt,
                    "obs_age_hours": round(obs_age, 1) if obs_age is not None else None,
                    "obs_stale": obs_stale,
                    "stage": stage_lbl,
                    "spillway": spill if pd.notna(spill) else None,
                    "spill_txt": spill_txt,
                    "gate_status": gate_status,
                    "gate_open": gate_open,
                    "is_flagged": is_flagged,
                    "is_confirmed_clear": is_confirmed_clear,
                    "missing_from_feed": False,
                    "headroom_verified": hr_ok,
                    "headroom_note": hr_note,
                    "remarks": remarks,
                })
        missing_dams = find_missing_mapped_dams(present_dams, DAM_NAME_TO_DIST)
        dam_meta["missing_dams"] = missing_dams
        for md in missing_dams:
            for td in DAM_NAME_TO_DIST.get(md, []):
                dam_details[td].append({
                    "name": md,
                    "phys_dist": "",
                    "obs_date": "Unavailable",
                    "obs_age_hours": None,
                    "obs_stale": True,
                    "stage": "Unavailable",
                    "spillway": None,
                    "spill_txt": "unavailable",
                    "gate_status": "unknown",
                    "gate_open": False,
                    "is_flagged": False,
                    "is_confirmed_clear": False,
                    "missing_from_feed": True,
                    "headroom_verified": False,
                    "headroom_note": "Dam missing from live feed — headroom unverified",
                    "remarks": "",
                })

    records = []
    fc_series = {}
    for idx, dname in enumerate(dists):
        dl = om_res[idx]["daily"]
        times = dl["time"]
        t_idx = times.index(today_iso)
        rains = parse_float_series(dl["precipitation_sum"])
        et0s = parse_float_series(dl["et0_fao_evapotranspiration"])
        rw = compute_live_rain_windows(rains, t_idx)
        r1 = rw["rain_1d"]
        r2 = rw["rain_2d_sum"]
        r3 = rw["rain_3d_sum"]
        r7 = rw["rain_7d_sum"]
        r14 = rw["rain_14d_sum"]
        r30 = rw["rain_30d_sum"]
        r3_complete = rw["rain_3d_complete"]
        f3 = rw["forecast_rain_72h"]
        rain_null_days = int(sum(pd.isna(x) for x in rains[:min(len(rains), t_idx + 4)]))
        if dname in pr_daily_by_dist and pd.notna(state_ratio):
            dd_p = pr_daily_by_dist[dname].tail(14)
            d_ratio = float(np.clip((dd_p["act"].sum() + 10.0) / (dd_p["exp"].sum() + 10.0), 0.75, 2.50))
            bias_mult = round(0.5 * d_ratio + 0.5 * state_ratio, 3)
        else:
            bias_mult = float("nan")
        if pd.notna(f3) and pd.notna(bias_mult):
            cal_fc_daily = [
                float(np.clip(rains[i] * bias_mult, 0.0, 350.0)) if rains[i] >= 0.15 else rains[i]
                for i in range(t_idx + 1, min(len(rains), t_idx + 4))
            ]
            f3_cal = round(float(sum(cal_fc_daily)), 1)
        else:
            f3_cal = float("nan")
        ns = norm_stats[dname]
        tp = topo_map[dname]

        d_list = dam_rows[dname]
        has_d = len(d_list) > 0
        sp_vals = [x["spct"] for x in d_list if pd.notna(x["spct"])]
        hr_vals = [x["hr"] for x in d_list if pd.notna(x["hr"])]
        rh_vals = [x["rule_hr"] for x in d_list if pd.notna(x["rule_hr"])]
        in_vals = [x["inflow"] for x in d_list if pd.notna(x["inflow"])]
        out_vals = [x["outflow"] for x in d_list if pd.notna(x["outflow"])]
        net_vals = [x["net"] for x in d_list if pd.notna(x["net"])]

        et0_today = et0s[t_idx] if pd.notna(et0s[t_idx]) else 3.5
        rec = {
            "date": times[t_idx],
            "district": dname,
            "rain_1d": r1, "rain_2d_sum": r2, "rain_3d_sum": r3,
            "rain_3d_complete": r3_complete,
            "rain_7d_sum": r7, "rain_14d_sum": r14, "rain_30d_sum": r30,
            "rain_burst_ratio": (r3 / (r30 + 1.0)) if (pd.notna(r3) and pd.notna(r30)) else float("nan"),
            "rain_zscore": ((r1 - ns["rain_mean"]) / ns["rain_std"]) if pd.notna(r1) else float("nan"),
            "water_balance_1d": (r1 - et0_today) if pd.notna(r1) else float("nan"),
            "forecast_rain_72h": f3,
            "cal_forecast_rain_72h": f3_cal,
            "rain_bias_mult": bias_mult,
            "rain_null_days": rain_null_days,
            "elevation": tp["elevation"], "slope": tp["slope"], "hand": tp["hand"], "twi": tp["twi"],
            "sin_doy": np.sin(2 * np.pi * doy / 365.25),
            "cos_doy": np.cos(2 * np.pi * doy / 365.25),
            "dam_storage_pct_max": max(sp_vals) if sp_vals else np.nan,
            "dam_headroom_min_m": min(hr_vals) if hr_vals else np.nan,
            "dam_rule_headroom_min_m": min(rh_vals) if rh_vals else np.nan,
            "dam_alert_tier_max": max(x["tier"] for x in d_list) if has_d else np.nan,
            "dam_spillway_sum": sum(x["spill"] for x in d_list) if has_d else np.nan,
            "dam_inflow_max": max(in_vals) if in_vals else np.nan,
            "dam_outflow_sum": sum(out_vals) if out_vals else np.nan,
            "dam_net_inflow_max": max(net_vals) if net_vals else np.nan,
            "active_rwl_gauges": 0,
            "active_q_gauges": 0,
            "has_river_sensor": 0,
        }
        for rc in FEAT_RIVERS:
            rec[rc] = np.nan
        records.append(rec)

        w_start = max(0, t_idx - 10)
        w_end = min(len(times), t_idx + 4)
        exp_map = {}
        if dname in pr_daily_by_dist:
            exp_map = dict(zip(pr_daily_by_dist[dname]["date"], pr_daily_by_dist[dname]["exp"]))
        chart_rows = []
        for i in range(w_start, w_end):
            dt_i = times[i]
            if i < t_idx:
                if pd.notna(rains[i]):
                    chart_rows.append({"date": dt_i, "rain_mm": rains[i], "series": "1. Past Complete Days (Observed)"})
                if dt_i in exp_map:
                    chart_rows.append({"date": dt_i, "rain_mm": float(exp_map[dt_i]), "series": "2. Expected Yesterday (Raw)"})
            elif i == t_idx:
                if pd.notna(rains[i]):
                    chart_rows.append({"date": dt_i, "rain_mm": rains[i], "series": "1b. Today (Observed + Forecast)"})
                if dt_i in exp_map:
                    chart_rows.append({"date": dt_i, "rain_mm": float(exp_map[dt_i]), "series": "2. Expected Yesterday (Raw)"})
            elif pd.notna(rains[i]):
                chart_rows.append({"date": dt_i, "rain_mm": rains[i], "series": "3. Raw Forecast (+72h)"})
                if pd.notna(bias_mult):
                    cal_v = float(np.clip(rains[i] * bias_mult, 0.0, 350.0)) if rains[i] >= 0.15 else rains[i]
                    chart_rows.append({"date": dt_i, "rain_mm": cal_v, "series": "4. Calibrated Expected (+72h)"})
        fc_series[dname] = pd.DataFrame(chart_rows)

    df_live = pd.DataFrame(records)
    X_live = df_live[feats].astype(float)
    for key in ["y_surge_24h", "y_surge_72h"]:
        clf, cal_info = models[key]
        raw_p = clf.predict_proba(X_live)[:, 1]
        pm = cal_info["platt_missing"]
        df_live[f"prob_{key}"] = apply_platt(raw_p, pm["coef"], pm["intercept"])
    df_live = apply_missing_rain_risk_guard(df_live)

    # Safe local prediction audit log
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, "live_predictions_log.csv")
        snap = build_live_log_snapshot(
            df_live,
            dam_meta,
            now_ist,
            models["y_surge_24h"][1]["platt_missing"],
            models["y_surge_72h"][1]["platt_missing"],
        )
        if os.path.exists(log_path):
            old_log = pd.read_csv(log_path)
            merged = pd.concat([old_log, snap], ignore_index=True).drop_duplicates(["date", "district"], keep="last")
            merged.to_csv(log_path, index=False)
        else:
            snap.to_csv(log_path, index=False)
    except Exception:
        pass

    return df_live, fc_series, dam_details, dam_meta


def render_shap_chart(sv: np.ndarray, feats: list[str], title_txt: str, live_mode: bool = False):
    labels = dict(PLAIN_LABELS)
    if live_mode:
        labels["rain_1d"] = "Today rainfall (observed + forecast)"
        labels["rain_2d_sum"] = "2-day rain burst (incl. today obs + forecast)"
        labels["rain_3d_sum"] = "3-day heavy burst rain (incl. today obs + forecast)"
        labels["water_balance_1d"] = "Today water excess (obs + forecast Rain - ET0)"
    df_sh = pd.DataFrame({
        "Factor": [labels.get(f, f) for f in feats],
        "SHAP impact": sv,
    })
    df_sh = df_sh.assign(abs_v=df_sh["SHAP impact"].abs()).sort_values("abs_v", ascending=False).head(8)
    df_sh["Effect"] = np.where(df_sh["SHAP impact"] >= 0, "Raises surge risk (+)", "Lowers surge risk (-)")
    chart = alt.Chart(df_sh).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Factor:N", sort=alt.EncodingSortField("abs_v", order="descending"), title=""),
        x=alt.X("SHAP impact:Q", title="SHAP push on surge log-odds (+ risk up, - risk down)"),
        color=alt.Color(
            "Effect:N",
            scale=alt.Scale(domain=["Raises surge risk (+)", "Lowers surge risk (-)"], range=["#C62828", "#1565C0"]),
            legend=alt.Legend(orient="top", title=""),
        ),
        tooltip=["Factor", alt.Tooltip("SHAP impact:Q", format="+.3f")],
    ).properties(height=280, title=title_txt)
    st.altair_chart(chart, width="stretch")


# =====================================================================
# LOAD MODELS & DATA
# =====================================================================
CACHE_VER = "phase2_2_rain_v1"
models, explainer, FEATURES_FULL = load_models(CACHE_VER)
df_all, centroids, norm_stats, kerala_gj, sensors_map, topo_map, t_s25, t_on25, t_v22, t_shap, t_corr, t_pat, t_shifts, t_rain_seas, t_kseb_rain = load_assets(CACHE_VER)
dash_kpi = compute_dashboard_metrics(df_all, t_s25, t_on25, t_rain_seas)

st.title("Kerala River Flood & DDMA Decision Console", anchor=False)
st.caption("Simple map-first early-warning tool for gauge-defined river surges (`CWC Q >= +2.0 sigma` or rain-confirmed `RWL >= +2.5 sigma`).")
st.warning(
    "**Operational scope:** Decision-support only — verify on the ground and follow official IMD/KSDMA alerts. "
    "Cannot forecast hillslope landslides, urban drain blockages, or unlogged dam spillway gate releases."
)

tab_map, tab_patterns, tab_audit = st.tabs([
    ":material/map: Map & District Focus",
    ":material/insights: Visual Patterns & SHAP",
    ":material/verified: Audit & Sealed 2025 Test",
])

# =====================================================================
# TAB 1: MAP-FIRST DDMA CONSOLE + ZOOMED DISTRICT FOCUS + SHAP
# =====================================================================
with tab_map:
    mode = st.segmented_control(
        "Console mode",
        ["Historical & Sealed 2025 Replay (2018–2025)", "Live Operations (Open-Meteo + KSEB)"],
        default="Historical & Sealed 2025 Replay (2018–2025)",
        key="console_mode",
    )

    is_live = mode == "Live Operations (Open-Meteo + KSEB)"
    day_df = None
    sel_date = None
    fc_series = None
    dam_details = {}
    dam_meta = {"available": False, "last_update": "Unavailable", "age_hours": None, "is_stale": True}
    dam_src = "N/A"

    if not is_live:
        presets = {
            "2025-06-27 (Sealed 2025 Test — June Monsoon Peak, 11 Districts)": "2025-06-27",
            "2025-07-27 (Sealed 2025 Test — July River Surge Peak, 11 Districts)": "2025-07-27",
            "2025-06-16 (Sealed 2025 Test — Early Monsoon Onset)": "2025-06-16",
            "2024-07-29 (Prior Audit Ref — North Kerala Surge)": "2024-07-29",
            "2022-08-02 (Validation Year — Aug 2022 Floods)": "2022-08-02",
            "2019-08-08 (Train Year — Aug 2019 Floods)": "2019-08-08",
            "2018-08-15 (Train Year — Aug 2018 Mega-Flood)": "2018-08-15",
        }
        c_p1, c_p2 = st.columns([1.3, 1.0])
        with c_p1:
            preset_choice = st.selectbox("Quick event jump", list(presets.keys()))
        with c_p2:
            avail_dates = sorted(df_all["date"].unique())
            p_dt = presets[preset_choice]
            sel_date = st.select_slider(
                "Inspect date (2018–2025)",
                options=avail_dates,
                value=p_dt if p_dt in avail_dates else avail_dates[-1],
            )
        day_df = df_all[df_all["date"] == sel_date].copy()
        status_label = str(day_df["eval_partition"].iloc[0])
        sensor_banner = "River gauges & Open-Meteo historical rain"
    else:
        st.info(
            "**Live River-Missing Calibration Active:** CWC live river gauges are unavailable online, so predictions use the **River-Dropout model** "
            "with **2022 River-Missing calibration** (`Sealed 2025 AP = 0.387`, `ROC-AUC = 0.876` at 72h). Open-Meteo 1:1 precipitation & KSEB dams drive this score."
        )
        c_btn1, c_btn2 = st.columns([1.0, 2.0])
        with c_btn1:
            refresh_live = st.button("Load / Refresh Live Feeds", type="primary", icon=":material/refresh:")
        if refresh_live:
            fetch_live_feeds.clear()
            fetch_gdacs_nio_cyclones.clear()
        with st.spinner("Loading live Open-Meteo weather, KSEB dams & GDACS cyclone feed..."):
            om_res, om_err, pr_res, dam_live, dam_src, dists = fetch_live_feeds(json.dumps(centroids))
            gdacs_info = fetch_gdacs_nio_cyclones()
            if om_res is not None:
                day_df, fc_series, dam_details, dam_meta = build_live_scored_frame(om_res, pr_res, dam_live, dists, norm_stats, topo_map, models, FEATURES_FULL)
                if day_df is None:
                    st.error(f"Open-Meteo live payload unavailable ({dam_meta.get('om_error', 'Malformed response')}). Switch back to Historical/2025 Replay or retry.")
                else:
                    status_label = f"Live ({day_df['date'].iloc[0]})"
                    dam_stamp = f"{dam_meta['last_update']}" if dam_meta["available"] else "Unavailable"
                    bias_ok = bool(day_df["rain_bias_mult"].notna().all())
                    sensor_banner = f"Open-Meteo OK (14d adaptive rain active: {bias_ok}) | KSEB Dams: {dam_src} (Updated: {dam_stamp}) | CWC Rivers: Offline (Dropout Calibrated)"
                    if int(day_df["rain_null_days"].sum()) > 0:
                        st.warning("**Open-Meteo null rain detected:** Some daily rainfall values are missing (`unavailable`) and are preserved as `NaN` rather than zero.")
                    if not dam_meta["available"]:
                        st.warning("**KSEB dam data: Unavailable** — live and fallback snapshots failed; missing dam readings are not treated as normal or zero.")
                    elif dam_meta["is_stale"] or "fallback" in dam_src.lower():
                        age_txt = f" (~{dam_meta['age_hours']:.0f}h old)" if dam_meta["age_hours"] is not None else ""
                        st.warning(f"**Dam data may be stale (>24 hours old):** Latest KSEB dam timestamp is `{dam_meta['last_update']}`{age_txt} ({dam_src}). Verify current reservoir status directly with KSEB.")
                    if dam_meta.get("missing_dams"):
                        st.warning(f"**Mapped KSEB dams missing from live feed:** {', '.join(dam_meta['missing_dams'])} (status unavailable — excluded from live dam clearance).")
            else:
                st.error(f"Open-Meteo live feed could not be reached ({om_err}). Switch back to Historical/2025 Replay or retry.")
        render_gdacs_cyclone_panel(gdacs_info, kerala_gj)

    if day_df is not None:
        day_df["Tier"] = [risk_tier(p)[0] for p in day_df["prob_y_surge_72h"]]
        day_df["prob_72h_pct"] = (day_df["prob_y_surge_72h"] * 100).round(1)
        day_df["prob_24h_pct"] = (day_df["prob_y_surge_24h"] * 100).round(1)
        day_df["prob_72h_str"] = [f"{v:.1f}%" if pd.notna(v) else "Unavailable" for v in day_df["prob_72h_pct"]]
        day_df["prob_24h_str"] = [f"{v:.1f}%" if pd.notna(v) else "Unavailable" for v in day_df["prob_24h_pct"]]
        day_df["rain_3d_str"] = [f"{v:.1f} mm" if pd.notna(v) else "Unavailable" for v in day_df["rain_3d_sum"]]
        day_df["lat"] = day_df["district"].map(lambda d: centroids[d]["lat"])
        day_df["lon"] = day_df["district"].map(lambda d: centroids[d]["lon"])
        day_df = day_df.sort_values("prob_y_surge_72h", ascending=False, na_position="last").reset_index(drop=True)

        n_crit = int((day_df["Tier"] == "CRITICAL").sum())
        n_alert = int((day_df["Tier"] == "ALERT").sum())
        n_watch = int((day_df["Tier"] == "WATCH").sum())
        n_unavail = int((day_df["Tier"] == "Risk unavailable").sum())
        valid_ranked = day_df[day_df["prob_y_surge_72h"].notna()]
        top_dist = str(valid_ranked.iloc[0]["district"]) if len(valid_ranked) else str(day_df.iloc[0]["district"])

        with st.container(horizontal=True):
            st.metric("Feed / Partition", status_label)
            st.metric("Critical (>=60%)", f"{n_crit} / 14")
            st.metric("Alert (35–59%)", f"{n_alert} / 14")
            st.metric("Watch (15–34%)", f"{n_watch} / 14")
            if n_unavail > 0:
                st.metric("Risk Unavailable", f"{n_unavail} / 14")
            if len(valid_ranked):
                st.metric("Highest 72h Risk", top_dist, f"{valid_ranked.iloc[0]['prob_72h_pct']:.1f}%")
            else:
                st.metric("Highest 72h Risk", "Unavailable", "Missing rain inputs")
        st.caption(f"Data health: {sensor_banner}")

        # Sync selection between dropdown and clickable Kerala district polygon map
        if "selected_dist" not in st.session_state or st.session_state["selected_dist"] not in day_df["district"].values:
            st.session_state["selected_dist"] = top_dist

        map_col_left, map_col_right = st.columns([1.0, 1.15])

        with map_col_left:
            st.subheader("1. Kerala 14-District Risk Map", anchor=False)
            st.caption("Click any district on the map to zoom in and open its decision brief & SHAP explanation.")
            pick_param = alt.selection_point(name="pick_dist", fields=["district"], on="click")
            gj_feats = kerala_gj["features"]
            st_center, st_scale = mercator_center_scale(74.80, 77.55, 8.15, 12.85, 460, 500, fill_frac=0.90)
            state_map = (
                alt.Chart(day_df)
                .mark_geoshape(clip=True, stroke="#FFFFFF", strokeWidth=1.2)
                .transform_lookup(
                    lookup="district",
                    from_=alt.LookupData(
                        alt.Data(values=gj_feats),
                        key="properties.district",
                        fields=["type", "properties", "geometry"],
                    ),
                )
                .encode(
                    color=alt.Color(
                        "Tier:N",
                        scale=alt.Scale(
                            domain=["CRITICAL", "ALERT", "WATCH", "NORMAL", "Risk unavailable"],
                            range=["#C62828", "#EF6C00", "#F9A825", "#2E7D32", "#78909C"],
                        ),
                        legend=alt.Legend(orient="bottom", title="72h Surge Readiness Tier"),
                    ),
                    opacity=alt.condition(alt.datum.district == st.session_state["selected_dist"], alt.value(1.0), alt.value(0.80)),
                    tooltip=[
                        alt.Tooltip("district:N", title="District"),
                        alt.Tooltip("Tier:N", title="Tier"),
                        alt.Tooltip("prob_72h_str:N", title="72h Surge Prob"),
                        alt.Tooltip("prob_24h_str:N", title="24h Surge Prob"),
                        alt.Tooltip("rain_3d_str:N", title="3d Rain"),
                    ],
                )
                .add_params(pick_param)
            )
            labels_layer = (
                alt.Chart(day_df)
                .mark_text(clip=True, fontSize=9.5, fontWeight="bold", color="#FFFFFF", stroke="#111111", strokeWidth=0.5)
                .encode(longitude="lon:Q", latitude="lat:Q", text="district:N")
            )
            full_state_map = (
                alt.layer(state_map, labels_layer)
                .project(type="mercator", center=st_center, scale=st_scale)
                .properties(height=500)
            )
            ev = st.altair_chart(full_state_map, width="stretch", on_select="rerun", key="kerala_state_map")
            picked = ev.get("selection", {}).get("pick_dist", []) if isinstance(ev, dict) else []
            if picked and isinstance(picked, list) and "district" in picked[0]:
                clicked_d = picked[0]["district"]
                if st.session_state.get("_last_map_click") != clicked_d:
                    st.session_state["_last_map_click"] = clicked_d
                    st.session_state["selected_dist"] = clicked_d
                    st.rerun()

        with map_col_right:
            st.subheader("2. Zoomed District Focus & Decision", anchor=False)
            dist_opts = day_df["district"].tolist()
            sel_dist = st.selectbox(
                "Focused district",
                dist_opts,
                index=dist_opts.index(st.session_state["selected_dist"]),
                key="dist_dropdown",
            )
            if sel_dist != st.session_state["selected_dist"]:
                st.session_state["selected_dist"] = sel_dist

            row_d = day_df[day_df["district"] == sel_dist].iloc[0]
            tier_d, action_d, color_d = risk_tier(float(row_d["prob_y_surge_72h"]))

            # Build zoomed district map + sensors overlay
            sel_feat = [f for f in kerala_gj["features"] if f["properties"]["district"] == sel_dist][0]
            pts_list = []
            for st_pt in sensors_map["stations"]:
                if sel_dist in st_pt["districts"]:
                    pts_list.append({"name": st_pt["name"], "kind": "CWC River Gauge", "lat": st_pt["lat"], "lon": st_pt["lon"]})
            for dm_pt in sensors_map["dams"]:
                if sel_dist in dm_pt["districts"]:
                    pts_list.append({"name": dm_pt["name"], "kind": "KSEB Dam", "lat": dm_pt["lat"], "lon": dm_pt["lon"]})
            pts_df = pd.DataFrame(pts_list) if pts_list else pd.DataFrame(columns=["name", "kind", "lat", "lon"])
            z_center, z_scale = district_center_scale(sel_feat, pts_df, 500, 290, pad=0.12)

            zoom_bg = alt.Chart(alt.Data(values=kerala_gj["features"])).mark_geoshape(clip=True, fill="#37474F", opacity=0.35, stroke="#78909C", strokeWidth=0.8)
            zoom_fg = alt.Chart(alt.Data(values=[sel_feat])).mark_geoshape(clip=True, fill=color_d, opacity=0.65, stroke="#FFFFFF", strokeWidth=2.5)
            layers = [zoom_bg, zoom_fg]
            if len(pts_df):
                pins = alt.Chart(pts_df).mark_point(clip=True, filled=True, size=140, stroke="#FFFFFF", strokeWidth=1.5).encode(
                    longitude="lon:Q",
                    latitude="lat:Q",
                    shape=alt.Shape("kind:N", scale=alt.Scale(domain=["CWC River Gauge", "KSEB Dam"], range=["circle", "diamond"]), legend=alt.Legend(orient="bottom", title="Monitored Infrastructure")),
                    color=alt.Color("kind:N", scale=alt.Scale(domain=["CWC River Gauge", "KSEB Dam"], range=["#42A5F5", "#CE93D8"]), legend=None),
                    tooltip=["name:N", "kind:N"],
                )
                pin_txt = alt.Chart(pts_df).mark_text(clip=True, fontSize=9.5, fontWeight="bold", dy=-11, color="#FFFFFF", stroke="#111111", strokeWidth=0.5).encode(
                    longitude="lon:Q", latitude="lat:Q", text="name:N"
                )
                layers.extend([pins, pin_txt])
            zoom_map = alt.layer(*layers).project(type="mercator", center=z_center, scale=z_scale).properties(height=290, title=f"Zoomed View: {sel_dist} ({len(pts_df)} sensors/dams mapped)")
            st.altair_chart(zoom_map, width="stretch")

            with st.container(border=True):
                title_suffix = " — *River data unavailable: reduced accuracy*" if is_live else ""
                st.markdown(f"### {sel_dist} — **{tier_d}**{title_suffix}")
                c_g1, c_g2, c_g3 = st.columns(3)
                risk_ok_d = pd.notna(row_d["prob_y_surge_72h"]) and pd.notna(row_d["prob_y_surge_24h"])
                c_g1.metric("24h Surge Risk", f"{row_d['prob_24h_pct']:.1f}%" if risk_ok_d else "Unavailable")
                c_g2.metric("72h Surge Risk", f"{row_d['prob_72h_pct']:.1f}%" if risk_ok_d else "Unavailable")
                if is_live:
                    cal_f3 = row_d.get("cal_forecast_rain_72h", np.nan)
                    raw_f3 = row_d.get("forecast_rain_72h", np.nan)
                    b_mult = row_d.get("rain_bias_mult", np.nan)
                    if pd.notna(cal_f3) and pd.notna(raw_f3) and pd.notna(b_mult):
                        c_g3.metric(
                            "72h Expected Rain",
                            f"{float(cal_f3):.1f} mm",
                            f"Raw {float(raw_f3):.1f} mm ({float(b_mult):.2f}x 14d bias)",
                        )
                    elif pd.notna(raw_f3):
                        c_g3.metric("72h Expected Rain (Raw)", f"{float(raw_f3):.1f} mm", "14d bias calibration unavailable")
                    else:
                        c_g3.metric("72h Expected Rain", "Unavailable", "Missing forecast values")
                elif pd.notna(row_d.get("dam_storage_pct_max", np.nan)):
                    c_g3.metric("KSEB Dam Storage", f"{float(row_d['dam_storage_pct_max']):.1f}%")
                elif pd.notna(row_d.get("rain_3d_sum", np.nan)):
                    c_g3.metric("3-Day Rain", f"{float(row_d['rain_3d_sum']):.1f} mm")
                else:
                    c_g3.metric("3-Day Rain", "Unavailable")
                if risk_ok_d:
                    st.progress(float(np.clip(row_d["prob_y_surge_72h"], 0.0, 1.0)), text=f"72h River-Surge Risk Meter: {row_d['prob_72h_pct']:.1f}%")
                else:
                    st.warning("**72h River-Surge Risk: Risk unavailable** — missing required rainfall inputs (no score or alert tier computed).")
                st.markdown(f"**Action guidance:** {action_d}")
                if is_live:
                    r3_complete = row_d.get("rain_3d_complete", np.nan)
                    r1_full = row_d.get("rain_1d", np.nan)
                    r1_txt = f"`{float(r1_full):.1f} mm`" if pd.notna(r1_full) else "**unavailable**"
                    if pd.isna(r3_complete):
                        st.warning(
                            "**Second check (pre-2025 rain rule — does not change model alert):** "
                            "Last 3 complete days' observed rain is **unavailable** (missing values in Open-Meteo feed; never treated as zero). "
                            f"Today's full-day rain (observed + forecast, used by model): {r1_txt}."
                        )
                    else:
                        r3_val = float(r3_complete)
                        chk_72 = "ABOVE 70 mm cutoff" if r3_val >= 70.0 else "below 70 mm cutoff"
                        chk_24 = "ABOVE 80 mm cutoff" if r3_val >= 80.0 else "below 80 mm cutoff"
                        msg_2nd = (
                            f"**Second check (pre-2025 rain rule — does not change model alert):** "
                            f"Last 3 complete days' observed rain is `{r3_val:.1f} mm` "
                            f"(72h rule `>=70 mm`: **{chk_72}**; 24h rule `>=80 mm`: **{chk_24}**). "
                            f"Today's full-day rain (observed + forecast, used by model): {r1_txt}."
                        )
                        if r3_val >= 70.0:
                            st.warning(msg_2nd)
                        else:
                            st.caption(msg_2nd)
                if is_live:
                    if not dam_meta["available"]:
                        st.warning("**KSEB dam status:** Unavailable (feed failed). Not all dams are covered; confirm directly with KSEB and Irrigation authorities.")
                    else:
                        d_entries = dam_details.get(sel_dist, [])
                        flagged, confirmed_clear, unknown_or_stale = summarize_district_dams(d_entries)
                        if not d_entries:
                            st.caption(f"KSEB dam monitor (feed updated `{dam_meta['last_update']}`): No KSEB hydel dams mapped to {sel_dist}; only KSEB dams in the feed are covered (Irrigation/other dams are not included).")
                        else:
                            if flagged:
                                items_txt = "; ".join(
                                    f"**{d['name']}** ({d['phys_dist'] or sel_dist}: KSEB stage **{d['stage']}**, spillway `{d['spill_txt']}`, obs `{d['obs_date']}`{' — STALE >24h' if d['obs_stale'] else ''})"
                                    for d in flagged
                                )
                                st.warning(
                                    f"**KSEB Reservoir Stage / Spillway Callout (feed updated `{dam_meta['last_update']}`):** {items_txt}. "
                                    "Water released from an upstream dam can affect downstream districts along the same river basin (e.g., Idukki releases reach Ernakulam; Pathanamthitta releases reach Alappuzha). Only KSEB dams in the feed are covered."
                                )
                            if unknown_or_stale:
                                unk_txt = "; ".join(
                                    f"**{d['name']}** ({'missing from live feed' if d.get('missing_from_feed') else 'obs `' + str(d['obs_date']) + '` — ' + ('gate status unknown' if d.get('gate_status') == 'unknown' else 'status unknown or stale')}; stage: {d['stage']}, spillway: {d['spill_txt']})"
                                    for d in unknown_or_stale
                                )
                                st.warning(
                                    f"**KSEB dams with status unknown or stale (>24h / missing):** {unk_txt}. "
                                    "Verify current levels directly with KSEB; not all Kerala dams are covered."
                                )
                            unverified_hr = [d for d in d_entries if (not d.get("missing_from_feed")) and (not d.get("headroom_verified", True))]
                            if unverified_hr:
                                hr_msg = "; ".join(f"**{d['name']}** ({d['headroom_note']})" for d in unverified_hr)
                                st.warning(f"**Dam headroom unverified:** {hr_msg}.")
                            if confirmed_clear:
                                clear_names = ", ".join(sorted(set(d["name"] for d in confirmed_clear)))
                                st.info(
                                    f"**Confirmed clear within 24h (feed updated `{dam_meta['last_update']}`):** Tracked KSEB dams ({clear_names}) report no Blue/Orange/Red crossing or open spillway. "
                                    "Upstream releases can still affect downstream districts, and only KSEB dams in the feed are covered."
                                )
                n_rwl, n_q = int(row_d.get("active_rwl_gauges", 0)), int(row_d.get("active_q_gauges", 0))
                if n_rwl >= 1 and n_q >= 1:
                    st.caption(f"Sensor status: {n_rwl} CWC water-level + {n_q} discharge gauges active.")
                elif n_rwl >= 1 or n_q >= 1:
                    st.caption(f"Sensor status: Single gauge metric ({n_rwl} RWL, {n_q} Q) — check downstream flow locally.")
                else:
                    st.caption("Sensor status: River gauges offline/missing today — River-Missing calibration active; verify local streams manually.")
                st.caption(
                    "**Official alerts:** [IMD Kerala Warnings](https://mausam.imd.gov.in/imd_latest/contents/districtwise-warning_mc.php?id=4) · "
                    "[KSDMA](https://sdma.kerala.gov.in/) · [CWC Flood Portal](https://ffs.india-water.gov.in/)"
                )

        st.divider()
        vis_left, vis_right = st.columns(2)
        with vis_left:
            if pd.notna(row_d["prob_y_surge_72h"]):
                X_sel = pd.DataFrame([row_d])[FEATURES_FULL].astype(float)
                sv_d = explainer.shap_values(X_sel)[0]
                render_shap_chart(sv_d, FEATURES_FULL, f"Why {sel_dist} has {row_d['prob_72h_pct']:.1f}% risk today (SHAP)", live_mode=is_live)
            else:
                st.info(f"SHAP explanation unavailable for {sel_dist}: **risk unavailable** due to missing rainfall inputs.")
        with vis_right:
            if not is_live:
                d_obj = pd.to_datetime(sel_date)
                s_win = (d_obj - timedelta(days=14)).strftime("%Y-%m-%d")
                e_win = (d_obj + timedelta(days=6)).strftime("%Y-%m-%d")
                hist = df_all[(df_all["district"] == sel_dist) & (df_all["date"].between(s_win, e_win))].sort_values("date").copy()
                hist["72h Surge Prob %"] = hist["prob_y_surge_72h"] * 100
                base_c = alt.Chart(hist).encode(x=alt.X("date:N", title="Date"))
                bars = base_c.mark_bar(color="#90CAF9", opacity=0.7).encode(
                    y=alt.Y("rain_1d:Q", title="Daily Rain (mm)"),
                    tooltip=["date", alt.Tooltip("rain_1d:Q", format=".1f")],
                )
                line = base_c.mark_line(color="#C62828", strokeWidth=2.5, point=True).encode(
                    y=alt.Y("72h Surge Prob %:Q", title="72h Surge Risk (%)", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["date", alt.Tooltip("72h Surge Prob %:Q", format=".1f")],
                )
                st.altair_chart(
                    alt.layer(bars, line).resolve_scale(y="independent").properties(height=280, title=f"{sel_dist}: 3-week rainfall & 72h surge risk"),
                    width="stretch",
                )
            else:
                fc_df = fc_series[sel_dist]
                fc_chart = alt.Chart(fc_df).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("date:N", title="Date"),
                    y=alt.Y("rain_mm:Q", title="Daily Rain (mm)"),
                    xOffset="series:N",
                    color=alt.Color(
                        "series:N",
                        scale=alt.Scale(
                            domain=["1. Past Complete Days (Observed)", "1b. Today (Observed + Forecast)", "2. Expected Yesterday (Raw)", "3. Raw Forecast (+72h)", "4. Calibrated Expected (+72h)"],
                            range=["#1565C0", "#00897B", "#90A4AE", "#FFB74D", "#C62828"],
                        ),
                        legend=alt.Legend(orient="top", title=""),
                    ),
                    tooltip=["date", "series", alt.Tooltip("rain_mm:Q", format=".1f")],
                ).properties(height=280, title=f"{sel_dist}: Past Observed, Today (Obs + Fcst) & Next-72h Rain")
                st.altair_chart(fc_chart, width="stretch")

        st.subheader("All 14 districts visual risk ranking", anchor=False)
        rank_df = day_df[day_df["prob_y_surge_72h"].notna()].copy()
        if len(rank_df):
            rank_chart = alt.Chart(rank_df).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("district:N", sort="-x", title=""),
                x=alt.X("prob_72h_pct:Q", title="72h River Surge Probability (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Tier:N",
                    scale=alt.Scale(domain=["CRITICAL", "ALERT", "WATCH", "NORMAL"], range=["#C62828", "#EF6C00", "#F9A825", "#2E7D32"]),
                    legend=None,
                ),
                tooltip=["district", "Tier", alt.Tooltip("prob_72h_pct:Q", title="72h %"), alt.Tooltip("rain_3d_sum:Q", title="3d Rain (mm)", format=".1f")],
            ).properties(height=320)
            st.altair_chart(rank_chart, width="stretch")
            unavail_dists = day_df.loc[day_df["prob_y_surge_72h"].isna(), "district"].tolist()
            if unavail_dists:
                st.caption(f"Risk unavailable (excluded from score ranking): {', '.join(unavail_dists)}")
        else:
            st.info("All 14 districts: **risk unavailable** due to missing rainfall inputs (no score bars rendered).")

        with st.expander("View numeric district table"):
            cols_show = ["district", "Tier", "prob_72h_pct", "prob_24h_pct", "rain_3d_sum", "rain_30d_sum", "dam_storage_pct_max", "dam_inflow_max"]
            if not is_live:
                cols_show.extend(["river_rwl_z_max", "river_q_z_max"])
            else:
                cols_show.extend(["rain_3d_complete", "cal_forecast_rain_72h", "forecast_rain_72h", "rain_bias_mult"])
            tbl_df = day_df[cols_show].round(2).copy()
            for num_col in tbl_df.columns:
                if num_col not in ("district", "Tier") and tbl_df[num_col].isna().any():
                    tbl_df[num_col] = [f"{v:.2f}" if pd.notna(v) else "Unavailable" for v in tbl_df[num_col]]
            st.dataframe(tbl_df, hide_index=True, width="stretch")

# =====================================================================
# TAB 2: VISUAL PATTERNS & GLOBAL SHAP
# =====================================================================
with tab_patterns:
    st.subheader("What drives river flood surges across Kerala? (Visual SHAP & Patterns)", anchor=False)
    p1, p2 = st.columns(2)
    with p1:
        top_s = t_shap.head(10).copy()
        top_s["Factor"] = top_s["feature"].map(lambda k: PLAIN_LABELS.get(k, k))
        sh_melt = top_s.melt(
            id_vars=["Factor", "mean_abs_shap_river_present"],
            value_vars=["mean_abs_shap_river_present", "mean_abs_shap_river_missing"],
            var_name="Sensor Mode",
            value_name="Mean |SHAP|",
        )
        sh_melt["Sensor Mode"] = sh_melt["Sensor Mode"].map({
            "mean_abs_shap_river_present": "River Gauges Online",
            "mean_abs_shap_river_missing": "River Gauges Missing (Live)",
        })
        sh_chart = alt.Chart(sh_melt).mark_bar().encode(
            y=alt.Y("Factor:N", sort=alt.EncodingSortField("mean_abs_shap_river_present", order="descending"), title=""),
            x=alt.X("Mean |SHAP|:Q", title="Average SHAP Impact on Sealed 2025 Predictions"),
            color=alt.Color("Sensor Mode:N", scale=alt.Scale(domain=["River Gauges Online", "River Gauges Missing (Live)"], range=["#1565C0", "#EF6C00"]), legend=alt.Legend(orient="top")),
            yOffset="Sensor Mode:N",
            tooltip=["Factor", "Sensor Mode", alt.Tooltip("Mean |SHAP|:Q", format=".3f")],
        ).properties(height=360, title="Global SHAP Drivers: Online Gauges vs Live Missing-Gauge Mode")
        st.altair_chart(sh_chart, width="stretch")

    with p2:
        corr_s = t_corr["y_surge_72h"].drop(["y_surge_72h", "y_surge_24h"], errors="ignore").reset_index()
        corr_s.columns = ["Feature", "Pearson_r"]
        corr_s["Factor"] = corr_s["Feature"].map(lambda k: PLAIN_LABELS.get(k, k))
        corr_chart = alt.Chart(corr_s).mark_bar().encode(
            y=alt.Y("Factor:N", sort="-x", title=""),
            x=alt.X("Pearson_r:Q", title="Correlation with Next-72h River Surge (2018–2025)"),
            color=alt.condition(alt.datum.Pearson_r > 0, alt.value("#1565C0"), alt.value("#78909C")),
            tooltip=["Factor", alt.Tooltip("Pearson_r:Q", format=".3f")],
        ).properties(height=360, title="Linear Correlation of Hydro-Met Factors with 72h River Surges")
        st.altair_chart(corr_chart, width="stretch")

    pat_m = t_pat.melt(
        id_vars=["district", "surge_72h_rate_pct"],
        value_vars=["median_3d_rain_on_surge_mm", "median_3d_rain_normal_mm"],
        var_name="Condition",
        value_name="Median 3-Day Rain (mm)",
    )
    pat_m["Condition"] = pat_m["Condition"].map({
        "median_3d_rain_on_surge_mm": "During 72h Surge Days",
        "median_3d_rain_normal_mm": "During Normal Days",
    })
    pat_chart = alt.Chart(pat_m).mark_bar().encode(
        y=alt.Y("district:N", sort=alt.EncodingSortField("surge_72h_rate_pct", order="descending"), title=""),
        x=alt.X("Median 3-Day Rain (mm):Q", title="Median 3-Day Rainfall (mm)"),
        color=alt.Color("Condition:N", scale=alt.Scale(domain=["During 72h Surge Days", "During Normal Days"], range=["#C62828", "#90CAF9"]), legend=alt.Legend(orient="top")),
        yOffset="Condition:N",
        tooltip=["district", "Condition", alt.Tooltip("Median 3-Day Rain (mm):Q", format=".1f")],
    ).properties(height=340, title="District Rainfall Thresholds: Surge Days vs Normal Days (2018–2025)")
    st.altair_chart(pat_chart, width="stretch")

    with st.expander("View district patterns numbers"):
        st.dataframe(t_pat, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Expected Forecast Rain vs Actual Realized Rain Across Seasons (2025 Test)", anchor=False)
    st.caption(
        "Raw Open-Meteo forecasts under-predicted 2025 Pre-Monsoon (-40%) and SW Monsoon (-52%) rainfall. "
        "Causal 14-day adaptive bias calibration uses the past 14 days of realized-vs-forecast runs to remove seasonal drift automatically."
    )
    with st.container(horizontal=True):
        r72_r, r72_a = dash_kpi["rain72_raw"], dash_kpi["rain72_adp"]
        r24_r, r24_a = dash_kpi["rain24_raw"], dash_kpi["rain24_adp"]
        st.metric(
            "Next-72h Expected Rain Bias (2025)",
            f"{r72_a['pred_mean']:.1f} vs {r72_a['actual_mean']:.1f} mm ({r72_a['bias_pct']:+.1f}%)",
            f"Raw was {r72_r['pred_mean']:.1f} mm ({r72_r['bias_pct']:+.1f}%)",
        )
        st.metric(
            "Heavy >=50mm / 72h Hit Rate",
            f"{r72_a['heavy_hit_rate']*100:.1f}% (CSI {r72_a['heavy_csi']:.3f})",
            f"Up from {r72_r['heavy_hit_rate']*100:.1f}% (CSI {r72_r['heavy_csi']:.3f}) raw",
        )
        st.metric(
            "All-Year 24h Correlation (r)",
            f"{r24_a['pearson_r']:.3f} (MAE {r24_a['mae']:.2f} mm)",
            f"Raw {r24_r['pearson_r']:.3f} (MAE {r24_r['mae']:.2f} mm)",
        )

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        sub_rs = t_rain_seas[(t_rain_seas["lead"] == "Lead +1d") & (~t_rain_seas["season"].str.startswith("0."))].copy()
        rs_act = sub_rs[sub_rs["method"] == "Raw Open-Meteo"][["season", "actual_mean"]].rename(columns={"actual_mean": "mm_day"}).assign(Series="1. Actual Rain (Day 0)")
        rs_raw = sub_rs[sub_rs["method"] == "Raw Open-Meteo"][["season", "pred_mean"]].rename(columns={"pred_mean": "mm_day"}).assign(Series="2. Raw Forecast (24h)")
        rs_adp = sub_rs[sub_rs["method"] == "14d Adaptive Calibrated"][["season", "pred_mean"]].rename(columns={"pred_mean": "mm_day"}).assign(Series="3. 14d Adaptive Calibrated")
        rs_all = pd.concat([rs_act, rs_raw, rs_adp], ignore_index=True)
        rs_chart = alt.Chart(rs_all).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("season:N", title=""),
            y=alt.Y("mm_day:Q", title="Mean Daily Rainfall (mm/day, 2025)"),
            xOffset="Series:N",
            color=alt.Color("Series:N", scale=alt.Scale(domain=["1. Actual Rain (Day 0)", "2. Raw Forecast (24h)", "3. 14d Adaptive Calibrated"], range=["#1565C0", "#90A4AE", "#EF6C00"]), legend=alt.Legend(orient="top", title="")),
            tooltip=["season", "Series", alt.Tooltip("mm_day:Q", format=".2f")],
        ).properties(height=320, title="Seasonal 2025 Test: Actual vs Raw vs Calibrated Expected Rain")
        st.altair_chart(rs_chart, width="stretch")

    with r_col2:
        kg_sw = t_kseb_rain[t_kseb_rain["season"] == "3. SW Monsoon (Jun-Sep)"].copy()
        kg_m = kg_sw.melt(
            id_vars=["dam_gauge", "district"],
            value_vars=["gauge_mean_mm", "open_meteo_mean_mm"],
            var_name="Source",
            value_name="mm_day",
        )
        kg_m["Source"] = kg_m["Source"].map({"gauge_mean_mm": "Physical KSEB Catchment Gauge", "open_meteo_mean_mm": "Open-Meteo District Centroid"})
        kg_chart = alt.Chart(kg_m).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("dam_gauge:N", sort=alt.EncodingSortField("mm_day", order="descending"), title=""),
            x=alt.X("mm_day:Q", title="SW Monsoon Mean Rain (mm/day, 2020–2025)"),
            yOffset="Source:N",
            color=alt.Color("Source:N", scale=alt.Scale(domain=["Physical KSEB Catchment Gauge", "Open-Meteo District Centroid"], range=["#C62828", "#42A5F5"]), legend=alt.Legend(orient="top", title="")),
            tooltip=["dam_gauge", "district", "Source", alt.Tooltip("mm_day:Q", format=".1f")],
        ).properties(height=320, title="Highland Catchment Check: Physical KSEB Gauges vs Gridded Centroid")
        st.altair_chart(kg_chart, width="stretch")

# =====================================================================
# TAB 3: HONEST AUDIT & SEALED 2025 VERIFICATION
# =====================================================================
with tab_audit:
    st.subheader("Sealed 2025 Verification & River-Dropout Proof", anchor=False)
    st.caption("All features, extended KSEB dam variables, and dual Platt calibrators were frozen on **2022 only**, then tested **once** on sealed **2025** (`5,110` rows).")

    with st.container(horizontal=True):
        st.metric(
            "Sealed 2025 River-Present AP (24h / 72h)",
            f"{dash_kpi['r24_p']['pr_auc']:.3f} / {dash_kpi['r72_p']['pr_auc']:.3f}",
            f"ROC-AUC: {dash_kpi['r24_p']['roc_auc']:.3f} / {dash_kpi['r72_p']['roc_auc']:.3f}",
        )
        st.metric(
            "Sealed 2025 River-Missing AP (24h / 72h)",
            f"{dash_kpi['r24_m']['pr_auc']:.3f} / {dash_kpi['r72_m']['pr_auc']:.3f}",
            f"Up from {dash_kpi['nd24']['pr_auc']:.3f} / {dash_kpi['nd72']['pr_auc']:.3f} (No-Dropout)",
        )
        st.metric(
            "72h New-Onset Surge Recall / Prec",
            f"{dash_kpi['on72_p']['recall']*100:.1f}% / {dash_kpi['on72_p']['precision']*100:.1f}%",
            f"{dash_kpi['on72_m']['recall']*100:.1f}% / {dash_kpi['on72_m']['precision']*100:.1f}% when rivers missing",
        )
        st.metric(
            "2025 Tier Event Separation (72h)",
            f"{dash_kpi['norm_rate']:.1f}% -> {dash_kpi['crit_rate']:.1f}%",
            "Normal vs Critical (2025 Routed)",
        )

    fig1, fig2 = st.columns(2)
    with fig1:
        st.image(os.path.join(FIG_DIR, "phase2_1_fig1_river_dropout_lift.png"), caption="Sealed 2025 AP: River-Dropout preserves skill when live gauges are missing", width="stretch")
    with fig2:
        st.image(os.path.join(FIG_DIR, "phase2_1_fig2_calibration_2025.png"), caption="Sealed 2025 Calibration Reliability (River-Present vs River-Missing)", width="stretch")

    with st.expander("Detailed Evaluation Tables (Sealed 2025, 2022 Val) & Station Datum Shifts"):
        st.markdown("**Sealed 2025 Complete Results (`phase2_1_sealed_2025.csv`)**")
        st.dataframe(t_s25[["split", "target", "model", "pos", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]], hide_index=True, width="stretch")
        st.markdown("**Sealed 2025 New-Onset Surge Results (`phase2_1_onset_2025.csv`)**")
        st.dataframe(t_on25[["split", "target", "model", "pos", "pr_auc", "recall", "precision", "f1"]], hide_index=True, width="stretch")
        st.markdown("**2022 Validation Set Results (`phase2_1_val_2022.csv`)**")
        st.dataframe(t_v22[["split", "target", "model", "pos", "pr_auc", "roc_auc", "recall", "precision", "f1"]], hide_index=True, width="stretch")
        st.markdown("**Documented CWC Station Datum Corrections (`station_datum_shifts.csv`)**")
        st.dataframe(t_shifts, hide_index=True, width="stretch")
