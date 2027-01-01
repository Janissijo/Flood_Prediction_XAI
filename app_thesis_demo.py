"""
app_thesis_demo.py
------------------
Kerala River-Surge & DDMA Decision Console (Stage 4: 6h / 24h / 48h Rolling Alerts).
- Replaces 72h with 24h & 48h across all 14 districts (Stage 4 XGBoost, trained 2018-2023, calibrated 2024).
- Adds 4x-daily / hourly 6h / 24h / 48h gauge forecasts across 9 CWC Periyar & Pamba stations
  (live CWC FFS HHS + upstream gauge + KSEB dams + Open-Meteo hourly precipitation).
- Uses an interactive Leaflet zoomable map (ODbL 1.0 Taluk, LSGD/Panchayat, and River layers with
  Open-Meteo Copernicus 90m DEM <=15m lowland exposure context), a compact moving headline ticker,
  a Sensor Health popover, and inline plain-English SHAP drivers inside the Decision Card.
"""

from __future__ import annotations

import concurrent.futures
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
    build_district_leaflet_html,
    build_live_log_snapshot,
    build_ticker_html,
    build_ticker_items,
    check_headroom_verified,
    clean_live_ffs_hhs,
    compute_hourly_gauge_features,
    compute_live_rain_windows,
    find_missing_mapped_dams,
    format_shap_plain_reasons,
    parse_float_series,
    parse_gate_status,
    select_latest_dam_record,
    validate_open_meteo_payload,
    validate_previous_runs_payload,
    write_live_prediction_log,
)

st.set_page_config(
    page_title="Kerala River-Surge & DDMA Console (6h / 24h / 48h)",
    page_icon=":material/flood:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
BND_DIR = os.path.join(DATA_DIR, "boundaries")
PP_DIR = os.path.join(DATA_DIR, "hourly_periyar_pamba")
MOD_DIR = os.path.join(BASE_DIR, "outputs", "models")
TBL_DIR = os.path.join(BASE_DIR, "outputs", "tables")
LOG_DIR = os.environ.get("FLOOD_LOG_DIR") or os.path.join(BASE_DIR, "logs")

FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]

CWC_FFS_DATA_URL = "https://ffs.india-water.gov.in/iam/api/new-entry-data/specification/"
CWC_FFS_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://ffs.india-water.gov.in/",
    "User-Agent": "Mozilla/5.0",
}

PERIYAR_PAMBA_GAUGES = [
    {
        "station_code": "012-SWRDKOCHI", "station": "NEELEESWARAM", "basin": "Periyar",
        "district": "Ernakulam", "lat": 10.183611, "lon": 76.495556,
        "upstream_station": "VANDIPERIYAR", "kseb_dams": ["Idukki", "Idamalayar"],
        "warning_m": 9.0, "danger_m": 10.0,
    },
    {
        "station_code": "016-SWRDKOCHI", "station": "VANDIPERIYAR", "basin": "Periyar",
        "district": "Idukki", "lat": 9.573333, "lon": 77.090556,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 794.2, "danger_m": 795.2,
    },
    {
        "station_code": "011-SWRDKOCHI", "station": "ARANGALI", "basin": "Chalakudy/Periyar",
        "district": "Thrissur", "lat": 10.286111, "lon": 76.322222,
        "upstream_station": None, "kseb_dams": ["Sholayar", "Poringalkuthu"],
        "warning_m": 7.1, "danger_m": 8.1,
    },
    {
        "station_code": "018-SWRDKOCHI", "station": "MALAKKARA", "basin": "Pamba",
        "district": "Pathanamthitta", "lat": 9.329167, "lon": 76.663889,
        "upstream_station": "MADAMON", "kseb_dams": ["Pamba", "Anathode", "Moozhiyar"],
        "warning_m": 6.0, "danger_m": 7.0,
    },
    {
        "station_code": "038-SWRDKOCHI", "station": "MADAMON", "basin": "Pamba",
        "district": "Pathanamthitta", "lat": 9.363889, "lon": 76.837778,
        "upstream_station": None, "kseb_dams": ["Pamba", "Anathode", "Moozhiyar"],
        "warning_m": 100.0, "danger_m": 101.0,
    },
    {
        "station_code": "032-SWRDKOCHI", "station": "MANIKAL", "basin": "Pamba",
        "district": "Kottayam", "lat": 9.531111, "lon": 76.912222,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 77.4, "danger_m": 78.4,
    },
    {
        "station_code": "017-SWRDKOCHI", "station": "KALLOOPPARA", "basin": "Manimala/Pamba",
        "district": "Pathanamthitta", "lat": 9.403611, "lon": 76.650278,
        "upstream_station": "PULLAKKAYAR", "kseb_dams": [],
        "warning_m": 5.0, "danger_m": 6.0,
    },
    {
        "station_code": "020-SWRDKOCHI", "station": "THUMPAMON", "basin": "Achankovil/Pamba",
        "district": "Pathanamthitta", "lat": 9.227778, "lon": 76.700000,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 9.0, "danger_m": 10.0,
    },
    {
        "station_code": "035-SWRDKOCHI", "station": "PULLAKKAYAR", "basin": "Manimala/Pamba",
        "district": "Kottayam", "lat": 9.574444, "lon": 76.886111,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 96.2, "danger_m": 97.2,
    },
]

PLAIN_LABELS = {
    "rain_30d_sum": "30-day rain buildup",
    "rain_14d_sum": "14-day recent rain",
    "rain_7d_sum": "7-day cumulative rain",
    "rain_3d_sum": "3-day rain burst",
    "rain_2d_sum": "2-day rain burst",
    "rain_1d": "24h / today rain",
    "rain_burst_ratio": "Flash-burst ratio (3d/30d)",
    "rain_zscore": "Daily rain anomaly",
    "water_balance_1d": "Water excess (Rain - ET0)",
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
    # Hourly gauge feature labels
    "rain_1h": "Last 1h gauge rain",
    "rain_3h": "Last 3h gauge rain",
    "rain_6h": "Last 6h gauge rain",
    "rain_12h": "Last 12h gauge rain",
    "rain_24h": "Last 24h gauge rain",
    "rain_48h": "Last 48h gauge rain",
    "rain_7d": "7-day basin rain",
    "rain_14d": "14-day basin rain",
    "rain_30d": "30-day basin rain",
    "rain_burst_6h_48h": "Short 6h/48h burst ratio",
    "elevation_m": "Gauge baseline elevation",
    "hour_ist": "Time of day (IST)",
    "rwl_z_latest": "Current CWC water level (Z)",
    "obs_age_h": "CWC reading age (hours)",
    "dh_6h": "6-hour river level change",
    "dh_12h": "12-hour river level change",
    "dh_24h": "24-hour river level change",
    "dh_48h": "48-hour river level change",
    "rwl_z_max_24h": "24h peak water level (Z)",
    "up_rwl_z": "Upstream CWC gauge level (Z)",
    "up_dh_6h": "Upstream 6h river rise",
}

TIER_COLORS = {
    "CRITICAL": "#B91C1C",
    "ALERT": "#D97706",
    "WATCH": "#EAB308",
    "NORMAL": "#15803D",
    "Risk unavailable": "#64748B",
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

DIST_ALIASES = {
    "Palghat": "Palakkad", "Trichur": "Thrissur", "Pattanamtitta": "Pathanamthitta",
    "Kasargod": "Kasaragod", "Allepey": "Alappuzha", "Trivandrum": "Thiruvananthapuram",
    "Quilon": "Kollam", "Calicut": "Kozhikode", "Cannanore": "Kannur", "Cochin": "Ernakulam",
}


def norm_dist(s: str) -> str:
    s = str(s).strip().title()
    return DIST_ALIASES.get(s, s)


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


def apply_platt(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def tier_from_cal(prob: float, cal_entry: dict) -> tuple[str, str, str]:
    """Classify calibrated probability into NORMAL/WATCH/ALERT/CRITICAL using frozen calibration cutoffs."""
    if pd.isna(prob):
        return (
            "Risk unavailable",
            "Missing required rainfall inputs — verify local gauges and official IMD/KSDMA bulletins directly.",
            TIER_COLORS["Risk unavailable"],
        )
    th_w = float(cal_entry.get("th_watch", 0.15))
    th_a = float(cal_entry.get("th_alert", 0.35))
    th_c = float(cal_entry.get("th_critical", 0.60))
    if prob >= th_c:
        return ("CRITICAL", "High river-surge readiness: verify gauges & downstream exposure; follow official IMD/KSDMA alerts.", TIER_COLORS["CRITICAL"])
    if prob >= th_a:
        return ("ALERT", "Alert readiness: inspect low-lying river reaches & reservoir releases; monitor IMD/KSDMA.", TIER_COLORS["ALERT"])
    if prob >= th_w:
        return ("WATCH", "Watch status: monitor drains, upstream rainfall, and reservoir storage trends.", TIER_COLORS["WATCH"])
    return ("NORMAL", "Routine monitoring alongside official IMD/KSDMA bulletins.", TIER_COLORS["NORMAL"])


def render_iframe_safe(html_str: str, height: int = 480) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height, width="stretch")
    else:
        st.components.v1.html(html_str, height=height)


@st.cache_resource
def load_all_models(cache_ver: str):
    """Load Stage 4 (14-district 24h/48h) and Hourly Periyar/Pamba (6h/24h/48h) models + explainers."""
    with open(os.path.join(MOD_DIR, "stage4_dist_calibration.json"), encoding="utf-8") as f:
        s4_cal = json.load(f)
    s4_models = {}
    s4_explainers = {}
    for key, info in s4_cal["models"].items():
        clf = xgb.XGBClassifier()
        clf.load_model(os.path.join(MOD_DIR, info["model_file"]))
        s4_models[key] = (clf, info)
        s4_explainers[key] = shap.TreeExplainer(clf)

    with open(os.path.join(MOD_DIR, "hourly_pp_calibration.json"), encoding="utf-8") as f:
        pp_cal = json.load(f)
    pp_models = {}
    pp_explainers = {}
    for key, info in pp_cal["models"].items():
        clf = xgb.XGBClassifier()
        clf.load_model(os.path.join(MOD_DIR, info["model_file"]))
        pp_models[key] = (clf, info)
        pp_explainers[key] = shap.TreeExplainer(clf)

    return s4_cal, s4_models, s4_explainers, pp_cal, pp_models, pp_explainers


@st.cache_data(ttl=3600)
def load_assets(cache_ver: str):
    """Load precomputed Stage 4 & Hourly replay data, ODbL boundaries, and audit tables."""
    df_dist = pd.read_parquet(os.path.join(DATA_DIR, "stage4_dist_48h_scored_2018_2026.parquet"))
    df_pp = pd.read_parquet(os.path.join(PP_DIR, "hourly_pp_scored_2018_2026.parquet"))

    with open(os.path.join(DATA_DIR, "kerala_district_centroids.json"), encoding="utf-8") as f:
        centroids = json.load(f)
    with open(os.path.join(DATA_DIR, "phase2_1_norm_stats.json"), encoding="utf-8") as f:
        norm_stats = json.load(f)
    with open(os.path.join(PP_DIR, "gauge_norm_stats.json"), encoding="utf-8") as f:
        pp_norm = json.load(f)
    with open(os.path.join(PP_DIR, "gauge_surge_profiles.json"), encoding="utf-8") as f:
        pp_profiles = json.load(f)
    with open(os.path.join(BND_DIR, "district_surge_profiles.json"), encoding="utf-8") as f:
        dist_profiles = json.load(f)
    with open(os.path.join(DATA_DIR, "kerala_districts_wgs84.geojson"), encoding="utf-8") as f:
        geojson_dist = json.load(f)
    with open(os.path.join(BND_DIR, "kerala_taluks_odbl.geojson"), encoding="utf-8") as f:
        geojson_taluk = json.load(f)
    with open(os.path.join(BND_DIR, "kerala_lsgd_odbl.geojson"), encoding="utf-8") as f:
        geojson_lsgd = json.load(f)
    with open(os.path.join(BND_DIR, "kerala_rivers_odbl.geojson"), encoding="utf-8") as f:
        geojson_rivers = json.load(f)
    with open(os.path.join(DATA_DIR, "kerala_sensors_map.json"), encoding="utf-8") as f:
        sensors_map = json.load(f)

    df_topo = pd.read_csv(os.path.join(DATA_DIR, "kerala_districts_fixed_topographic_features.csv"))
    df_topo["district"] = df_topo["ADM2_NAME"].map(norm_dist)
    topo_map = df_topo.set_index("district")[["elevation", "slope", "hand", "twi"]].to_dict("index")

    t_s4_eval = pd.read_csv(os.path.join(TBL_DIR, "stage4_dist_eval_2025_2026.csv"))
    t_pp_eval = pd.read_csv(os.path.join(TBL_DIR, "hourly_pp_eval_2025_2026.csv"))
    t_shap = pd.read_csv(os.path.join(TBL_DIR, "phase2_1_shap_importance.csv"))
    t_shifts = pd.read_csv(os.path.join(TBL_DIR, "station_datum_shifts.csv"))
    return (
        df_dist, df_pp, centroids, norm_stats, pp_norm, pp_profiles, dist_profiles,
        geojson_dist, geojson_taluk, geojson_lsgd, geojson_rivers, sensors_map, topo_map,
        t_s4_eval, t_pp_eval, t_shap, t_shifts,
    )


@st.cache_data(ttl=900)
def fetch_live_feeds(centroids_json: str):
    """Fetch Open-Meteo daily + hourly rainfall for districts and Periyar/Pamba gauges, plus KSEB live.json."""
    centroids = json.loads(centroids_json)
    dists = sorted(centroids.keys())
    lats = ",".join(str(centroids[d]["lat"]) for d in dists)
    lons = ",".join(str(centroids[d]["lon"]) for d in dists)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&past_days=30&forecast_days=4"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&current=wind_speed_10m,wind_gusts_10m,wind_direction_10m,pressure_msl"
        "&timezone=Asia/Kolkata"
    )
    om_res, om_err = None, None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=18) as r:
            om_res = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        om_err = str(e)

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

    # Hourly rainfall for 9 Periyar & Pamba gauges
    pp_om_res = None
    try:
        glats = ",".join(str(g["lat"]) for g in PERIYAR_PAMBA_GAUGES)
        glons = ",".join(str(g["lon"]) for g in PERIYAR_PAMBA_GAUGES)
        u_pp = (
            f"https://api.open-meteo.com/v1/forecast?latitude={glats}&longitude={glons}"
            "&past_days=31&forecast_days=3&hourly=precipitation&timezone=Asia/Kolkata"
        )
        req_pp = urllib.request.Request(u_pp, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_pp, timeout=18) as rpp:
            pp_om_res = json.loads(rpp.read().decode("utf-8"))
    except Exception:
        pp_om_res = None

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
    return om_res, om_err, pr_res, pp_om_res, dam_live, dam_src, dists


@st.cache_data(ttl=600)
def fetch_live_rainviewer_radar():
    """Fetch timestamped RainViewer radar frames (last ~2h, 10-min steps, no key)."""
    try:
        r = requests.get("https://api.rainviewer.com/public/weather-maps.json", timeout=6)
        if r.status_code != 200:
            return []
        j = r.json()
        past = (j.get("radar") or {}).get("past") or []
        host = j.get("host") or ""
        frames = []
        ist_tz = timezone(timedelta(hours=5, minutes=30))
        for item in past[-13:]:
            path = item.get("path") or ""
            ts_unix = item.get("time")
            if host and path:
                lbl = datetime.fromtimestamp(int(ts_unix), tz=ist_tz).strftime("%H:%M IST") if ts_unix else "Radar"
                frames.append({"url": f"{host}{path}/256/{{z}}/{{x}}/{{y}}/2/1_1.png", "label": lbl})
        return frames
    except Exception:
        return []


@st.cache_data(ttl=900)
def fetch_live_cloud_profile(lat: float, lon: float):
    """Fetch hourly cloud cover (low/mid/high), rain rate (mm/hr), and CAPE for one district centroid."""
    try:
        u = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&past_days=1&forecast_days=2"
            "&hourly=cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,precipitation,cape"
            "&timezone=Asia/Kolkata"
        )
        r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if r.status_code != 200:
            return pd.DataFrame()
        hr = r.json().get("hourly") or {}
        df_c = pd.DataFrame({
            "dt_str": hr.get("time", []),
            "cloud_pct": pd.to_numeric(hr.get("cloud_cover", []), errors="coerce"),
            "cloud_low_pct": pd.to_numeric(hr.get("cloud_cover_low", []), errors="coerce"),
            "cloud_mid_pct": pd.to_numeric(hr.get("cloud_cover_mid", []), errors="coerce"),
            "cloud_high_pct": pd.to_numeric(hr.get("cloud_cover_high", []), errors="coerce"),
            "rain_mm_hr": pd.to_numeric(hr.get("precipitation", []), errors="coerce"),
            "cape_jkg": pd.to_numeric(hr.get("cape", []), errors="coerce"),
        })
        if len(df_c):
            df_c["dt"] = pd.to_datetime(df_c["dt_str"], errors="coerce")
            df_c = df_c.dropna(subset=["dt"])
            df_c["intensity"] = np.select(
                [df_c["rain_mm_hr"] >= 35.5, df_c["rain_mm_hr"] >= 7.6, df_c["rain_mm_hr"] >= 2.5, df_c["rain_mm_hr"] > 0.0],
                ["Very Heavy (>35.5mm/h)", "Heavy (7.6-35.5)", "Moderate (2.5-7.5)", "Light (<2.5)"],
                default="Dry (0 mm/h)",
            )
        return df_c
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600)
def fetch_live_cwc_ffs_periyar_pamba():
    """Fetch near-live CWC Flood Forecasting hourly HHS observations in parallel (max ~6s)."""
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    since_iso = (now_ist - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00")
    raw_by_station = {}
    errors_by_station = {}

    def _one(g):
        code = g["station_code"]
        st_name = g["station"]
        spec = {
            "where": {
                "expression": {
                    "valueIsRelationField": False,
                    "fieldName": "id.stationCode",
                    "operator": "eq",
                    "value": code,
                }
            },
            "and": {
                "expression": {
                    "valueIsRelationField": False,
                    "fieldName": "id.dataTime",
                    "operator": "gt",
                    "value": since_iso,
                }
            },
        }
        try:
            r = requests.get(
                CWC_FFS_DATA_URL,
                params={"specification": json.dumps(spec, separators=(",", ":"))},
                headers=CWC_FFS_HEADERS,
                timeout=(5, 6),
            )
            if r.status_code != 200:
                return st_name, [], f"HTTP {r.status_code}"
            arr = r.json()
            return st_name, (arr if isinstance(arr, list) else []), None
        except Exception as exc:
            return st_name, [], type(exc).__name__

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PERIYAR_PAMBA_GAUGES)) as pool:
        for st_name, rows, err in pool.map(_one, PERIYAR_PAMBA_GAUGES):
            raw_by_station[st_name] = rows
            if err:
                errors_by_station[st_name] = err

    return raw_by_station, errors_by_station, now_ist.strftime("%Y-%m-%d %H:%M IST")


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
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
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
        if not is_cur or not (45.0 <= lon <= 100.0 and 0.0 <= lat <= 30.0):
            continue
        track_segments = []
        geom_url = (props.get("url") or {}).get("geometry")
        if geom_url:
            try:
                gr = requests.get(geom_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
                if gr.status_code == 200 and gr.text.strip():
                    for gfeat in gr.json().get("features", []):
                        geom = gfeat.get("geometry", {})
                        gtype = geom.get("type")
                        gp = gfeat.get("properties", {})
                        seg_kind = "Forecast Track" if str(gp.get("forecast", "")).lower() == "true" else "Observed Track"
                        lines = [geom.get("coordinates", [])] if gtype == "LineString" else (geom.get("coordinates", []) if gtype == "MultiLineString" else [])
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
            "lat": lat, "lon": lon,
            "datemodified": str(props.get("datemodified", ""))[:16].replace("T", " "),
            "report_url": (props.get("url") or {}).get("report", ""),
            "track_points": track_segments,
        })
    if not active_storms:
        return {"status": "none", "checked_ist": checked_ist, "storms": []}
    return {"status": "active", "checked_ist": checked_ist, "storms": active_storms}


def _parse_dams(dam_live, dists: list[str], now_ist: datetime):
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
    dam_rows_dist = {d: [] for d in dists}
    dam_rows_by_name = {}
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
            tier, stage_lbl = 0, "Unavailable"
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
            row_metric = {
                "spct": spct,
                "hr": (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan,
                "rule_hr": (rule_lvl - wl) if (pd.notna(rule_lvl) and pd.notna(wl)) else np.nan,
                "tier": tier,
                "spill": spill if pd.notna(spill) else 0.0,
                "inflow": inflow,
                "outflow": outflow,
                "net": (inflow - outflow) if (pd.notna(inflow) and pd.notna(outflow)) else np.nan,
            }
            if dname:
                dam_rows_by_name[dname] = row_metric
            for td in DAM_NAME_TO_DIST.get(dname, []):
                dam_rows_dist[td].append(row_metric)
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
                    "name": md, "phys_dist": "", "obs_date": "Unavailable", "obs_age_hours": None,
                    "obs_stale": True, "stage": "Unavailable", "spillway": None, "spill_txt": "unavailable",
                    "gate_status": "unknown", "gate_open": False, "is_flagged": False,
                    "is_confirmed_clear": False, "missing_from_feed": True,
                    "headroom_verified": False, "headroom_note": "Dam missing from live feed — headroom unverified",
                    "remarks": "",
                })
    return dam_meta, dam_rows_dist, dam_rows_by_name, dam_details


def build_live_stage4_and_gauges(
    om_res, pr_res, pp_om_res, dam_live, dists, norm_stats, topo_map,
    s4_models, pp_models, pp_norm, ffs_raw_by_station, ffs_errors,
):
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    today_iso = now_ist.strftime("%Y-%m-%d")
    now_hr = pd.Timestamp(now_ist.replace(tzinfo=None)).floor("h")
    doy = now_ist.timetuple().tm_yday

    ok_om, om_schema_err = validate_open_meteo_payload(om_res, len(dists), today_iso)
    if not ok_om:
        return None, pd.DataFrame(), {}, {}, {
            "available": False, "last_update": "Unavailable", "age_hours": None,
            "is_stale": True, "om_error": om_schema_err, "ffs_live_count": 0, "ffs_stale_names": [],
        }

    # 14-day adaptive forecast ratio (Previous Runs)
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

    dam_meta, dam_rows_dist, dam_rows_by_name, dam_details = _parse_dams(dam_live, dists, now_ist)

    # ---- Score 14 Districts (Stage 4: No-River 24h & 48h live) ----
    records = []
    fc_series = {}
    for idx, dname in enumerate(dists):
        dl = om_res[idx]["daily"]
        times = dl["time"]
        t_idx = times.index(today_iso)
        rains = parse_float_series(dl["precipitation_sum"])
        et0s = parse_float_series(dl["et0_fao_evapotranspiration"])
        rw = compute_live_rain_windows(rains, t_idx)
        r1, r2, r3 = rw["rain_1d"], rw["rain_2d_sum"], rw["rain_3d_sum"]
        r7, r14, r30 = rw["rain_7d_sum"], rw["rain_14d_sum"], rw["rain_30d_sum"]
        r3_complete = rw["rain_3d_complete"]
        # 48h raw forecast (next 2 forecast days)
        fc_48_slice = rains[t_idx + 1: min(len(rains), t_idx + 3)]
        f48 = float(sum(fc_48_slice)) if (len(fc_48_slice) and not any(pd.isna(x) for x in fc_48_slice)) else float("nan")
        rain_null_days = int(sum(pd.isna(x) for x in rains[:min(len(rains), t_idx + 3)]))

        if dname in pr_daily_by_dist and pd.notna(state_ratio):
            dd_p = pr_daily_by_dist[dname].tail(14)
            d_ratio = float(np.clip((dd_p["act"].sum() + 10.0) / (dd_p["exp"].sum() + 10.0), 0.75, 2.50))
            bias_mult = round(0.5 * d_ratio + 0.5 * state_ratio, 3)
        else:
            bias_mult = float("nan")
        if pd.notna(f48) and pd.notna(bias_mult):
            cal_fc = [
                float(np.clip(rains[i] * bias_mult, 0.0, 350.0)) if rains[i] >= 0.15 else rains[i]
                for i in range(t_idx + 1, min(len(rains), t_idx + 3))
            ]
            f48_cal = round(float(sum(cal_fc)), 1)
        else:
            f48_cal = float("nan")

        ns = norm_stats[dname]
        tp = topo_map[dname]
        d_list = dam_rows_dist[dname]
        has_d = len(d_list) > 0
        sp_vals = [x["spct"] for x in d_list if pd.notna(x["spct"])]
        hr_vals = [x["hr"] for x in d_list if pd.notna(x["hr"])]
        rh_vals = [x["rule_hr"] for x in d_list if pd.notna(x["rule_hr"])]
        in_vals = [x["inflow"] for x in d_list if pd.notna(x["inflow"])]
        out_vals = [x["outflow"] for x in d_list if pd.notna(x["outflow"])]
        net_vals = [x["net"] for x in d_list if pd.notna(x["net"])]

        cur_w = om_res[idx].get("current") or {}
        et0_today = et0s[t_idx] if pd.notna(et0s[t_idx]) else 3.5
        rec = {
            "date": times[t_idx],
            "district": dname,
            "rain_1d": r1, "rain_2d_sum": r2, "rain_3d_sum": r3, "rain_3d_complete": r3_complete,
            "rain_7d_sum": r7, "rain_14d_sum": r14, "rain_30d_sum": r30,
            "rain_burst_ratio": (r3 / (r30 + 1.0)) if (pd.notna(r3) and pd.notna(r30)) else float("nan"),
            "rain_zscore": ((r1 - ns["rain_mean"]) / ns["rain_std"]) if pd.notna(r1) else float("nan"),
            "water_balance_1d": (r1 - et0_today) if pd.notna(r1) else float("nan"),
            "forecast_rain_48h": f48,
            "cal_forecast_rain_48h": f48_cal,
            "rain_bias_mult": bias_mult,
            "rain_null_days": rain_null_days,
            "wind_speed_10m": parse_num(cur_w.get("wind_speed_10m")),
            "wind_gusts_10m": parse_num(cur_w.get("wind_gusts_10m")),
            "wind_direction_10m": parse_num(cur_w.get("wind_direction_10m")),
            "pressure_msl": parse_num(cur_w.get("pressure_msl")),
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
            "active_mode": "no_river",
        }
        for rc in FEAT_RIVERS:
            rec[rc] = np.nan
        records.append(rec)

        w_start = max(0, t_idx - 10)
        w_end = min(len(times), t_idx + 3)
        exp_map = dict(zip(pr_daily_by_dist[dname]["date"], pr_daily_by_dist[dname]["exp"])) if dname in pr_daily_by_dist else {}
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
                chart_rows.append({"date": dt_i, "rain_mm": rains[i], "series": "3. Raw Forecast (+48h)"})
                if pd.notna(bias_mult):
                    cal_v = float(np.clip(rains[i] * bias_mult, 0.0, 350.0)) if rains[i] >= 0.15 else rains[i]
                    chart_rows.append({"date": dt_i, "rain_mm": cal_v, "series": "4. Calibrated Expected (+48h)"})
        fc_series[dname] = pd.DataFrame(chart_rows)

    df_live = pd.DataFrame(records)
    for h_key, out_col in [("no_river_24h", "prob_24h"), ("no_river_48h", "prob_48h")]:
        clf, cal_info = s4_models[h_key]
        X_sub = df_live[cal_info["features"]].astype(float)
        raw_p = clf.predict_proba(X_sub)[:, 1]
        df_live[out_col] = apply_platt(raw_p, cal_info["platt_coef"], cal_info["platt_intercept"])
    df_live["prob_no_river_24h"] = df_live["prob_24h"]
    df_live["prob_no_river_48h"] = df_live["prob_48h"]
    df_live = apply_missing_rain_risk_guard(df_live)

    # ---- Score 9 Periyar & Pamba Gauges (Hourly 6h / 24h / 48h) ----
    # Clean CWC FFS HHS first so upstream gauges are available
    hhs_clean_map = {}
    for g in PERIYAR_PAMBA_GAUGES:
        sname = g["station"]
        hhs_clean_map[sname] = clean_live_ffs_hhs(sname, ffs_raw_by_station.get(sname, []), pp_norm[sname])

    pp_rows = []
    valid_pp_rain = isinstance(pp_om_res, list) and len(pp_om_res) == len(PERIYAR_PAMBA_GAUGES)
    for g_idx, g in enumerate(PERIYAR_PAMBA_GAUGES):
        sname = g["station"]
        if valid_pp_rain:
            h_obj = pp_om_res[g_idx].get("hourly", {})
            df_hr = pd.DataFrame({
                "dt": pd.to_datetime(h_obj.get("time", []), errors="coerce"),
                "precip_mm": pd.to_numeric(h_obj.get("precipitation", []), errors="coerce"),
            }).dropna(subset=["dt"])
        else:
            df_hr = pd.DataFrame(columns=["dt", "precip_mm"])

        up_name = g["upstream_station"]
        up_hhs = hhs_clean_map.get(up_name) if up_name else None
        up_norm_info = pp_norm.get(up_name) if up_name else None

        # Reservoir features for downstream gauge
        g_dams = [dam_rows_by_name[dn] for dn in g["kseb_dams"] if dn in dam_rows_by_name]
        if g_dams:
            sp_g = [x["spct"] for x in g_dams if pd.notna(x["spct"])]
            hr_g = [x["hr"] for x in g_dams if pd.notna(x["hr"])]
            in_g = [x["inflow"] for x in g_dams if pd.notna(x["inflow"])]
            out_g = [x["outflow"] for x in g_dams if pd.notna(x["outflow"])]
            dam_row_g = {
                "dam_storage_pct_max": max(sp_g) if sp_g else np.nan,
                "dam_headroom_min_m": min(hr_g) if hr_g else np.nan,
                "dam_spillway_sum": sum(x["spill"] for x in g_dams),
                "dam_inflow_max": max(in_g) if in_g else np.nan,
                "dam_outflow_sum": sum(out_g) if out_g else np.nan,
            }
        else:
            dam_row_g = {}

        feat_dict = compute_hourly_gauge_features(
            sname, g, pp_norm[sname], hhs_clean_map[sname], df_hr, now_hr,
            up_hhs_series=up_hhs, up_norm_info=up_norm_info, dam_row=dam_row_g,
        )
        feat_dict["fetch_error"] = ffs_errors.get(sname)
        feat_dict["warning_m"] = g["warning_m"]
        feat_dict["danger_m"] = g["danger_m"]
        pp_rows.append(feat_dict)

    df_pp_live = pd.DataFrame(pp_rows)
    for hz in ("6h", "24h", "48h"):
        probs = []
        modes = []
        for r_idx, row in df_pp_live.iterrows():
            if not bool(row["rain_available"]):
                probs.append(float("nan"))
                modes.append("unavailable")
                continue
            use_river = bool(row["is_gauge_fresh"])
            mkey = f"{'with_river' if use_river else 'no_river'}_{hz}"
            clf, cal_info = pp_models[mkey]
            X_row = pd.DataFrame([row])[cal_info["features"]].astype(float)
            raw_p = clf.predict_proba(X_row)[:, 1]
            cal_p = float(apply_platt(raw_p, cal_info["platt_coef"], cal_info["platt_intercept"])[0])
            probs.append(cal_p)
            modes.append("with_river" if use_river else "no_river")
        df_pp_live[f"prob_{hz}"] = probs
        if hz == "6h":
            df_pp_live["pp_mode"] = modes

    ffs_live_count = int(df_pp_live["is_gauge_fresh"].sum()) if len(df_pp_live) else 0
    ffs_stale_names = [
        f"{r['station']}" + (f" ({r['obs_age_h']:.0f}h)" if pd.notna(r["obs_age_h"]) else " (offline)")
        for _, r in df_pp_live.iterrows() if not bool(r["is_gauge_fresh"])
    ]
    dam_meta["ffs_live_count"] = ffs_live_count
    dam_meta["ffs_total_count"] = len(PERIYAR_PAMBA_GAUGES)
    dam_meta["ffs_stale_names"] = ffs_stale_names
    dam_meta["ffs_errors"] = dict(ffs_errors)

    # Safe local live audit log
    try:
        log_path = os.path.join(LOG_DIR, "live_predictions_log.csv")
        snap = build_live_log_snapshot(
            df_live,
            dam_meta,
            now_ist,
            s4_models["no_river_24h"][1],
            platt_72h=None,
            platt_48h=s4_models["no_river_48h"][1],
        )
        write_live_prediction_log(log_path, snap)
    except Exception:
        pass

    return df_live, df_pp_live, fc_series, dam_details, dam_meta


# ==============================================================================
# LOAD ARTIFACTS
# ==============================================================================
CACHE_VER = "stage4_6h_24h_48h_v1"
s4_cal, s4_models, s4_explainers, pp_cal, pp_models, pp_explainers = load_all_models(CACHE_VER)
(
    df_dist, df_pp, centroids, norm_stats, pp_norm, pp_profiles, dist_profiles,
    geojson_dist, geojson_taluk, geojson_lsgd, geojson_rivers, sensors_map, topo_map,
    t_s4_eval, t_pp_eval, t_shap, t_shifts,
) = load_assets(CACHE_VER)

DISTRICTS = sorted(df_dist["district"].unique().tolist())

# Index boundaries by district for fast per-district Leaflet payloads
dist_feat_map = {
    norm_dist(f["properties"].get("district") or f["properties"].get("ADM2_NAME", "")): f
    for f in geojson_dist["features"]
}
taluk_by_dist = {d: [] for d in DISTRICTS}
for ft in geojson_taluk["features"]:
    dn = norm_dist(ft["properties"].get("district", ""))
    if dn in taluk_by_dist:
        taluk_by_dist[dn].append(ft)
lsgd_by_dist = {d: [] for d in DISTRICTS}
for fl in geojson_lsgd["features"]:
    dn = norm_dist(fl["properties"].get("district", ""))
    if dn in lsgd_by_dist:
        lsgd_by_dist[dn].append(fl)

if "sel_dist" not in st.session_state:
    st.session_state["sel_dist"] = "Pathanamthitta"

# ==============================================================================
# TOP BAR, MODE SWITCH & MOVING TICKER
# ==============================================================================
st.markdown("### :material/flood: Kerala River-Surge & DDMA Decision Console `(6h / 24h / 48h)`")

ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([2.2, 1.8, 1.6, 1.2], vertical_alignment="bottom")
with ctrl_c1:
    mode_options = ["Live Rolling Feed", "Replay 2018-2026 Events"]
    if hasattr(st, "segmented_control"):
        mode_choice = st.segmented_control("Operation Mode", mode_options, default="Live Rolling Feed", label_visibility="collapsed") or "Live Rolling Feed"
    else:
        mode_choice = st.radio("Operation Mode", mode_options, horizontal=True, label_visibility="collapsed")
    is_live = mode_choice == "Live Rolling Feed"

with ctrl_c2:
    if is_live:
        slot_label = "Auto (Live IST hour)"
        sel_date_ts = None
    else:
        all_dates = pd.to_datetime(sorted(df_dist["date"].unique()))
        sel_yr = st.selectbox("Replay Year", sorted(all_dates.year.unique(), reverse=True), index=0)
        yr_dates = [d.strftime("%Y-%m-%d") for d in all_dates[all_dates.year == sel_yr]]
        def_dt = "2026-08-05" if (sel_yr == 2026 and "2026-08-05" in yr_dates) else ("2025-07-26" if (sel_yr == 2025 and "2025-07-26" in yr_dates) else yr_dates[-1])
        sel_dt_str = st.selectbox("Date", yr_dates, index=yr_dates.index(def_dt))
        sel_date_ts = pd.Timestamp(sel_dt_str)
        slot_label = st.selectbox("Synoptic Hour (IST)", ["14:00", "08:00", "20:00", "02:00"], index=0)

with ctrl_c3:
    sel_dist = st.selectbox("Focus District (Map Zoom)", DISTRICTS, index=DISTRICTS.index(st.session_state["sel_dist"]))
    st.session_state["sel_dist"] = sel_dist

# Gather Live or Replay state
gdacs_info = fetch_gdacs_nio_cyclones() if is_live else {"status": "none", "checked_ist": "Replay", "storms": []}
radar_frames = fetch_live_rainviewer_radar() if is_live else []
cloud_df = fetch_live_cloud_profile(float(centroids[sel_dist]["lat"]), float(centroids[sel_dist]["lon"])) if is_live else pd.DataFrame()
if is_live:
    with st.spinner("Fetching Open-Meteo hourly/daily rain, CWC FFS Periyar/Pamba gauges & KSEB dams..."):
        om_res, om_err, pr_res, pp_om_res, dam_live, dam_src, dists_sorted = fetch_live_feeds(json.dumps(centroids, sort_keys=True))
        ffs_raw, ffs_errors, ffs_checked_ist = fetch_live_cwc_ffs_periyar_pamba()
        df_day, df_pp_day, fc_series, dam_details, dam_meta = build_live_stage4_and_gauges(
            om_res, pr_res, pp_om_res, dam_live, dists_sorted, norm_stats, topo_map,
            s4_models, pp_models, pp_norm, ffs_raw, ffs_errors,
        )
    if df_day is None:
        st.error(f"Live Open-Meteo rainfall feed invalid ({dam_meta.get('om_error') or om_err}). Switch to 'Replay 2018-2026 Events' for historical inspection.")
        st.stop()
    status_label = f"Live ({df_day['date'].iloc[0]})"
    cal_48_meta = s4_cal["models"]["no_river_48h"]
    cal_24_meta = s4_cal["models"]["no_river_24h"]
    rain_null_cnt = int((~df_day["risk_available"]).sum()) if "risk_available" in df_day.columns else 0
else:
    df_day = df_dist[df_dist["date"].astype(str) == sel_dt_str].copy()
    if not len(df_day):
        st.error(f"No replay archive rows found for {sel_dt_str}.")
        st.stop()
    has_river_row = bool((df_day["has_river_sensor"] == 1).any())
    df_day["prob_24h"] = np.where(df_day["has_river_sensor"] == 1, df_day["prob_with_river_24h"], df_day["prob_no_river_24h"])
    df_day["prob_48h"] = np.where(df_day["has_river_sensor"] == 1, df_day["prob_with_river_48h"], df_day["prob_no_river_48h"])
    df_day["active_mode"] = np.where(df_day["has_river_sensor"] == 1, "with_river", "no_river")
    df_day["risk_available"] = True
    target_dt_str = f"{sel_date_ts.strftime('%Y-%m-%d')} {slot_label}"
    df_pp_day = df_pp[df_pp["dt"] == pd.Timestamp(target_dt_str)].copy()
    if len(df_pp_day):
        df_pp_day["is_gauge_fresh"] = df_pp_day["obs_age_h"].notna() & (df_pp_day["obs_age_h"] <= 14.0)
        df_pp_day["rain_available"] = True
        for hz in ("6h", "24h", "48h"):
            df_pp_day[f"prob_{hz}"] = np.where(df_pp_day["is_gauge_fresh"], df_pp_day[f"prob_with_river_{hz}"], df_pp_day[f"prob_no_river_{hz}"])
        df_pp_day["pp_mode"] = np.where(df_pp_day["is_gauge_fresh"], "with_river", "no_river")
    status_label = f"Replay ({target_dt_str} IST)"
    dam_meta = {"available": False, "last_update": "Replay Archive", "age_hours": None, "is_stale": False, "missing_dams": [], "ffs_live_count": int(df_pp_day["is_gauge_fresh"].sum()) if len(df_pp_day) else 0, "ffs_total_count": 9, "ffs_stale_names": []}
    dam_details = {}
    fc_series = {}
    cal_48_meta = s4_cal["models"]["with_river_48h" if has_river_row else "no_river_48h"]
    cal_24_meta = s4_cal["models"]["with_river_24h" if has_river_row else "no_river_24h"]
    rain_null_cnt = 0

# Add Tier classification across all 14 districts
tiers_48 = []
colors_48 = []
for _, r in df_day.iterrows():
    m_48 = s4_cal["models"][f"{r['active_mode']}_48h"]
    tl, _, tc = tier_from_cal(r["prob_48h"], m_48)
    tiers_48.append(tl)
    colors_48.append(tc)
df_day["tier_48h"] = tiers_48
df_day["color_48h"] = colors_48

df_ranked = df_day.sort_values("prob_48h", ascending=False, na_position="last").reset_index(drop=True)
top_r = df_ranked.iloc[0]
top_48_str = f"{top_r['prob_48h']*100:.0f}%" if pd.notna(top_r["prob_48h"]) else "N/A"

# Sensor Health Popover in col 4
with ctrl_c4:
    n_ok_ffs = int(dam_meta.get("ffs_live_count", 0))
    n_tot_ffs = int(dam_meta.get("ffs_total_count", 9))
    pop_label = f":material/health_and_safety: Sensors ({n_ok_ffs}/9 FFS)" if is_live else ":material/history: Replay Audit"
    with st.popover(pop_label, width="stretch"):
        st.markdown("**Live Feed & Sensor Diagnostics**")
        if is_live:
            st.caption(f"CWC Periyar/Pamba FFS checked: `{ffs_checked_ist}` · Live fresh (<=14h): `{n_ok_ffs}/{n_tot_ffs}`")
            if dam_meta.get("ffs_stale_names"):
                st.warning("Stale/offline FFS gauges (using No-River fallback): " + ", ".join(dam_meta["ffs_stale_names"]))
            if dam_meta.get("ffs_errors"):
                err_summary = ", ".join(f"{k}: {v}" for k, v in list(dam_meta["ffs_errors"].items())[:4])
                more = f" (+{len(dam_meta['ffs_errors']) - 4} more)" if len(dam_meta["ffs_errors"]) > 4 else ""
                st.caption(
                    f"CWC FFS fetch errors (`{err_summary}{more}`). "
                    "*Note:* `ffs.india-water.gov.in` often times out or blocks non-India cloud IPs (e.g. Streamlit Cloud), while running directly from an Indian network."
                )
            st.caption(f"KSEB Dam Feed ({dam_src}): `{dam_meta['last_update']}`" + (f" ({dam_meta['age_hours']}h old)" if dam_meta.get("age_hours") is not None else ""))
            if dam_meta.get("is_stale"):
                st.warning("KSEB dam feed is >24h old or unavailable; Irrigation Dept & unlogged dams are not covered.")
            if dam_meta.get("missing_dams"):
                st.caption("Missing mapped KSEB dams: " + ", ".join(dam_meta["missing_dams"]))
            st.caption(f"GDACS Cyclone Feed: `{gdacs_info.get('status')}` (Checked `{gdacs_info.get('checked_ist')}`)")
        else:
            st.caption(f"Historical Replay: `{status_label}` from frozen Stage 4 & Hourly Periyar/Pamba archives.")
        st.caption("**Official Alerts:** [IMD District Warnings](https://mausam.imd.gov.in/responsive/districtWiseWarningGIS.php) · [KSDMA](https://sdma.kerala.gov.in/) · [CWC FFS Portal](https://ffs.india-water.gov.in/)")

# Moving Headline Ticker (replaces tall stacked static warning banners)
ticker_items = build_ticker_items(
    status_label=status_label,
    is_live=is_live,
    top_dist=str(top_r["district"]),
    top_tier=str(top_r["tier_48h"]),
    top_48_str=top_48_str,
    ffs_live_count=int(dam_meta.get("ffs_live_count", 0)),
    ffs_total_count=int(dam_meta.get("ffs_total_count", 9)),
    ffs_stale_names=list(dam_meta.get("ffs_stale_names", [])),
    dam_meta=dam_meta,
    rain_null_count=rain_null_cnt,
    gdacs_info=gdacs_info,
)
render_iframe_safe(build_ticker_html(ticker_items), height=44)

# ==============================================================================
# MAIN TABS (2 Clean Tabs)
# ==============================================================================
tab_ops, tab_audit = st.tabs(["Operations Monitor (6h / 24h / 48h)", "Thesis Audit & Historical Thresholds"])

with tab_ops:
    row_sel = df_day[df_day["district"] == sel_dist].iloc[0]
    act_mode_dist = str(row_sel["active_mode"])
    cal_48_sel = s4_cal["models"][f"{act_mode_dist}_48h"]
    cal_24_sel = s4_cal["models"][f"{act_mode_dist}_24h"]
    t48_lbl, t48_adv, t48_col = tier_from_cal(row_sel["prob_48h"], cal_48_sel)
    t24_lbl, _, t24_col = tier_from_cal(row_sel["prob_24h"], cal_24_sel)

    col_map, col_card = st.columns([1.28, 1.0], gap="medium")

    with col_map:
        st.markdown(f"**Interactive District & Lowland Exposure Map — {sel_dist}**")
        # Build river, gauge & dam point markers inside/near district
        d_gauges_pp = df_pp_day[df_pp_day["district"] == sel_dist] if len(df_pp_day) else pd.DataFrame()
        gauge_pts = []
        if len(d_gauges_pp):
            g_coord_map = {g["station"]: (g["lat"], g["lon"]) for g in PERIYAR_PAMBA_GAUGES}
            for _, gr in d_gauges_pp.iterrows():
                lat_g, lon_g = g_coord_map[gr["station"]]
                p6 = gr["prob_6h"]
                m6_cal = pp_cal["models"][f"{gr['pp_mode']}_6h"]
                g_tl, _, g_col = tier_from_cal(p6, m6_cal)
                wl_txt = f"{gr['rwl_latest']:.2f} m (Warn {gr['warning_m']:.1f}m)" if pd.notna(gr["rwl_latest"]) else "HHS offline"
                p6_txt = f"6h: {p6*100:.0f}% ({g_tl})" if pd.notna(p6) else "6h: N/A"
                gauge_pts.append({
                    "name": gr["station"], "lat": lat_g, "lon": lon_g, "color": g_col, "primary": True,
                    "short": f"{wl_txt} · {p6_txt}",
                    "summary": f"Basin: {gr['basin']}<br>Level: {wl_txt}<br>{p6_txt}<br>Mode: {'Live HHS' if gr['is_gauge_fresh'] else 'No-River fallback'}",
                })
        for sg in sensors_map.get("stations", []):
            sg_dists = [norm_dist(x) for x in sg.get("districts", [])]
            if sel_dist in sg_dists and not any(x["name"].upper() == sg["name"].upper() for x in gauge_pts):
                gauge_pts.append({
                    "name": sg["name"], "lat": sg["lat"], "lon": sg["lon"], "color": "#2563EB", "primary": False,
                    "short": f"{sg.get('kind', 'CWC Gauge')} (Daily archive)",
                    "summary": "District daily CWC gauge (River-Missing live mode active for 14-dist model).",
                })
        dam_pts = [
            {
                "name": dm["name"], "lat": dm["lat"], "lon": dm["lon"], "color": "#7C3AED",
                "summary": f"Mapped District: {sel_dist}<br>KSEB Hydel Project (click Decision Card for stage & gates)",
            }
            for dm in sensors_map.get("dams", [])
            if sel_dist in [norm_dist(x) for x in dm.get("districts", [])] or sel_dist in DAM_NAME_TO_DIST.get(dm["name"], [])
        ]

        d_feat = dist_feat_map.get(sel_dist, geojson_dist["features"][0])
        t_feats = taluk_by_dist.get(sel_dist, [])
        l_feats = lsgd_by_dist.get(sel_dist, [])
        d_prof = dist_profiles.get(sel_dist, {})
        wind_note = ""
        cur_cloud_row = None
        if is_live:
            ws = row_sel.get("wind_speed_10m", np.nan)
            wg = row_sel.get("wind_gusts_10m", np.nan)
            pm = row_sel.get("pressure_msl", np.nan)
            if len(cloud_df):
                now_h = pd.Timestamp(datetime.now(timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None)).floor("h")
                sub_c = cloud_df[cloud_df["dt"] <= now_h]
                cur_cloud_row = sub_c.iloc[-1] if len(sub_c) else cloud_df.iloc[0]
            parts_w = []
            if cur_cloud_row is not None and pd.notna(cur_cloud_row.get("cloud_pct")):
                parts_w.append(f"Cloud {cur_cloud_row['cloud_pct']:.0f}%")
                if pd.notna(cur_cloud_row.get("rain_mm_hr")):
                    parts_w.append(f"{cur_cloud_row['rain_mm_hr']:.1f} mm/h")
            if pd.notna(ws):
                parts_w.append(f"Wind {ws:.1f} km/h" + (f" (gust {wg:.1f})" if pd.notna(wg) else ""))
            if pd.notna(pm):
                parts_w.append(f"MSLP {pm:.0f} hPa")
            if parts_w:
                wind_note = " · ".join(parts_w) + " (display only)"
        leaflet_html = build_district_leaflet_html(
            sel_dist=sel_dist,
            dist_feat=d_feat,
            taluk_feats=t_feats,
            lsgd_feats=l_feats,
            river_feats=geojson_rivers.get("features", []),
            gauge_pts=gauge_pts,
            dam_pts=dam_pts,
            dist_color=t48_col,
            dist_tier=t48_lbl,
            dist_prof=d_prof,
            all_dist_fc=geojson_dist,
            gdacs_storms=gdacs_info.get("storms", []),
            radar_frames=radar_frames,
            include_gibs=is_live,
            wind_note=wind_note,
        )
        render_iframe_safe(leaflet_html, height=460)
        n_low_t = sum(1 for ft in t_feats if ft.get("properties", {}).get("lowland_flag"))
        n_low_l = sum(1 for fl in l_feats if fl.get("properties", {}).get("lowland_flag"))
        st.caption(
            f"Map bounded to **Kerala & North Indian Ocean approach** (use top-right buttons to switch **Focus District** / **Kerala + Seas** / **Cyclone View**): "
            f"`{len(t_feats)}` Taluks (`{n_low_t}` lowland <=15m DEM), `{len(l_feats)}` Panchayats/LSGDs (`{n_low_l}` lowland <=15m DEM). "
            f"Radar, cyclones, wind & pressure are display-only context; alerts apply at District / CWC Gauge level."
        )

        # Compact 14-district risk overview table right below map
        with st.container(border=True):
            st.markdown("**All 14 Districts — 24h & 48h Overview**")
            tbl_df = pd.DataFrame({
                "District": df_ranked["district"],
                "48h Tier": df_ranked["tier_48h"],
                "48h Risk %": (df_ranked["prob_48h"] * 100.0).round(1),
                "24h Risk %": (df_ranked["prob_24h"] * 100.0).round(1),
                "Past 3d Rain (mm)": df_ranked["rain_3d_complete"].round(1) if "rain_3d_complete" in df_ranked.columns else df_ranked["rain_3d_sum"].round(1),
            })
            st.dataframe(tbl_df, hide_index=True, height=230, width="stretch")

        with st.expander("Live Cloud, Rain Intensity & Cyclone Awareness (Display Only)", expanded=(gdacs_info.get("status") == "active" or (cur_cloud_row is not None and pd.notna(cur_cloud_row.get("rain_mm_hr")) and float(cur_cloud_row["rain_mm_hr"]) >= 2.5))):
            if is_live:
                ws = row_sel.get("wind_speed_10m", np.nan)
                wg = row_sel.get("wind_gusts_10m", np.nan)
                wd = row_sel.get("wind_direction_10m", np.nan)
                pm = row_sel.get("pressure_msl", np.nan)
                wc1, wc2 = st.columns(2)
                if cur_cloud_row is not None:
                    cld_tot = cur_cloud_row["cloud_pct"]
                    cld_split = f"L:{cur_cloud_row['cloud_low_pct']:.0f} M:{cur_cloud_row['cloud_mid_pct']:.0f} H:{cur_cloud_row['cloud_high_pct']:.0f}%"
                    cape_v = cur_cloud_row["cape_jkg"]
                    wc1.metric("Cloud Cover", f"{cld_tot:.0f}%", cld_split)
                    wc2.metric("Rain Intensity", f"{cur_cloud_row['rain_mm_hr']:.1f} mm/h", f"CAPE {cape_v:.0f} J/kg")
                else:
                    wc1.metric("Cloud Cover", "N/A")
                    wc2.metric("Rain Intensity", "N/A")
                wd1, wd2 = st.columns(2)
                wd1.metric("Wind (10m)", f"{ws:.1f} km/h" if pd.notna(ws) else "N/A", f"Gusts {wg:.1f} · {wd:.0f}°" if (pd.notna(wg) and pd.notna(wd)) else None)
                wd2.metric("Surface Pressure", f"{pm:.0f} hPa" if pd.notna(pm) else "N/A")
                if len(cloud_df):
                    st.caption(f"**{sel_dist}: Hourly Rain Intensity (mm/h) & Cloud Cover (%) — -24h to +48h**")
                    y_rain_max = max(5.0, float(cloud_df["rain_mm_hr"].max() or 0.0) * 1.15)
                    df_c_plot = cloud_df.copy()
                    df_c_plot["int_short"] = np.select(
                        [df_c_plot["rain_mm_hr"] >= 35.5, df_c_plot["rain_mm_hr"] >= 7.6, df_c_plot["rain_mm_hr"] >= 2.5, df_c_plot["rain_mm_hr"] > 0.0],
                        ["Very Heavy (>35.5)", "Heavy (7.6-35.5)", "Mod (2.5-7.5)", "Light (<2.5)"],
                        default="Dry (0)",
                    )
                    rain_ch = (
                        alt.Chart(df_c_plot)
                        .mark_bar(opacity=0.88)
                        .encode(
                            x=alt.X("dt:T", title=None, axis=alt.Axis(labels=False, ticks=False)),
                            y=alt.Y("rain_mm_hr:Q", title="Rain (mm/h)", scale=alt.Scale(domain=[0, y_rain_max])),
                            color=alt.Color(
                                "int_short:N",
                                scale=alt.Scale(
                                    domain=["Dry (0)", "Light (<2.5)", "Mod (2.5-7.5)", "Heavy (7.6-35.5)", "Very Heavy (>35.5)"],
                                    range=["#475569", "#60A5FA", "#22C55E", "#F59E0B", "#DC2626"],
                                ),
                                legend=alt.Legend(orient="top", columns=3, title=None),
                            ),
                            tooltip=[alt.Tooltip("dt_str:N", title="Time"), alt.Tooltip("rain_mm_hr:Q", title="Rain mm/h", format=".1f"), alt.Tooltip("cloud_pct:Q", title="Cloud %", format=".0f"), alt.Tooltip("cape_jkg:Q", title="CAPE J/kg", format=".0f")],
                        )
                        .properties(height=115)
                    )
                    cloud_ch = (
                        alt.Chart(df_c_plot)
                        .mark_area(color="#94A3B8", opacity=0.25, line={"color": "#E2E8F0", "strokeWidth": 1.8})
                        .encode(
                            x=alt.X("dt:T", title="Time (IST)", axis=alt.Axis(format="%d %b %H:%M", labelAngle=-25)),
                            y=alt.Y("cloud_pct:Q", title="Cloud (%)", scale=alt.Scale(domain=[0, 100])),
                            tooltip=[alt.Tooltip("dt_str:N", title="Time"), alt.Tooltip("cloud_pct:Q", title="Cloud %", format=".0f"), alt.Tooltip("cloud_low_pct:Q", title="Low %", format=".0f"), alt.Tooltip("cloud_mid_pct:Q", title="Mid %", format=".0f"), alt.Tooltip("cloud_high_pct:Q", title="High %", format=".0f")],
                        )
                        .properties(height=95)
                    )
                    st.altair_chart(alt.vconcat(rain_ch, cloud_ch, spacing=6).resolve_scale(x="shared"), width="stretch")
                st.caption("Map layers include animated **RainViewer Radar (last 2h)** plus toggleable **NASA GPM Rain Rate (IMERG)** & **NASA VIIRS Cloud Satellite** inside the map layer menu.")
            if gdacs_info["status"] == "none":
                st.info(f"No active North Indian Ocean cyclone reported by GDACS. Checked: `{gdacs_info['checked_ist']}` (Display-only: switch to 'Kerala + Seas' on the map to watch approaching radar & clouds).")
            elif gdacs_info["status"] == "unavailable":
                st.warning(f"GDACS cyclone feed unavailable ({gdacs_info.get('error', '')}). Checked: `{gdacs_info['checked_ist']}`.")
            else:
                for st_obj in gdacs_info["storms"]:
                    st.error(f"**{st_obj['name']}** — Alert: {st_obj['alertlevel']} | {st_obj['lat']:.2f}N, {st_obj['lon']:.2f}E | Updated: `{st_obj['datemodified']}` | Track plotted on map | [Report]({st_obj['report_url']})")

    with col_card:
        # ---- Decision Card ----
        with st.container(border=True):
            st.markdown(
                f"<div style='background:{t48_col};color:#FFFFFF;padding:10px 14px;border-radius:8px;margin-bottom:10px;'>"
                f"<div style='font-size:12px;opacity:0.9;'>{sel_dist.upper()} · {status_label}</div>"
                f"<div style='font-size:22px;font-weight:800;'>48h DISTRICT STATUS: {t48_lbl}</div>"
                f"<div style='font-size:13px;margin-top:3px;'>{t48_adv}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if is_live:
                st.caption(":material/sensors_off: **District 14-dist model mode:** No-River fallback (`Rain + Dams`; live daily river discharge unavailable statewide — reduced precision).")
            elif act_mode_dist == "no_river":
                st.caption(":material/sensors_off: District replay running **No-River** branch (CWC daily river gauges absent on this date).")
            else:
                st.caption(":material/sensors: District replay running **With-River** branch (CWC daily telemetry active).")

            m1, m2, m3 = st.columns(3)
            p24_val = f"{row_sel['prob_24h']*100:.1f}%" if pd.notna(row_sel["prob_24h"]) else "N/A"
            p48_val = f"{row_sel['prob_48h']*100:.1f}%" if pd.notna(row_sel["prob_48h"]) else "N/A"
            r3c = row_sel["rain_3d_complete"] if ("rain_3d_complete" in row_sel.index and pd.notna(row_sel["rain_3d_complete"])) else row_sel.get("rain_3d_sum", np.nan)
            r3c_str = f"{r3c:.1f} mm" if pd.notna(r3c) else "Unavailable"
            m1.metric("24h Surge Risk", p24_val, t24_lbl)
            m2.metric("48h Surge Risk", p48_val, t48_lbl)
            m3.metric("Past 3 Complete Days Rain", r3c_str, "Over 70mm check" if (pd.notna(r3c) and r3c >= 70.0) else "Below 70mm")
            if pd.notna(r3c):
                st.caption("Second check (does not change model alert): pre-2025 simple rain rule = 70 mm over 3 complete days.")

            # Inline Plain-English SHAP Drivers ("Why this alert?")
            st.markdown("**Why this alert? (Top Live SHAP Drivers — 48h District Model)**")
            if pd.notna(row_sel["prob_48h"]):
                mkey_48 = f"{act_mode_dist}_48h"
                feats_48 = s4_cal["models"][mkey_48]["features"]
                X_one = pd.DataFrame([row_sel])[feats_48].astype(float)
                sv_one = s4_explainers[mkey_48].shap_values(X_one)[0]
                reasons = format_shap_plain_reasons(sv_one, feats_48, PLAIN_LABELS, top_k=4)
                for rs in reasons:
                    icon = ":red[:material/arrow_upward:]" if rs["direction"] == "up" else ":green[:material/arrow_downward:]"
                    st.markdown(f"- {icon} {rs['text']}")
            else:
                st.warning("SHAP drivers unavailable because required rainfall inputs are missing.")

        # ---- Periyar & Pamba 6h / 24h / 48h Live Gauge Card ----
        d_pp_sub = df_pp_day[df_pp_day["district"] == sel_dist] if len(df_pp_day) else pd.DataFrame()
        with st.container(border=True):
            st.markdown(f"**CWC River Gauges in {sel_dist} (`6h / 24h / 48h` Hourly Model)**")
            if not len(d_pp_sub):
                st.info(
                    f"No live CWC FFS Periyar/Pamba hourly gauge sits inside **{sel_dist}**. "
                    "Hourly 6h/24h/48h river predictions currently cover **Ernakulam, Idukki, Kottayam, Pathanamthitta, and Thrissur** (9 gauges)."
                )
            else:
                for _, gr in d_pp_sub.iterrows():
                    p6, p24g, p48g = gr["prob_6h"], gr["prob_24h"], gr["prob_48h"]
                    g_mode = str(gr.get("pp_mode", "no_river"))
                    t6, _, c6 = tier_from_cal(p6, pp_cal["models"][f"{g_mode}_6h"])
                    t24g, _, _ = tier_from_cal(p24g, pp_cal["models"][f"{g_mode}_24h"])
                    t48g, _, _ = tier_from_cal(p48g, pp_cal["models"][f"{g_mode}_48h"])
                    wl_str = f"{gr['rwl_latest']:.2f} m" if pd.notna(gr["rwl_latest"]) else "Offline"
                    age_str = f"{gr['obs_age_h']:.1f}h ago" if pd.notna(gr["obs_age_h"]) else "No reading"
                    mode_tag = "Live River + Upstream + Rain" if gr["is_gauge_fresh"] else "River Stale/Offline -> No-River Fallback"
                    prof_g = pp_profiles.get(gr["station"], {})
                    st.markdown(
                        f"**{gr['station']}** (`{gr['basin']}`) · CWC Level: **{wl_str}** (Warn `{gr['warning_m']}m` / Danger `{gr['danger_m']}m`) · Obs: `{age_str}`  \n"
                        f"<span style='color:{c6};font-weight:700;'>6h: {f'{p6*100:.0f}%' if pd.notna(p6) else 'N/A'} ({t6})</span> · "
                        f"**24h:** {f'{p24g*100:.0f}%' if pd.notna(p24g) else 'N/A'} ({t24g}) · "
                        f"**48h:** {f'{p48g*100:.0f}%' if pd.notna(p48g) else 'N/A'} ({t48g}) · _{mode_tag}_",
                        unsafe_allow_html=True,
                    )
                    if prof_g:
                        st.caption(
                            f"Historical gauge surge rainfall: median `{prof_g.get('median_24h_rain_at_24h_surge_mm')} mm` (24h) / "
                            f"`{prof_g.get('median_48h_rain_at_24h_surge_mm')} mm` (48h) across `{prof_g.get('n_surge_6h_slots_18_25')}` surge slots (2018-2025)."
                        )
                    # Top 2 SHAP drivers for this gauge's 6h model
                    if pd.notna(p6) and g_mode in ("with_river", "no_river"):
                        gk = f"{g_mode}_6h"
                        gf = pp_cal["models"][gk]["features"]
                        gsv = pp_explainers[gk].shap_values(pd.DataFrame([gr])[gf].astype(float))[0]
                        g_rs = format_shap_plain_reasons(gsv, gf, PLAIN_LABELS, top_k=2)
                        st.caption("6h drivers: " + " | ".join(r["text"] for r in g_rs))

        # ---- KSEB Dam Callout Card ----
        if is_live:
            with st.container(border=True):
                st.markdown(f"**KSEB Hydel Dams Affecting {sel_dist}**")
                d_entries = dam_details.get(sel_dist, [])
                if not d_entries:
                    st.caption("No KSEB hydel dam mapped to this district (Irrigation Dept / local dams are not covered).")
                else:
                    flagged, clear_d, unk_d = summarize_district_dams(d_entries)
                    if flagged:
                        lines_f = [
                            f"- **{d['name']}**: Stage **{d['stage']}**, Spillway `{d['spill_txt']}`, Gate `{d['gate_status']}` (`{d['obs_date']}`{' — STALE' if d['obs_stale'] else ''})"
                            for d in flagged
                        ]
                        st.warning("**Active Dam Stage / Spillway Flag (Downstream reach caution; KSEB only):**\n" + "\n".join(lines_f))
                    if clear_d:
                        st.success("Confirmed clear (<=24h old, Below Blue/Red, gate closed): " + ", ".join(f"{d['name']} ({d['obs_date']})" for d in clear_d))
                    if unk_d:
                        st.info("Status unknown or stale (>24h/missing): " + ", ".join(f"{d['name']} ({d['obs_date']})" for d in unk_d))
                    unver = [d for d in d_entries if not d["headroom_verified"] and d["headroom_note"]]
                    for uv in unver[:2]:
                        st.caption(f":material/info: {uv['name']}: {uv['headroom_note']}")

        # ---- Historical Rain Surge Profile & Expected vs Observed Chart ----
        with st.container(border=True):
            st.markdown(f"**Rainfall Context & Historical Surge Threshold — {sel_dist}**")
            if d_prof:
                st.caption(
                    f"Across `{d_prof.get('n_surge_days_18_25')}` surge days (2018-2025), {sel_dist} recorded median "
                    f"`{d_prof.get('median_24h_rain_surge_mm')} mm` (24h) and `{d_prof.get('median_48h_rain_surge_mm')} mm` (48h) rainfall "
                    f"(vs normal median `{d_prof.get('median_48h_rain_normal_mm')} mm`/48h; mean HAND `{d_prof.get('hand_m')} m`)."
                )
            if is_live and sel_dist in fc_series and len(fc_series[sel_dist]):
                ch_df = fc_series[sel_dist]
                rain_ch = (
                    alt.Chart(ch_df)
                    .mark_line(point=True, strokeWidth=2)
                    .encode(
                        x=alt.X("date:N", title="Date (IST)", axis=alt.Axis(labelAngle=-35)),
                        y=alt.Y("rain_mm:Q", title="Rainfall (mm/day)"),
                        color=alt.Color("series:N", legend=alt.Legend(orient="bottom", columns=2, title=None)),
                        tooltip=["date:N", "series:N", alt.Tooltip("rain_mm:Q", format=".1f")],
                    )
                    .properties(height=210)
                )
                st.altair_chart(rain_ch, width="stretch")

with tab_audit:
    st.subheader("Thesis Audit: 2025 Dev & Sealed 2026 Evaluations (6h / 24h / 48h)", anchor=False)
    st.caption(
        "All models below are trained strictly on 2018-2023 and Platt-calibrated on 2024; 2025 serves as Dev verification and "
        "2026 as post-Stage-3 test data. Prospective sealed testing begins in 2027 via the automated GitHub collector."
    )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown("**1. Periyar & Pamba Hourly Gauge Models (`6h / 24h / 48h`, `9` CWC Stations)**")
        show_pp = t_pp_eval[t_pp_eval["model"].str.contains("with_river|Rule: Current RWL_Z|no_river")]
        st.dataframe(show_pp[["split", "target", "model", "n_pos", "n_events", "AP", "F1", "TP", "FP", "FN", "Event_Recall"]], hide_index=True, width="stretch")
        st.info(
            "**Honest Limitation:** `Hourly_PP with_river` beats the continuous `Rule: Current RWL_Z` baseline in **AP** at all 3 horizons "
            "(2026 AP `0.974 / 0.872 / 0.790` vs `0.944 / 0.809 / 0.688`), catching `9/9 (100%)` events, whereas the **No-River fallback** drops sharply (`0.316 / 0.304 / 0.337`) — confirming live CWC FFS `HHS` telemetry is essential."
        )

    with a2:
        st.markdown("**2. 14-District Stage 4 Models (`24h / 48h`, Replaces 72h)**")
        st.dataframe(t_s4_eval[["split", "target", "model", "n_pos", "n_events", "AP", "F1", "TP", "FP", "FN", "Event_Recall"]], hide_index=True, width="stretch")
        st.info(
            "**Honest Limitation:** `Stage4_Dist with_river` outperforms both `Rule: Today River Z` and `Rule: Rain 3d` on 24h/48h AP (`0.755 / 0.711` in 2026), "
            "while `Stage4_Dist no_river (Dams)` reaches `AP 0.411 / 0.476` vs `Rain 3d 0.268 / 0.294` — better than daily Stage 3 `no_river` at 48h, though statewide live river telemetry remains future work."
        )

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**3. Historical District Rain Surge Profiles (2018-2025)**")
        prof_rows = [
            {"District": d, **v} for d, v in sorted(dist_profiles.items())
        ]
        st.dataframe(pd.DataFrame(prof_rows), hide_index=True, width="stretch")
    with b2:
        st.markdown("**4. CWC Periyar/Pamba Gauge Surge Profiles & Documented Datum Fixes**")
        gprof_rows = [{"Station": k, **v} for k, v in pp_profiles.items()]
        st.dataframe(pd.DataFrame(gprof_rows)[["Station", "basin", "district", "warning_m", "danger_m", "n_surge_6h_slots_18_25", "median_24h_rain_at_24h_surge_mm", "median_48h_rain_at_24h_surge_mm"]], hide_index=True, width="stretch")
        st.dataframe(t_shifts.head(15), hide_index=True, height=200, width="stretch")

    st.caption(
        "Attribution: Administrative Taluk & LSGD boundaries + river channels derived from OpenStreetMap (ODbL 1.0) & OpenDataKerala/lsg-kerala-data; "
        "elevation & weather from Open-Meteo / Copernicus 90m DEM (CC BY 4.0); hydrology from CWC & KSEB public feeds. Research prototype only."
    )
