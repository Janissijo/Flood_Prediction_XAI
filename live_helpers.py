"""Pure-Python helpers for app_thesis_demo.py live feed parsing and validation."""

import math
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

_LEGEND_SPLIT_RE = re.compile(
    r"(?:Colour Code|Yellow\s+[^\x00-\x7F]|Orange\s+[^\x00-\x7F]|Red\s+[^\x00-\x7F]|Blue\s+[^\x00-\x7F]|2nd Stage of alert|3rd Stage of alert)",
    re.IGNORECASE,
)

MODEL_RAIN_COLS = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum",
    "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "water_balance_1d",
]


def parse_gate_status(spill, remarks: str) -> str:
    """Classify KSEB dam gate status as 'open', 'closed', or 'unknown'.

    Parses clause-by-clause after stripping appended legend text so mixed statements
    such as 'All crest gates in fully opened condition and All Sluice gates are in
    closed condition.' still return 'open'. Ambiguous non-empty remarks or missing
    spillway without explicit gate confirmation return 'unknown'.
    """
    if pd.notna(spill) and float(spill) > 0.0:
        return "open"

    raw = str(remarks or "").strip()
    cleaned = _LEGEND_SPLIT_RE.split(raw, maxsplit=1)[0].strip()
    if not cleaned:
        if pd.notna(spill) and float(spill) == 0.0:
            return "closed"
        return "unknown"

    clauses = [c.strip() for c in re.split(r"[.;\n]+|\band\b", cleaned, flags=re.IGNORECASE) if c.strip()]
    has_open = False
    has_closed = False
    for cl in clauses:
        low = cl.lower()
        if re.search(r"\b(?:not|never|no)\s+open(?:ed|ing)?\b", low):
            has_closed = True
            continue
        if re.search(r"\bopen(?:ed|ing)?\b|\bspill(?:ing)?\b|\breleas(?:e|ing)\b", low):
            has_open = True
            continue
        if re.search(r"\bclosed?\b|\bnil\b", low):
            has_closed = True

    if has_open:
        return "open"
    if has_closed:
        return "closed"
    return "unknown"


def parse_float_series(values) -> list[float]:
    """Convert raw numeric sequence to floats, preserving None/nulls as NaN (never 0.0)."""
    out = []
    for x in values or []:
        if x is None or (isinstance(x, str) and not x.strip()):
            out.append(float("nan"))
        else:
            try:
                v = float(x)
                out.append(v if math.isfinite(v) else float("nan"))
            except (TypeError, ValueError):
                out.append(float("nan"))
    return out


def validate_open_meteo_payload(om_res, expected_count: int, today_iso: str) -> tuple[bool, str | None]:
    """Verify Open-Meteo multi-location daily response structure and presence of today_iso."""
    if not isinstance(om_res, list) or len(om_res) != expected_count:
        if isinstance(om_res, dict) and om_res.get("reason"):
            return False, f"Open-Meteo API error: {om_res.get('reason')}"
        return False, f"Expected {expected_count} Open-Meteo district entries, got {type(om_res).__name__}"
    for idx, item in enumerate(om_res):
        if not isinstance(item, dict) or not isinstance(item.get("daily"), dict):
            return False, f"Missing 'daily' block in Open-Meteo payload (entry {idx})"
        dl = item["daily"]
        times = dl.get("time")
        precip = dl.get("precipitation_sum")
        et0 = dl.get("et0_fao_evapotranspiration")
        if not (isinstance(times, list) and isinstance(precip, list) and isinstance(et0, list)):
            return False, f"Malformed daily arrays in Open-Meteo payload (entry {idx})"
        if not (len(times) == len(precip) == len(et0) and len(times) > 0):
            return False, f"Inconsistent daily array lengths in Open-Meteo payload (entry {idx})"
        if today_iso not in times:
            return False, f"Missing target date {today_iso} in Open-Meteo payload (latest: {times[-1]})"
    return True, None


def validate_previous_runs_payload(pr_res, expected_count: int) -> bool:
    """Verify Open-Meteo Previous-Runs response structure before computing bias calibration."""
    if not isinstance(pr_res, list) or len(pr_res) != expected_count:
        return False
    for item in pr_res:
        if not isinstance(item, dict) or not isinstance(item.get("hourly"), dict):
            return False
        hr = item["hourly"]
        t = hr.get("time")
        p0 = hr.get("precipitation")
        p1 = hr.get("precipitation_previous_day1")
        if not (isinstance(t, list) and isinstance(p0, list) and isinstance(p1, list)):
            return False
        if not (len(t) == len(p0) == len(p1) and len(t) > 0):
            return False
    return True


def _strict_sum(vals: list[float]) -> float:
    if not vals or any(math.isnan(v) for v in vals):
        return float("nan")
    return float(sum(vals))


def _window_sum(vals: list[float], min_valid_frac: float = 0.8) -> float:
    if not vals:
        return float("nan")
    valid = [v for v in vals if not math.isnan(v)]
    req = max(1, int(math.ceil(len(vals) * min_valid_frac)))
    if len(valid) < req:
        return float("nan")
    return float(sum(valid))


def compute_live_rain_windows(rains: list[float], t_idx: int) -> dict:
    """Compute model rolling rain sums (using full-day today at t_idx) and
    the strictly complete past-3-day sum [t_idx-3 : t_idx] for the pre-2025 rain check.
    Missing values stay NaN (never coerced to 0.0).
    """
    r1 = rains[t_idx]
    r2 = _strict_sum(rains[max(0, t_idx - 1):t_idx + 1])
    r3 = _strict_sum(rains[max(0, t_idx - 2):t_idx + 1])
    r7 = _window_sum(rains[max(0, t_idx - 6):t_idx + 1])
    r14 = _window_sum(rains[max(0, t_idx - 13):t_idx + 1])
    r30 = _window_sum(rains[max(0, t_idx - 29):t_idx + 1])
    r3_complete = _strict_sum(rains[max(0, t_idx - 3):t_idx]) if t_idx >= 3 else float("nan")
    fc_slice = rains[t_idx + 1:t_idx + 4]
    f3 = _strict_sum(fc_slice) if len(fc_slice) == 3 else float("nan")
    return {
        "rain_1d": r1,
        "rain_2d_sum": r2,
        "rain_3d_sum": r3,
        "rain_7d_sum": r7,
        "rain_14d_sum": r14,
        "rain_30d_sum": r30,
        "rain_3d_complete": r3_complete,
        "forecast_rain_72h": f3,
    }


def parse_dam_date_dt(date_str: str):
    """Parse KSEB observation date string as IST datetime (date-only -> 08:00 IST)."""
    s = str(date_str or "").strip()
    ist = timezone(timedelta(hours=5, minutes=30))
    for fmt in ("%d.%m.%Y %H:%M", "%d.%m.%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(s, fmt)
            if fmt in ("%d.%m.%Y", "%Y-%m-%d"):
                parsed = parsed.replace(hour=8, minute=0)
            return parsed.replace(tzinfo=ist)
        except ValueError:
            continue
    return None


def select_latest_dam_record(rows) -> dict:
    """Pick the newest dam entry by parsed observation date regardless of array order."""
    if not isinstance(rows, list) or not rows:
        return {}
    best_dt = None
    best_row = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        dt = parse_dam_date_dt(row.get("date", ""))
        if dt is not None and (best_dt is None or dt > best_dt):
            best_dt = dt
            best_row = row
    return best_row


def find_missing_mapped_dams(feed_dam_names: set[str], dam_name_to_dist: dict[str, list[str]]) -> list[str]:
    """Return sorted mapped KSEB dams missing from the current live feed."""
    return sorted(d for d in dam_name_to_dist if d not in feed_dam_names)


def compute_dashboard_metrics(df_all: pd.DataFrame, t_s25: pd.DataFrame, t_on25: pd.DataFrame, t_rain_seas: pd.DataFrame) -> dict:
    """Compute Tab 2 and Tab 3 headline KPI values dynamically from verified CSVs and scored parquet."""
    def _pick(df_t, target_sub, model_sub, split_sub):
        sub = df_t[
            df_t["target"].str.contains(target_sub, regex=False)
            & df_t["model"].str.contains(model_sub, regex=False)
            & df_t["split"].str.contains(split_sub, regex=False)
        ]
        return sub.iloc[0]

    r24_p = _pick(t_s25, "Next-24h", "5. Frozen River-Dropout", "Present")
    r72_p = _pick(t_s25, "Next-72h", "5. Frozen River-Dropout", "Present")
    r24_m = _pick(t_s25, "Next-24h", "5. Frozen River-Dropout", "Missing")
    r72_m = _pick(t_s25, "Next-72h", "5. Frozen River-Dropout", "Missing")
    nd24 = _pick(t_s25, "Next-24h", "4. No-Dropout", "Missing")
    nd72 = _pick(t_s25, "Next-72h", "4. No-Dropout", "Missing")
    on72_p = _pick(t_on25, "Next-72h", "5. Frozen River-Dropout", "Present")
    on72_m = _pick(t_on25, "Next-72h", "5. Frozen River-Dropout", "Missing")

    sub_25 = df_all[(df_all["year"] == 2025) & df_all["y_surge_72h"].notna()]
    p72 = sub_25["prob_y_surge_72h"].values
    y72 = sub_25["y_surge_72h"].astype(float).values
    norm_rate = float(y72[p72 < 0.15].mean() * 100.0) if (p72 < 0.15).any() else float("nan")
    crit_rate = float(y72[p72 >= 0.60].mean() * 100.0) if (p72 >= 0.60).any() else float("nan")

    def _rain_row(lead_sub, method_sub):
        return t_rain_seas[
            (t_rain_seas["season"] == "0. ALL SEASONS (2025)")
            & t_rain_seas["lead"].str.contains(lead_sub, regex=False)
            & t_rain_seas["method"].str.contains(method_sub, regex=False)
        ].iloc[0]

    return {
        "r24_p": r24_p, "r72_p": r72_p, "r24_m": r24_m, "r72_m": r72_m,
        "nd24": nd24, "nd72": nd72, "on72_p": on72_p, "on72_m": on72_m,
        "norm_rate": norm_rate, "crit_rate": crit_rate,
        "rain72_raw": _rain_row("Next-72h", "Raw Open-Meteo"),
        "rain72_adp": _rain_row("Next-72h", "14d Adaptive"),
        "rain24_raw": _rain_row("Lead +1d", "Raw Open-Meteo"),
        "rain24_adp": _rain_row("Lead +1d", "14d Adaptive"),
    }


def build_live_log_snapshot(
    df_live: pd.DataFrame,
    dam_meta: dict,
    now_ist: datetime,
    platt_24h: dict,
    platt_72h: dict | None = None,
    platt_48h: dict | None = None,
) -> pd.DataFrame:
    """Build structured audit log rows recording data age and calibration parameters."""
    if platt_48h is not None:
        base_cols = [
            "date", "district", "prob_24h", "prob_48h",
            "rain_3d_sum", "rain_3d_complete", "forecast_rain_48h",
            "cal_forecast_rain_48h", "rain_bias_mult", "rain_null_days",
            "dam_storage_pct_max", "active_mode",
        ]
        snap = df_live[[c for c in base_cols if c in df_live.columns]].copy()
        snap["logged_at_ist"] = now_ist.strftime("%Y-%m-%d %H:%M")
        snap["dam_available"] = bool(dam_meta.get("available", False))
        snap["dam_last_update"] = dam_meta.get("last_update", "Unavailable")
        snap["dam_age_hours"] = dam_meta.get("age_hours")
        snap["dam_is_stale"] = bool(dam_meta.get("is_stale", True))
        snap["missing_feed_dams"] = ", ".join(dam_meta.get("missing_dams") or [])
        snap["ffs_live_gauges"] = int(dam_meta.get("ffs_live_count", 0))
        snap["platt_24h_coef"] = float(platt_24h.get("coef", platt_24h.get("platt_coef", 1.0)))
        snap["platt_24h_intercept"] = float(platt_24h.get("intercept", platt_24h.get("platt_intercept", 0.0)))
        snap["platt_48h_coef"] = float(platt_48h.get("coef", platt_48h.get("platt_coef", 1.0)))
        snap["platt_48h_intercept"] = float(platt_48h.get("intercept", platt_48h.get("platt_intercept", 0.0)))
        snap["risk_available"] = df_live["prob_48h"].notna().values if "prob_48h" in df_live.columns else True
        return snap

    base_cols = [
        "date", "district", "prob_y_surge_24h", "prob_y_surge_72h",
        "rain_3d_sum", "rain_3d_complete", "forecast_rain_72h",
        "cal_forecast_rain_72h", "rain_bias_mult", "rain_null_days",
        "dam_storage_pct_max",
    ]
    snap = df_live[[c for c in base_cols if c in df_live.columns]].copy()
    snap["logged_at_ist"] = now_ist.strftime("%Y-%m-%d %H:%M")
    snap["mode"] = "river_missing"
    snap["dam_available"] = bool(dam_meta.get("available", False))
    snap["dam_last_update"] = dam_meta.get("last_update", "Unavailable")
    snap["dam_age_hours"] = dam_meta.get("age_hours")
    snap["dam_is_stale"] = bool(dam_meta.get("is_stale", True))
    snap["missing_feed_dams"] = ", ".join(dam_meta.get("missing_dams") or [])
    snap["platt_24h_coef"] = float(platt_24h["coef"])
    snap["platt_24h_intercept"] = float(platt_24h["intercept"])
    if platt_72h is not None:
        snap["platt_72h_coef"] = float(platt_72h["coef"])
        snap["platt_72h_intercept"] = float(platt_72h["intercept"])
    snap["risk_available"] = df_live["prob_y_surge_72h"].notna().values if "prob_y_surge_72h" in df_live.columns else True
    return snap


def write_live_prediction_log(log_path: str, snap: pd.DataFrame) -> str | None:
    """Persist live predictions, rotating mismatched legacy schemas without losing rows.

    If `log_path` already exists with a different column header (e.g., the legacy
    9-column schema), moves it unchanged to `live_predictions_log_legacy_<ts>.csv`
    and writes a fresh `log_path` with the new header. Returns backup path if rotated.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    rotated_to = None
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        old_cols = list(pd.read_csv(log_path, nrows=0).columns)
        new_cols = list(snap.columns)
        if old_cols != new_cols:
            stem, ext = os.path.splitext(log_path)
            ts = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y%m%d_%H%M%S")
            cand = f"{stem}_legacy_{ts}{ext}"
            idx = 1
            while os.path.exists(cand):
                cand = f"{stem}_legacy_{ts}_{idx}{ext}"
                idx += 1
            shutil.move(log_path, cand)
            rotated_to = cand
            snap.to_csv(log_path, index=False)
            return rotated_to

        old_log = pd.read_csv(log_path)
        merged = pd.concat([old_log, snap], ignore_index=True).drop_duplicates(["date", "district"], keep="last")
        merged.to_csv(log_path, index=False)
        return None

    snap.to_csv(log_path, index=False)
    return None


def apply_missing_rain_risk_guard(df_live: pd.DataFrame) -> pd.DataFrame:
    """Clear model probabilities to NaN whenever any required model rainfall input is NaN."""
    out = df_live.copy()
    req_cols = [c for c in MODEL_RAIN_COLS if c in out.columns]
    prob_cols = [c for c in out.columns if c.startswith("prob_")]
    if req_cols:
        missing_mask = out[req_cols].isna().any(axis=1)
        if prob_cols:
            out.loc[missing_mask, prob_cols] = float("nan")
        out["risk_available"] = ~missing_mask
    else:
        out["risk_available"] = True
    return out


def check_headroom_verified(frl, blue, orange, red, rule_lvl) -> tuple[bool, str | None]:
    """Verify FRL consistency against alert thresholds & rule level.

    Catches metadata anomalies such as Banasura Sagar (live.json FRL=770.0 m <
    Blue/Orange/Red 774.10-775.10 m and Rule 775.60 m; KSEB official bulletin lists
    775.600 m FRL). Returns (True, None) when verified or (False, reason) otherwise.
    """
    if pd.isna(frl):
        return False, "Missing FRL metadata — headroom unverified"
    conflicts = []
    for lbl, val in [("Blue", blue), ("Orange", orange), ("Red", red), ("Rule", rule_lvl)]:
        if pd.notna(val) and float(frl) < float(val) - 1e-6:
            conflicts.append(f"{lbl}={float(val):.2f} m")
    if conflicts:
        return (
            False,
            f"Feed FRL={float(frl):.2f} m is below {', '.join(conflicts)} (official KSEB KSEB-Site.pdf lists Banasurasagar FRL=775.600 m) — headroom marked unverified",
        )
    return True, None


# ---------------------------------------------------------------------------
# Stage 4 (14-District 24h/48h) & Periyar/Pamba Hourly (6h/24h/48h) Helpers
# ---------------------------------------------------------------------------
import html as _html
import json as _json

PP_DATUM_FIXES = (
    ("MANIKAL",     30.0, +75.00),
    ("PULLAKKAYAR", 20.0, +93.465),
    ("MADAMON",     25.0, +90.00),
)


def clean_live_ffs_hhs(station: str, raw_rows: list[dict], norm_info: dict) -> pd.Series:
    """Clean raw CWC FFS HHS observations using identical pre-2026 datum & range bounds."""
    med21 = float(norm_info["median_18_21"])
    lo_b, hi_b = med21 - 6.0, med21 + 18.0
    pts: dict[pd.Timestamp, list[float]] = {}
    for item in raw_rows or []:
        if not isinstance(item, dict):
            continue
        it_id = item.get("id") if isinstance(item.get("id"), dict) else {}
        if str(it_id.get("datatypeCode") or "").strip().upper() != "HHS":
            continue
        ts_raw = it_id.get("dataTime")
        val_raw = item.get("dataValue")
        if ts_raw is None or val_raw is None:
            continue
        try:
            v = float(val_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v) or v <= -900.0:
            continue
        for st_fix, thresh, off in PP_DATUM_FIXES:
            if station == st_fix and v < thresh:
                v += off
        if v < lo_b or v > hi_b:
            continue
        dt_h = pd.to_datetime(str(ts_raw), errors="coerce")
        if pd.isna(dt_h):
            continue
        dt_h = dt_h.floor("h")
        pts.setdefault(dt_h, []).append(v)

    if not pts:
        return pd.Series(dtype=float)
    out = pd.Series({k: float(np.median(vs)) for k, vs in pts.items()}).sort_index()
    return out


def compute_hourly_gauge_features(
    station: str,
    gauge_cfg: dict,
    norm_info: dict,
    hhs_series: pd.Series,
    rain_hourly_df: pd.DataFrame,
    now_hr: pd.Timestamp,
    up_hhs_series: pd.Series | None = None,
    up_norm_info: dict | None = None,
    dam_row: dict | None = None,
) -> dict:
    """Build causal feature vector at decision timestamp `now_hr` matching training schema."""
    full_idx = pd.date_range(now_hr - pd.Timedelta(days=30), now_hr, freq="1h")

    # Rain features (hourly Archive+Forecast series ending at now_hr)
    rs = rain_hourly_df.set_index("dt")["precip_mm"].reindex(full_idx)
    if rs.isna().any():
        rain_ok = not bool(rs.iloc[-48:].isna().any())
        rs_clean = rs.fillna(0.0)
    else:
        rain_ok = True
        rs_clean = rs

    def r_sum(hours: int) -> float:
        return float(rs_clean.iloc[-hours:].sum()) if rain_ok else float("nan")

    r6 = r_sum(6)
    r48 = r_sum(48)

    # River HHS features
    if len(hhs_series):
        s_valid = hhs_series[hhs_series.index <= now_hr]
    else:
        s_valid = pd.Series(dtype=float)

    if len(s_valid):
        last_ts = s_valid.index.max()
        age_h = max(0.0, float((now_hr - last_ts).total_seconds() / 3600.0))
        rwl_latest = float(s_valid.loc[last_ts])
        mu = float(norm_info["mu_18_21"])
        sd = max(float(norm_info["sd_18_21"]), 0.15)
        rwl_z_latest = (rwl_latest - mu) / sd

        def _delta(hrs: int) -> float:
            t_prev = last_ts - pd.Timedelta(hours=hrs)
            sub = s_valid[(s_valid.index >= t_prev - pd.Timedelta(hours=2)) & (s_valid.index <= t_prev + pd.Timedelta(hours=2))]
            return float(rwl_latest - sub.iloc[0]) if len(sub) else float("nan")

        win24 = s_valid[s_valid.index >= now_hr - pd.Timedelta(hours=24)]
        rwl_z_max_24h = float(((win24.max() - mu) / sd)) if len(win24) else float("nan")
        dh_6 = _delta(6)
        dh_12 = _delta(12)
        dh_24 = _delta(24)
        dh_48 = _delta(48)
        last_ts_str = last_ts.strftime("%Y-%m-%d %H:%M IST")
    else:
        age_h = float("nan")
        rwl_latest = float("nan")
        rwl_z_latest = float("nan")
        rwl_z_max_24h = float("nan")
        dh_6 = dh_12 = dh_24 = dh_48 = float("nan")
        last_ts_str = "Unavailable"

    # Upstream gauge
    up_z = float("nan")
    up_dh6 = float("nan")
    if up_hhs_series is not None and up_norm_info is not None and len(up_hhs_series):
        us = up_hhs_series[up_hhs_series.index <= now_hr]
        if len(us):
            ut = us.index.max()
            if (now_hr - ut).total_seconds() / 3600.0 <= 18.0:
                uv = float(us.loc[ut])
                umu = float(up_norm_info["mu_18_21"])
                usd = max(float(up_norm_info["sd_18_21"]), 0.15)
                up_z = (uv - umu) / usd
                us_p = us[(us.index >= ut - pd.Timedelta(hours=8)) & (us.index <= ut - pd.Timedelta(hours=4))]
                if len(us_p):
                    up_dh6 = float(uv - us_p.iloc[0])

    doy = int(now_hr.dayofyear)
    dam_row = dam_row or {}
    is_fresh = pd.notna(age_h) and age_h <= 14.0
    return {
        "station_code": gauge_cfg["station_code"],
        "station": station,
        "basin": gauge_cfg["basin"],
        "district": gauge_cfg["district"],
        "dt": now_hr.strftime("%Y-%m-%d %H:%M"),
        "latest_obs_ist": last_ts_str,
        "is_gauge_fresh": bool(is_fresh),
        "rain_available": bool(rain_ok),
        "rwl_latest": rwl_latest,
        "rwl_z_latest": rwl_z_latest,
        "obs_age_h": age_h,
        "dh_6h": dh_6,
        "dh_12h": dh_12,
        "dh_24h": dh_24,
        "dh_48h": dh_48,
        "rwl_z_max_24h": rwl_z_max_24h,
        "up_rwl_z": up_z,
        "up_dh_6h": up_dh6,
        "rain_1h": r_sum(1),
        "rain_3h": r_sum(3),
        "rain_6h": r6,
        "rain_12h": r_sum(12),
        "rain_24h": r_sum(24),
        "rain_48h": r48,
        "rain_7d": r_sum(168),
        "rain_14d": r_sum(336),
        "rain_30d": r_sum(720),
        "rain_burst_6h_48h": (r6 / max(r48, 1.0)) if (pd.notna(r6) and pd.notna(r48)) else float("nan"),
        "elevation_m": float(norm_info["median_18_21"]),
        "sin_doy": math.sin(2 * math.pi * doy / 366.0),
        "cos_doy": math.cos(2 * math.pi * doy / 366.0),
        "hour_ist": int(now_hr.hour),
        "dam_storage_pct_max": dam_row.get("dam_storage_pct_max", np.nan),
        "dam_headroom_min_m": dam_row.get("dam_headroom_min_m", np.nan),
        "dam_spillway_sum": dam_row.get("dam_spillway_sum", np.nan),
        "dam_inflow_max": dam_row.get("dam_inflow_max", np.nan),
        "dam_outflow_sum": dam_row.get("dam_outflow_sum", np.nan),
    }


def format_shap_plain_reasons(shap_vals: np.ndarray, feats: list[str], label_map: dict[str, str], top_k: int = 4) -> list[dict]:
    """Return top positive/negative SHAP drivers in plain language for inline decision cards."""
    pairs = sorted(zip(feats, shap_vals), key=lambda x: abs(float(x[1])), reverse=True)[:top_k]
    out = []
    for f, v in pairs:
        fv = float(v)
        out.append({
            "feature": f,
            "label": label_map.get(f, f),
            "shap": fv,
            "direction": "up" if fv >= 0 else "down",
            "text": f"{'Raises' if fv >= 0 else 'Lowers'} risk: {label_map.get(f, f)} ({fv:+.2f})",
        })
    return out


def build_ticker_items(
    status_label: str,
    is_live: bool,
    top_dist: str,
    top_tier: str,
    top_48_str: str,
    ffs_live_count: int,
    ffs_total_count: int,
    ffs_stale_names: list[str],
    dam_meta: dict,
    rain_null_count: int,
    gdacs_info: dict,
) -> list[dict]:
    """Build concise ticker headline pills with honest operational warnings (no silent green)."""
    items = [
        {"tone": "proto", "text": "RESEARCH PROTOTYPE — Verify with IMD, KSDMA (1070/1077) & CWC portals before field action"},
        {"tone": "risk" if top_tier in ("CRITICAL", "ALERT") else "info", "text": f"{status_label}: Highest 48h district risk = {top_dist} ({top_tier}, {top_48_str})"},
    ]
    if is_live:
        if ffs_live_count == 0:
            items.append({"tone": "warn", "text": "CWC Live River Feed: Offline/Unavailable — running Rain+Dams fallback (reduced accuracy)"})
        elif ffs_stale_names:
            items.append({"tone": "warn", "text": f"CWC Periyar/Pamba FFS: {ffs_live_count}/{ffs_total_count} fresh; stale/offline: {', '.join(ffs_stale_names[:3])}"})
        else:
            items.append({"tone": "ok", "text": f"CWC Periyar/Pamba FFS: {ffs_live_count}/{ffs_total_count} live gauges online (6h/24h/48h model active)"})
        if not dam_meta.get("available"):
            items.append({"tone": "warn", "text": "KSEB Dams: Feed unavailable (other/Irrigation dams not covered)"})
        elif dam_meta.get("is_stale") or dam_meta.get("missing_dams"):
            miss_txt = f"; missing: {', '.join(dam_meta['missing_dams'])}" if dam_meta.get("missing_dams") else ""
            items.append({"tone": "warn", "text": f"KSEB Dams ({dam_meta.get('last_update', '?')}): stale or incomplete{miss_txt}; Irrigation dams not covered"})
        if rain_null_count > 0:
            items.append({"tone": "warn", "text": f"Open-Meteo Rain: missing hours in {rain_null_count} district(s) marked Risk unavailable"})
        gstat = gdacs_info.get("status", "unavailable")
        if gstat == "active":
            names = ", ".join(s["name"] for s in gdacs_info.get("storms", []))
            items.append({"tone": "risk", "text": f"GDACS NIO Cyclone Active: {names} (context only)"})
        elif gstat == "unavailable":
            items.append({"tone": "warn", "text": "GDACS Cyclone Feed: Data unavailable"})
    items.append({"tone": "info", "text": "Scope: River-gauge surge readiness (6h/24h/48h) — excludes landslides, urban drains & unlogged releases"})
    return items


def build_ticker_html(items: list[dict]) -> str:
    """Render compact single-line moving headline marquee HTML for st.iframe (hover to pause)."""
    tone_colors = {
        "proto": ("#0F172A", "#F8FAFC", "#F59E0B"),
        "risk":  ("#B91C1C", "#FFFFFF", "#FCA5A5"),
        "warn":  ("#92400E", "#FEF3C7", "#F59E0B"),
        "ok":    ("#065F46", "#ECFDF5", "#34D399"),
        "info":  ("#1E3A8A", "#EFF6FF", "#60A5FA"),
    }
    pills = []
    for it in items:
        bg, fg, brd = tone_colors.get(it.get("tone", "info"), tone_colors["info"])
        txt = _html.escape(str(it.get("text", "")))
        pills.append(
            f"<span class='tk-item' style='background:{bg};color:{fg};border-left:3px solid {brd};'>{txt}</span>"
        )
    track = "".join(pills)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; height: 42px; }}
.tk-wrap {{
  width: 100%; height: 40px; overflow: hidden; background: #0B1220; border: 1px solid #1E293B;
  border-radius: 8px; display: flex; align-items: center;
  font-family: system-ui, -apple-system, Segoe UI, sans-serif;
}}
.tk-track {{
  display: inline-flex; align-items: center; white-space: nowrap; gap: 14px;
  padding-left: 10px; will-change: transform;
  animation: tk-scroll 52s linear infinite;
}}
.tk-wrap:hover .tk-track {{ animation-play-state: paused; }}
.tk-item {{
  display: inline-block; padding: 4px 12px; border-radius: 4px;
  font-size: 12.5px; font-weight: 600; letter-spacing: 0.1px; flex-shrink: 0;
}}
@keyframes tk-scroll {{
  0% {{ transform: translateX(0); }}
  100% {{ transform: translateX(-50%); }}
}}
@media (prefers-reduced-motion: reduce) {{
  .tk-track {{ animation: none; }}
}}
</style>
</head>
<body>
<div class="tk-wrap" title="Hover to pause live headlines">
  <div class="tk-track">{track}{track}</div>
</div>
</body>
</html>"""


def build_district_leaflet_html(
    sel_dist: str,
    dist_feat: dict,
    taluk_feats: list[dict],
    lsgd_feats: list[dict],
    river_feats: list[dict],
    gauge_pts: list[dict],
    dam_pts: list[dict],
    dist_color: str,
    dist_tier: str,
    dist_prof: dict | None = None,
    all_dist_fc: dict | None = None,
    gdacs_storms: list[dict] | None = None,
    radar_tile_url: str | None = None,
    radar_frames: list[dict] | None = None,
    include_gibs: bool = False,
    wind_note: str | None = None,
) -> str:
    """Build standalone interactive Leaflet map HTML for st.iframe (zero new pip packages).

    Bounded to Kerala + North Indian Ocean approach corridor (-2..32N, 44..102E) so
    officers can inspect sub-district exposure or zoom out to monitor animated RainViewer
    rain radar intensity, NASA VIIRS cloud / GPM IMERG satellite layers, GDACS cyclone tracks,
    and surface wind/pressure (display-only context).
    """
    prof = dist_prof or {}
    r24_med = prof.get("median_24h_rain_surge_mm")
    r48_med = prof.get("median_48h_rain_surge_mm")
    rain_ref = f"Dist. median surge rain: 24h={r24_med}mm, 48h={r48_med}mm" if r24_med is not None else "Dist. rain threshold: see Audit tab"

    dist_fc = {"type": "FeatureCollection", "features": [dist_feat]}
    kerala_fc = all_dist_fc or dist_fc
    taluk_fc = {"type": "FeatureCollection", "features": taluk_feats}
    lsgd_fc = {"type": "FeatureCollection", "features": lsgd_feats}
    river_fc = {"type": "FeatureCollection", "features": river_feats}

    storms_clean = []
    for s in (gdacs_storms or []):
        storms_clean.append({
            "name": s.get("name", "Cyclone"),
            "alertlevel": s.get("alertlevel", "Unknown"),
            "severity": s.get("severity", "N/A"),
            "lat": s.get("lat"),
            "lon": s.get("lon"),
            "datemodified": s.get("datemodified", ""),
            "report_url": s.get("report_url", ""),
            "track_points": s.get("track_points", []),
        })

    frames_clean = list(radar_frames or [])
    if (not frames_clean) and radar_tile_url:
        frames_clean = [{"url": radar_tile_url, "label": "Latest Radar"}]

    safe_meta = {
        "district": sel_dist,
        "tier": dist_tier,
        "color": dist_color,
        "rain_ref": rain_ref,
        "gauges": gauge_pts,
        "dams": dam_pts,
        "storms": storms_clean,
        "radar_frames": frames_clean,
        "include_gibs": bool(include_gibs),
        "wind_note": wind_note or "",
    }

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: system-ui, sans-serif; }}
  .info-badge {{
    background: rgba(255,255,255,0.93); padding: 5px 8px; border-radius: 5px;
    font-size: 11px; color: #1E293B; border: 1px solid #CBD5E1; max-width: 265px;
  }}
  .view-bar {{
    display: flex; gap: 4px; flex-wrap: wrap;
  }}
  .view-btn {{
    background: rgba(15,23,42,0.88); color: #F8FAFC; border: 1px solid #475569;
    border-radius: 5px; padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .view-btn:hover {{ background: #1E293B; }}
  .view-btn.storm {{ background: #B91C1C; border-color: #FCA5A5; }}
  .radar-box {{
    background: rgba(15,23,42,0.92); color: #F8FAFC; padding: 6px 9px; border-radius: 6px;
    border: 1px solid #334155; font-size: 11px; min-width: 205px;
  }}
  .radar-row {{ display: flex; align-items: center; gap: 6px; }}
  .radar-legend {{
    height: 6px; border-radius: 3px; margin-top: 4px;
    background: linear-gradient(90deg, #60A5FA 0%, #22C55E 35%, #FACC15 65%, #EF4444 85%, #A855F7 100%);
  }}
  .radar-labels {{
    display: flex; justify-content: space-between; font-size: 9.5px; color: #CBD5E1; margin-top: 2px;
  }}
</style>
</head>
<body>
<div id="map"></div>
<script>
const META = {_json.dumps(safe_meta)};
const DIST_FC = {_json.dumps(dist_fc)};
const KERALA_FC = {_json.dumps(kerala_fc)};
const TALUK_FC = {_json.dumps(taluk_fc)};
const LSGD_FC = {_json.dumps(lsgd_fc)};
const RIVER_FC = {_json.dumps(river_fc)};

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

const regionBounds = L.latLngBounds([[-2.0, 44.0], [32.0, 102.0]]);
const map = L.map('map', {{
  zoomControl: true,
  preferCanvas: true,
  minZoom: 4,
  maxBounds: regionBounds,
  maxBoundsViscosity: 0.75
}});
const esriTopo = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
  maxZoom: 17,
  attribution: 'Tiles &copy; Esri &middot; Boundaries: OpenStreetMap (ODbL 1.0)'
}}).addTo(map);
const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
  maxZoom: 17,
  attribution: 'Imagery &copy; Esri &middot; Boundaries: OpenStreetMap (ODbL 1.0)'
}});

const keralaAllLayer = L.geoJSON(KERALA_FC, {{
  style: () => ({{ color: '#334155', weight: 1.2, fillColor: '#94A3B8', fillOpacity: 0.04 }})
}}).addTo(map);

const distLayer = L.geoJSON(DIST_FC, {{
  style: () => ({{ color: '#0F172A', weight: 2.5, fillColor: META.color, fillOpacity: 0.14 }}),
}}).addTo(map);

const talukLayer = L.geoJSON(TALUK_FC, {{
  style: f => {{
    const low = f.properties && f.properties.lowland_flag;
    return {{ color: '#475569', weight: 1.3, dashArray: '3,3', fillColor: low ? '#F59E0B' : '#94A3B8', fillOpacity: low ? 0.22 : 0.05 }};
  }},
  onEachFeature: (f, layer) => {{
    const p = f.properties || {{}};
    const elev = (p.elev_m !== null && p.elev_m !== undefined) ? (p.elev_m + ' m') : 'N/A';
    const lowTxt = p.lowland_flag ? 'Lowland (<=15m DEM exposure)' : 'Upland/Midland';
    layer.bindTooltip(
      `<b>Taluk: ${{esc(p.taluk)}}</b><br>Parent Alert: ${{esc(META.district)}} (${{esc(META.tier)}})<br>Centroid Elev: ${{esc(elev)}} · ${{lowTxt}}<br>${{esc(META.rain_ref)}}<br><i>Sub-district probabilities not validated</i>`
    );
  }}
}}).addTo(map);

const lsgdLayer = L.geoJSON(LSGD_FC, {{
  style: f => {{
    const low = f.properties && f.properties.lowland_flag;
    return {{ color: '#64748B', weight: 0.8, fillColor: low ? '#FB923C' : '#CBD5E1', fillOpacity: low ? 0.20 : 0.03 }};
  }},
  onEachFeature: (f, layer) => {{
    const p = f.properties || {{}};
    const elev = (p.elev_m !== null && p.elev_m !== undefined) ? (p.elev_m + ' m') : 'N/A';
    layer.bindTooltip(
      `<b>${{esc(p.lsgd)}}</b> (${{esc(p.lsgd_type)}})<br>Elev: ${{esc(elev)}} · Parent District: ${{esc(META.district)}}<br><i>Historical/DEM exposure context only</i>`
    );
  }}
}});

const riverLayer = L.geoJSON(RIVER_FC, {{
  style: () => ({{ color: '#0284C7', weight: 2.2, opacity: 0.85 }}),
  onEachFeature: (f, layer) => {{
    layer.bindTooltip(`River: ${{esc((f.properties || {{}}).river)}} (OSM ODbL)`);
  }}
}}).addTo(map);

const gaugeGroup = L.layerGroup().addTo(map);
META.gauges.forEach(g => {{
  const col = g.color || '#2563EB';
  const m = L.circleMarker([g.lat, g.lon], {{
    radius: g.primary ? 8 : 6,
    color: '#FFFFFF', weight: 2, fillColor: col, fillOpacity: 0.95
  }}).addTo(gaugeGroup);
  m.bindPopup(`<b>${{esc(g.name)}} (CWC Gauge)</b><br>${{esc(g.summary || '')}}`);
  m.bindTooltip(`${{esc(g.name)}}: ${{esc(g.short || '')}}`);
}});

const damGroup = L.layerGroup().addTo(map);
META.dams.forEach(d => {{
  const col = d.color || '#7C3AED';
  const m = L.circleMarker([d.lat, d.lon], {{
    radius: 6, color: '#1E1B4B', weight: 1.5, fillColor: col, fillOpacity: 0.95
  }}).addTo(damGroup);
  m.bindPopup(`<b>${{esc(d.name)}} (KSEB Dam)</b><br>${{esc(d.summary || '')}}`);
  m.bindTooltip(`Dam: ${{esc(d.name)}}`);
}});

const cycloneGroup = L.layerGroup().addTo(map);
const stormBoundsPts = [[8.0, 74.5], [12.8, 77.6]];
(META.storms || []).forEach(s => {{
  if (s.lat !== null && s.lon !== null) {{
    stormBoundsPts.push([s.lat, s.lon]);
    const sm = L.circleMarker([s.lat, s.lon], {{
      radius: 10, color: '#FFFFFF', weight: 2.5, fillColor: '#DC2626', fillOpacity: 0.92
    }}).addTo(cycloneGroup);
    const linkHtml = s.report_url ? `<br><a href="${{esc(s.report_url)}}" target="_blank" rel="noopener">Official GDACS Report</a>` : '';
    sm.bindPopup(
      `<b>Cyclone: ${{esc(s.name)}}</b><br>Alert: ${{esc(s.alertlevel)}}<br>Severity: ${{esc(s.severity)}}<br>Updated: ${{esc(s.datemodified)}} UTC${{linkHtml}}<br><i>Display-only awareness</i>`
    );
    sm.bindTooltip(`Cyclone ${{esc(s.name)}} (${{esc(s.alertlevel)}})`);
  }}
  const segs = {{}};
  (s.track_points || []).forEach(pt => {{
    const key = pt.seg_id + '::' + pt.kind;
    if (!segs[key]) segs[key] = {{ kind: pt.kind, pts: [] }};
    segs[key].pts.push(pt);
    stormBoundsPts.push([pt.lat, pt.lon]);
  }});
  Object.values(segs).forEach(seg => {{
    seg.pts.sort((a, b) => (a.order || 0) - (b.order || 0));
    const latlngs = seg.pts.map(p => [p.lat, p.lon]);
    const isFc = seg.kind === 'Forecast Track';
    if (latlngs.length >= 2) {{
      const pl = L.polyline(latlngs, {{
        color: isFc ? '#EF4444' : '#F59E0B',
        weight: 3,
        dashArray: isFc ? '6,5' : null,
        opacity: 0.9
      }}).addTo(cycloneGroup);
      pl.bindTooltip(`${{esc(s.name)}}: ${{esc(seg.kind)}} (GDACS)`);
    }}
  }});
}});

const overlays = {{
  'All Kerala Districts (ODbL)': keralaAllLayer,
  'Taluks (ODbL, Lowland<=15m tint)': talukLayer,
  'Panchayats / LSGDs (ODbL)': lsgdLayer,
  'Major Rivers (ODbL)': riverLayer,
  'CWC River Gauges': gaugeGroup,
  'KSEB Hydel Dams': damGroup,
  'GDACS Cyclones & Tracks': cycloneGroup,
}};

if (META.include_gibs) {{
  const gibsRain = L.tileLayer('https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/IMERG_Precipitation_Rate/default/default/GoogleMapsCompatible_Level6/{{z}}/{{y}}/{{x}}.png', {{
    opacity: 0.60, maxNativeZoom: 6, maxZoom: 17,
    attribution: 'Rain Rate &copy; NASA GPM IMERG'
  }});
  const gibsCloud = L.tileLayer('https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_SNPP_CorrectedReflectance_TrueColor/default/default/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg', {{
    opacity: 0.65, maxNativeZoom: 9, maxZoom: 17,
    attribution: 'Cloud Satellite &copy; NASA VIIRS SNPP'
  }});
  overlays['NASA GPM Rain Rate (IMERG)'] = gibsRain;
  overlays['NASA Cloud Satellite (VIIRS)'] = gibsCloud;
}}

const radarFrames = META.radar_frames || [];
if (radarFrames.length > 0) {{
  const radarGroup = L.layerGroup().addTo(map);
  const radarLayers = radarFrames.map((fr, idx) => L.tileLayer(fr.url, {{
    opacity: idx === radarFrames.length - 1 ? 0.62 : 0.0,
    maxNativeZoom: 7, maxZoom: 17,
    attribution: 'Rain Radar &copy; RainViewer'
  }}).addTo(radarGroup));
  overlays['Live Rain Radar Loop (RainViewer)'] = radarGroup;

  let curIdx = radarLayers.length - 1;
  let playing = false;
  let timerId = null;

  const rCtrl = L.control({{ position: 'bottomright' }});
  rCtrl.onAdd = () => {{
    const box = L.DomUtil.create('div', 'radar-box');
    L.DomEvent.disableClickPropagation(box);
    box.innerHTML = `<div class="radar-row">` +
      `<button type="button" id="rv-play" class="view-btn" style="padding:2px 7px;">Play</button>` +
      `<input id="rv-rng" type="range" min="0" max="${{radarLayers.length - 1}}" value="${{curIdx}}" style="width:95px;" />` +
      `<span id="rv-ts" style="font-weight:700;">${{esc(radarFrames[curIdx].label || 'Latest')}}</span>` +
      `</div>` +
      `<div class="radar-legend"></div>` +
      `<div class="radar-labels"><span>Light</span><span>Mod</span><span>Heavy</span><span>Extreme dBZ</span></div>`;
    return box;
  }};
  rCtrl.addTo(map);

  const showFrame = (nextIdx) => {{
    curIdx = (nextIdx + radarLayers.length) % radarLayers.length;
    radarLayers.forEach((ly, i) => ly.setOpacity(i === curIdx ? 0.62 : 0.0));
    const tsEl = document.getElementById('rv-ts');
    const rgEl = document.getElementById('rv-rng');
    if (tsEl) tsEl.textContent = radarFrames[curIdx].label || 'Radar';
    if (rgEl) rgEl.value = String(curIdx);
  }};

  setTimeout(() => {{
    const btn = document.getElementById('rv-play');
    const rng = document.getElementById('rv-rng');
    if (rng) rng.addEventListener('input', e => showFrame(parseInt(e.target.value, 10) || 0));
    if (btn) btn.addEventListener('click', () => {{
      playing = !playing;
      btn.textContent = playing ? 'Pause' : 'Play';
      if (playing) {{
        timerId = setInterval(() => showFrame(curIdx + 1), 750);
      }} else if (timerId) {{
        clearInterval(timerId);
        timerId = null;
      }}
    }});
  }}, 50);
}}

L.control.layers({{
  'Terrain & Rivers (Esri Topo)': esriTopo,
  'Satellite Imagery (Esri)': esriSat,
}}, overlays, {{ collapsed: true }}).addTo(map);

const viewCtrl = L.control({{ position: 'topright' }});
viewCtrl.onAdd = () => {{
  const div = L.DomUtil.create('div', 'view-bar');
  const bDist = L.DomUtil.create('button', 'view-btn', div);
  bDist.type = 'button';
  bDist.textContent = 'Focus District';
  bDist.onclick = (e) => {{ L.DomEvent.stop(e); map.fitBounds(distLayer.getBounds(), {{ padding: [16, 16] }}); }};

  const bKer = L.DomUtil.create('button', 'view-btn', div);
  bKer.type = 'button';
  bKer.textContent = 'Kerala + Seas';
  bKer.onclick = (e) => {{ L.DomEvent.stop(e); map.fitBounds([[5.5, 68.5], [14.8, 82.5]]); }};

  if ((META.storms || []).length > 0) {{
    const bSt = L.DomUtil.create('button', 'view-btn storm', div);
    bSt.type = 'button';
    bSt.textContent = 'Cyclone View';
    bSt.onclick = (e) => {{ L.DomEvent.stop(e); map.fitBounds(L.latLngBounds(stormBoundsPts), {{ padding: [24, 24] }}); }};
  }}
  return div;
}};
viewCtrl.addTo(map);

const note = L.control({{ position: 'bottomleft' }});
note.onAdd = () => {{
  const d = L.DomUtil.create('div', 'info-badge');
  const wHtml = META.wind_note ? `<br><b>Surface Weather:</b> ${{esc(META.wind_note)}}` : '';
  d.innerHTML = '<b>Exposure Note:</b> Amber tint marks lowland DEM <=15m centroids (ODbL). Alerts apply at District / CWC Gauge level.' + wHtml;
  return d;
}};
note.addTo(map);

try {{
  map.fitBounds(distLayer.getBounds(), {{ padding: [16, 16] }});
}} catch (e) {{
  map.setView([10.1, 76.5], 9);
}}
</script>
</body>
</html>"""

