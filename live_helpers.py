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
    platt_72h: dict,
) -> pd.DataFrame:
    """Build structured audit log rows recording data age and calibration parameters."""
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
    if req_cols:
        missing_mask = out[req_cols].isna().any(axis=1)
        out.loc[missing_mask, ["prob_y_surge_24h", "prob_y_surge_72h"]] = float("nan")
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
