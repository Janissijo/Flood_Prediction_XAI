"""Pure-Python helpers for app_thesis_demo.py live feed parsing and validation."""

import math
import re
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

_LEGEND_SPLIT_RE = re.compile(
    r"(?:Colour Code|Yellow\s+[^\x00-\x7F]|Orange\s+[^\x00-\x7F]|Red\s+[^\x00-\x7F]|Blue\s+[^\x00-\x7F]|2nd Stage of alert|3rd Stage of alert)",
    re.IGNORECASE,
)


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
