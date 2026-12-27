"""Pure-Python helpers for app_thesis_demo.py live feed parsing and validation."""

import re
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


def compute_live_rain_windows(rains: list[float], t_idx: int) -> dict:
    """Compute model rolling rain sums (using full-day today at t_idx) and
    the strictly complete past-3-day sum [t_idx-3 : t_idx] for the pre-2025 rain check.
    """
    r1 = rains[t_idx]
    r2 = sum(rains[max(0, t_idx - 1):t_idx + 1])
    r3 = sum(rains[max(0, t_idx - 2):t_idx + 1])
    r7 = sum(rains[max(0, t_idx - 6):t_idx + 1])
    r14 = sum(rains[max(0, t_idx - 13):t_idx + 1])
    r30 = sum(rains[max(0, t_idx - 29):t_idx + 1])
    r3_complete = sum(rains[max(0, t_idx - 3):t_idx])
    f3 = sum(rains[t_idx + 1:t_idx + 4])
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
