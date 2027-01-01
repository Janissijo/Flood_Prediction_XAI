"""
collect_daily_2027.py
---------------------
Standalone daily operational & 2027-evaluation data collector using ONLY Python stdlib,
requests, and pandas (existing dependencies only; zero secrets in code).

Stores immutable snapshots inside --data-dir (intended to point at a separate private
Git data repository):
  - Open-Meteo Forecast API (unchanged raw payload + fetch timestamps)
  - Open-Meteo Archive API (stored separately under open_meteo_archive/, never in place of Forecast)
  - KSEB live.json dam snapshots (unchanged payload + fetch & per-dam observation times)
  - NWDP CWC Kerala river level (031, 009, 015) & daily discharge deltas (unseen raw rows only)
  - Structured append-only run log (logs/collection_runs.jsonl) flagging failures & stale sources
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_CENTROIDS = Path(__file__).resolve().parent.parent / "Data" / "kerala_district_centroids.json"
HEADERS = {"User-Agent": "KeralaFloodCollector/1.0 (+https://github.com)"}

KSEB_LIVE_URL = "https://raw.githubusercontent.com/amith-vp/Kerala-Dam-Water-Levels/main/live.json"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

IMD_WFS_URL = "https://reactjs.imd.gov.in/geoserver/ows"
IMD_WFS_PROPERTIES = (
    "id,ID,Obj_id,Date,UTC,District,Day_1,Day_2,Day_3,Day_4,Day_5,"
    "Day1_Color,Day2_Color,Day3_Color,Day4_Color,Day5_Color,"
    "Day1_text,Day2_text,Day3_text,Day4_text,Day5_text,updated_at,mc,rmc,state,sub"
)
IMD_WFS_KERALA_CQL = (
    "District IN ('THIRUVANANTHAPURAM','KOLLAM','PATHANAMTHITTA','ALAPPUZHA',"
    "'KOTTAYAM','IDUKKI','ERNAKULAM','THRISSUR','PALAKKAD','MALAPPURAM',"
    "'KOZHIKODE','WAYANAD','KANNUR','KASARAGOD','KASARGOD')"
)
KERALA_DISTRICTS_14 = (
    "Alappuzha",
    "Ernakulam",
    "Idukki",
    "Kannur",
    "Kasaragod",
    "Kollam",
    "Kottayam",
    "Kozhikode",
    "Malappuram",
    "Palakkad",
    "Pathanamthitta",
    "Thiruvananthapuram",
    "Thrissur",
    "Wayanad",
)

SACHET_ALL_ALERTS_URL = "https://sachet.ndma.gov.in/cap_public_website/FetchAllAlertDetails"
SACHET_KERALA_RSS_URL = "https://sachet.ndma.gov.in/cap_public_website/rss/rss_kerala.xml"
SACHET_CAP_XML_URL = "https://sachet.ndma.gov.in/cap_public_website/FetchXMLFile"

NWDP_CKAN_DATASTORE_URL = "https://nwdp.nwic.gov.in/api/3/action/datastore_search"

CWC_FFS_DATA_URL = "https://ffs.india-water.gov.in/iam/api/new-entry-data/specification/"
CWC_FFS_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://ffs.india-water.gov.in/",
}
CWC_FFS_PERIYAR_PAMBA_STATIONS = [
    {"code": "012-SWRDKOCHI", "name": "NEELEESWARAM", "basin": "Periyar", "kind": "river", "datatypes": ("HHS",)},
    {"code": "016-SWRDKOCHI", "name": "VANDIPERIYAR", "basin": "Periyar", "kind": "river", "datatypes": ("HHS",)},
    {"code": "011-SWRDKOCHI", "name": "ARANGALI", "basin": "Chalakudy/Periyar", "kind": "river", "datatypes": ("HHS",)},
    {"code": "018-SWRDKOCHI", "name": "MALAKKARA", "basin": "Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "038-SWRDKOCHI", "name": "MADAMON", "basin": "Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "032-SWRDKOCHI", "name": "MANIKAL", "basin": "Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "017-SWRDKOCHI", "name": "KALLOOPPARA", "basin": "Manimala/Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "020-SWRDKOCHI", "name": "THUMPAMON", "basin": "Achankovil/Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "035-SWRDKOCHI", "name": "PULLAKKAYAR", "basin": "Manimala/Pamba", "kind": "river", "datatypes": ("HHS",)},
    {"code": "0024-SWRDKOCHI", "name": "Idukki", "basin": "Periyar", "kind": "reservoir", "datatypes": ("HHS", "FIN", "FOU", "STR")},
    {"code": "0025-SWRDKOCHI", "name": "Idamalayar", "basin": "Periyar", "kind": "reservoir", "datatypes": ("HHS", "FIN", "FOU", "STR")},
]
CWC_FFS_UNIT_NOTES = {
    "HHS": "m",
    "FIN": "cumec",
    "FOU": "cumec",
    "STR": "mcm",
}

NWDP_CWC_SOURCES = [
    {
        "key": "cwc_031_rwl",
        "kind": "rwl",
        "resource_id": "7c9f934f-9643-41e5-bfb4-2807cacc5573",
        "val_col": "River Water Level Manual Hourly (meter)",
        "url": "https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/7c9f934f-9643-41e5-bfb4-2807cacc5573/download/rwl_manual_hr_cwc_031_2026_2030.csv",
        "stale_hours": 72.0,
    },
    {
        "key": "cwc_009_rwl",
        "kind": "rwl",
        "resource_id": "37cba82e-f745-4004-80d2-b05cad65b8e4",
        "val_col": "River Water Level Manual Hourly (meter)",
        "url": "https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/37cba82e-f745-4004-80d2-b05cad65b8e4/download/rwl_manual_hr_cwc_009_2026_2030.csv",
        "stale_hours": 72.0,
    },
    {
        "key": "cwc_015_rwl",
        "kind": "rwl",
        "resource_id": "8b7f54f8-b6e0-4ac8-996b-cc768fd2b299",
        "val_col": "River Water Level Manual Hourly (meter)",
        "url": "https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/8b7f54f8-b6e0-4ac8-996b-cc768fd2b299/download/rwl_manual_hr_cwc_015_2026_2030.csv",
        "stale_hours": 72.0,
    },
    {
        "key": "cwc_kl_discharge",
        "kind": "discharge",
        "resource_id": "4c771ce1-6646-4dbc-9984-e40a3d5bd21f",
        "val_col": "Manual Daily River Water Discharge (m3/sec)",
        "url": "https://nwdp.nwic.gov.in/dataset/08fa3fd0-7861-471d-a295-27c1b239d1fa/resource/4c771ce1-6646-4dbc-9984-e40a3d5bd21f/download/river_discharge_manual_daily_cwc_kl_2026_2030.csv",
        "stale_hours": 168.0,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def open_meteo_content_sha256(payload: list[dict[str, Any]]) -> str:
    """Hash Open-Meteo weather arrays ignoring volatile server metadata (generationtime_ms)."""
    stripped = [{k: v for k, v in item.items() if k != "generationtime_ms"} for item in payload]
    return hashlib.sha256(json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def unique_path(base_dir: Path, stem: str, suffix: str) -> Path:
    """Create a collision-free file path so existing snapshots can never be overwritten."""
    base_dir.mkdir(parents=True, exist_ok=True)
    candidate = base_dir / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate
    idx = 1
    while True:
        alt = base_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1


def write_json_exclusive(path: Path, payload: Any, compress: bool = False) -> None:
    """Write JSON atomically using exclusive create ('x'/'xb'); raises FileExistsError if present."""
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    if compress:
        with open(path, "xb") as fh:
            with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
                gz.write(raw)
    else:
        with open(path, "xb") as fh:
            fh.write(raw)


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_dict(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_log_record(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def http_get_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: tuple[int, int] = (15, 60),
    retries: int = 3,
    backoff_sec: float = 2.0,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    req_headers = {**HEADERS, **headers} if headers else HEADERS
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=req_headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries and backoff_sec > 0:
                time.sleep(backoff_sec * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def load_station_time_index(path: Path) -> dict[tuple[str, str], str]:
    """Load persisted (Station, Data Acquisition Time) -> raw_val mapping."""
    if not path.exists():
        return {}
    idx: dict[tuple[str, str], str] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if not ln:
                continue
            parts = ln.split("\t", 2)
            if len(parts) == 3:
                idx[(parts[0], parts[1])] = parts[2]
    return idx


def write_station_time_index(path: Path, index: dict[tuple[str, str], str]) -> None:
    """Persist (Station, Data Acquisition Time) -> raw_val atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
            for (st, tm), val in sorted(index.items()):
                st_c = st.replace("\t", " ").replace("\n", " ")
                tm_c = tm.replace("\t", " ").replace("\n", " ")
                val_c = val.replace("\t", " ").replace("\n", " ")
                gz.write(f"{st_c}\t{tm_c}\t{val_c}\n".encode("utf-8"))
    tmp.replace(path)


def build_open_meteo_url(base_url: str, params: dict[str, Any]) -> str:
    return f"{base_url}?{urlencode(params)}"


def parse_dmy_date(raw: Any) -> datetime | None:
    s = str(raw or "").strip()
    m = re.match(r"^(\d{2})\.(\d{2})\.(\d{4})$", s)
    if not m:
        return None
    try:
        return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)), tzinfo=IST)
    except ValueError:
        return None


def collect_open_meteo_forecast(
    session: requests.Session,
    data_dir: Path,
    centroids: dict[str, dict[str, float]],
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
) -> dict[str, Any]:
    source = "open_meteo_forecast"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    dists = sorted(centroids.keys())
    params = {
        "latitude": ",".join(str(centroids[d]["lat"]) for d in dists),
        "longitude": ",".join(str(centroids[d]["lon"]) for d in dists),
        "daily": "precipitation_sum,et0_fao_evapotranspiration",
        "hourly": "precipitation",
        "past_days": 7,
        "forecast_days": 7,
        "timezone": "Asia/Kolkata",
    }
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "snapshot_path": None,
        "error": None,
    }
    try:
        resp = http_get_with_retry(session, OPEN_METEO_FORECAST_URL, params=params, timeout=(15, 45))
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) != len(dists):
            raise ValueError(f"Expected {len(dists)} entries, got {type(payload).__name__} len={len(payload) if isinstance(payload, list) else 'N/A'}")

        daily_dates = []
        null_precip = 0
        null_et0 = 0
        today_missing_precip = 0
        for item in payload:
            dl = item.get("daily") if isinstance(item, dict) else None
            if not isinstance(dl, dict) or not isinstance(dl.get("time"), list) or not dl["time"]:
                raise ValueError("Missing daily.time array in forecast payload")
            times = dl["time"]
            pr = dl.get("precipitation_sum") or []
            et = dl.get("et0_fao_evapotranspiration") or []
            daily_dates.extend(times)
            null_precip += sum(1 for v in pr if v is None)
            null_et0 += sum(1 for v in et if v is None)
            if today_ist in times:
                idx = times.index(today_ist)
                if idx >= len(pr) or pr[idx] is None:
                    today_missing_precip += 1
            else:
                today_missing_precip += 1

        max_dt = max(daily_dates)
        min_dt = min(daily_dates)
        rec["min_obs_time"] = min_dt
        rec["max_obs_time"] = max_dt
        rec["null_daily_precip_count"] = null_precip
        rec["null_daily_et0_count"] = null_et0

        stale_reasons = []
        if today_ist not in daily_dates:
            stale_reasons.append(f"target date {today_ist} absent from forecast payload")
        elif today_missing_precip > 0:
            stale_reasons.append(f"{today_missing_precip}/{len(dists)} districts have null precip for {today_ist}")
        if stale_reasons:
            rec["is_stale"] = True
            rec["stale_reason"] = "; ".join(stale_reasons)

        payload_hash = open_meteo_content_sha256(payload)
        hash_key = f"{source}:{today_ist}"
        if latest_hashes.get(hash_key) == payload_hash:
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
            return rec

        envelope = {
            "run_id": run_id,
            "fetched_at_utc": now_utc.isoformat(),
            "fetched_at_ist": now_ist.isoformat(),
            "source": source,
            "request_url": build_open_meteo_url(OPEN_METEO_FORECAST_URL, params),
            "districts_order": dists,
            "payload_sha256": payload_hash,
            "raw_response": payload,
        }
        snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"forecast_{run_id}", ".json.gz")
        write_json_exclusive(snap_path, envelope, compress=True)
        latest_hashes[hash_key] = payload_hash
        rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")
        rec["new_records"] = len(dists)
        rec["status"] = "STALE" if rec["is_stale"] else "OK"
    except Exception as exc:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def collect_open_meteo_archive(
    session: requests.Session,
    data_dir: Path,
    centroids: dict[str, dict[str, float]],
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
) -> dict[str, Any]:
    """Fetch Open-Meteo Archive separately for delayed ground-truth comparison (never replaces Forecast)."""
    source = "open_meteo_archive"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    end_dt = (now_ist - timedelta(days=2)).strftime("%Y-%m-%d")
    start_dt = (now_ist - timedelta(days=16)).strftime("%Y-%m-%d")
    dists = sorted(centroids.keys())
    params = {
        "latitude": ",".join(str(centroids[d]["lat"]) for d in dists),
        "longitude": ",".join(str(centroids[d]["lon"]) for d in dists),
        "start_date": start_dt,
        "end_date": end_dt,
        "daily": "precipitation_sum,et0_fao_evapotranspiration",
        "timezone": "Asia/Kolkata",
    }
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "snapshot_path": None,
        "error": None,
    }
    try:
        resp = http_get_with_retry(session, OPEN_METEO_ARCHIVE_URL, params=params, timeout=(15, 45))
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) != len(dists):
            raise ValueError(f"Expected {len(dists)} archive entries, got {type(payload).__name__}")

        nonnull_dates = []
        for item in payload:
            dl = item.get("daily") or {}
            times = dl.get("time") or []
            pr = dl.get("precipitation_sum") or []
            for dt_s, v in zip(times, pr):
                if v is not None:
                    nonnull_dates.append(dt_s)
        if nonnull_dates:
            rec["min_obs_time"] = min(nonnull_dates)
            rec["max_obs_time"] = max(nonnull_dates)
            max_dt_obj = datetime.strptime(rec["max_obs_time"], "%Y-%m-%d").replace(tzinfo=IST) + timedelta(hours=23)
            age_h = max(0.0, (now_ist - max_dt_obj).total_seconds() / 3600.0)
            rec["age_hours"] = round(age_h, 2)
            if age_h > 144.0:
                rec["is_stale"] = True
                rec["stale_reason"] = f"Archive latest non-null date {rec['max_obs_time']} is {age_h:.1f}h old (>144h)"
        else:
            rec["is_stale"] = True
            rec["stale_reason"] = "All archive precipitation values in window are null"

        payload_hash = open_meteo_content_sha256(payload)
        hash_key = f"{source}:{rec['max_obs_time'] or today_ist}"
        if latest_hashes.get(hash_key) == payload_hash:
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
            return rec

        envelope = {
            "run_id": run_id,
            "fetched_at_utc": now_utc.isoformat(),
            "fetched_at_ist": now_ist.isoformat(),
            "source": source,
            "note": "Stored separately from forecast; never substitutes for forecast.",
            "request_url": build_open_meteo_url(OPEN_METEO_ARCHIVE_URL, params),
            "districts_order": dists,
            "payload_sha256": payload_hash,
            "raw_response": payload,
        }
        snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"archive_{run_id}", ".json.gz")
        write_json_exclusive(snap_path, envelope, compress=True)
        latest_hashes[hash_key] = payload_hash
        rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")
        rec["new_records"] = len(dists)
        rec["status"] = "STALE" if rec["is_stale"] else "OK"
    except Exception as exc:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def collect_kseb_live(
    session: requests.Session,
    data_dir: Path,
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
    stale_hours_kseb: float = 36.0,
) -> dict[str, Any]:
    source = "kseb_live"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "snapshot_path": None,
        "error": None,
    }
    try:
        resp = http_get_with_retry(session, KSEB_LIVE_URL, timeout=(15, 30))
        payload = resp.json()
        dams = payload.get("dams") if isinstance(payload, dict) else None
        if not isinstance(dams, list) or len(dams) == 0:
            raise ValueError("Malformed KSEB live.json: missing non-empty 'dams' list")

        dam_dates: list[datetime] = []
        stale_dams: list[str] = []
        for dam in dams:
            dname = str(dam.get("name", "unknown"))
            rows = dam.get("data") or []
            parsed_rows = [parse_dmy_date(r.get("date")) for r in rows if isinstance(r, dict)]
            parsed_rows = [d for d in parsed_rows if d is not None]
            if not parsed_rows:
                stale_dams.append(f"{dname}:no_valid_date")
                continue
            d_latest = max(parsed_rows)
            dam_dates.append(d_latest)
            # KSEB observations are morning 07:00 IST readings; compare end-of-obs-day or 07:00 IST
            age_d = max(0.0, (now_ist - (d_latest + timedelta(hours=7))).total_seconds() / 3600.0)
            if age_d > stale_hours_kseb:
                stale_dams.append(f"{dname}:{d_latest.strftime('%Y-%m-%d')}({age_d:.0f}h)")

        if not dam_dates:
            raise ValueError("No parseable dam observation dates found in KSEB live.json")

        min_dt = min(dam_dates)
        max_dt = max(dam_dates)
        max_age = max(0.0, (now_ist - (max_dt + timedelta(hours=7))).total_seconds() / 3600.0)
        rec["min_obs_time"] = min_dt.strftime("%Y-%m-%d")
        rec["max_obs_time"] = max_dt.strftime("%Y-%m-%d")
        rec["age_hours"] = round(max_age, 2)
        rec["n_dams"] = len(dams)

        if max_age > stale_hours_kseb or stale_dams:
            rec["is_stale"] = True
            rec["stale_reason"] = (
                f"max_obs_age={max_age:.1f}h (limit {stale_hours_kseb}h); "
                f"stale_or_missing_dams={stale_dams[:10]}"
            )

        payload_hash = sha256_bytes(resp.content)
        if latest_hashes.get(source) == payload_hash:
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
            return rec

        envelope = {
            "run_id": run_id,
            "fetched_at_utc": now_utc.isoformat(),
            "fetched_at_ist": now_ist.isoformat(),
            "source": source,
            "source_url": KSEB_LIVE_URL,
            "feed_last_update_raw": payload.get("lastUpdate"),
            "min_obs_date": rec["min_obs_time"],
            "max_obs_date": rec["max_obs_time"],
            "stale_dams": stale_dams,
            "payload_sha256": payload_hash,
            "raw_response": payload,
        }
        snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"kseb_live_{run_id}", ".json")
        write_json_exclusive(snap_path, envelope, compress=False)
        latest_hashes[source] = payload_hash
        rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")
        rec["new_records"] = len(dams)
        rec["status"] = "STALE" if rec["is_stale"] else "OK"
    except Exception as exc:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _norm_kerala_district(raw_name: Any) -> str:
    s = str(raw_name or "").strip().title()
    return "Kasaragod" if s == "Kasargod" else s


def _parse_imd_issue_time_ist(props: dict[str, Any]) -> datetime | None:
    upd = str(props.get("updated_at") or "").strip()
    if upd:
        try:
            iso = upd[:-1] + "+00:00" if upd.endswith("Z") else upd
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(IST)
        except ValueError:
            pass
    dt_s = str(props.get("Date") or "").strip()
    utc_val = props.get("UTC")
    if dt_s:
        try:
            hr = int(utc_val) if utc_val is not None and str(utc_val).strip() != "" else 0
            hr = max(0, min(23, hr))
            dt = datetime.strptime(dt_s, "%Y-%m-%d").replace(hour=hr, tzinfo=timezone.utc)
            return dt.astimezone(IST)
        except (ValueError, TypeError):
            pass
    return None


def _imd_warning_content_sha256(features: list[dict[str, Any]]) -> str:
    norm_rows = []
    for feat in features:
        p = feat.get("properties") if isinstance(feat, dict) else {}
        if not isinstance(p, dict):
            continue
        norm_rows.append((
            _norm_kerala_district(p.get("District")),
            p.get("Date"),
            p.get("UTC"),
            p.get("Day_1"), p.get("Day_2"), p.get("Day_3"), p.get("Day_4"), p.get("Day_5"),
            p.get("Day1_Color"), p.get("Day2_Color"), p.get("Day3_Color"), p.get("Day4_Color"), p.get("Day5_Color"),
            p.get("Day1_text"), p.get("Day2_text"), p.get("Day3_text"), p.get("Day4_text"), p.get("Day5_text"),
            p.get("updated_at"),
        ))
    norm_rows.sort()
    return hashlib.sha256(json.dumps(norm_rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def collect_imd_district_warnings(
    session: requests.Session,
    data_dir: Path,
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
    stale_hours_imd: float = 30.0,
) -> dict[str, Any]:
    """Fetch IMD 5-day district warnings (raw codes/colors preserved; missing districts logged, never defaulted)."""
    source = "imd_district_warnings"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    params = {
        "service": "WFS",
        "version": "1.1.0",
        "request": "GetFeature",
        "typename": "imd:district_warnings_india",
        "outputFormat": "application/json",
        "propertyName": IMD_WFS_PROPERTIES,
        "CQL_FILTER": IMD_WFS_KERALA_CQL,
    }
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "missing_districts": list(KERALA_DISTRICTS_14),
        "snapshot_path": None,
        "error": None,
    }
    try:
        resp = http_get_with_retry(session, IMD_WFS_URL, params=params, timeout=(15, 45))
        payload = resp.json()
        features = payload.get("features") if isinstance(payload, dict) else None
        if not isinstance(features, list) or len(features) == 0:
            raise ValueError("Empty or malformed IMD WFS response: missing 'features' list")

        found_dists: set[str] = set()
        issue_times: list[datetime] = []
        raw_dates: set[str] = set()
        raw_utcs: set[Any] = set()
        incomplete_rows: list[str] = []
        for feat in features:
            p = feat.get("properties") if isinstance(feat, dict) else None
            if not isinstance(p, dict):
                continue
            d_norm = _norm_kerala_district(p.get("District"))
            if d_norm in KERALA_DISTRICTS_14:
                found_dists.add(d_norm)
            if p.get("Date"):
                raw_dates.add(str(p.get("Date")))
            if p.get("UTC") is not None:
                raw_utcs.add(p.get("UTC"))
            if not p.get("Date") or p.get("Day_1") in (None, "") or p.get("Day1_Color") in (None, ""):
                incomplete_rows.append(d_norm or "unknown")
            it = _parse_imd_issue_time_ist(p)
            if it is not None:
                issue_times.append(it)

        missing_dists = sorted(set(KERALA_DISTRICTS_14) - found_dists)
        rec["missing_districts"] = missing_dists
        rec["present_districts_count"] = len(found_dists)
        rec["imd_issue_dates"] = sorted(raw_dates)
        rec["imd_utc_codes"] = sorted(raw_utcs, key=lambda x: str(x))

        stale_reasons: list[str] = []
        if missing_dists:
            stale_reasons.append(
                f"Missing {len(missing_dists)}/14 Kerala districts ({', '.join(missing_dists)}); never filled as No Warning"
            )
        if incomplete_rows:
            stale_reasons.append(f"Null/empty Date or Day_1/Day1_Color rows: {', '.join(sorted(set(incomplete_rows)))}")

        if issue_times:
            min_it = min(issue_times)
            max_it = max(issue_times)
            age_h = max(0.0, (now_ist - max_it).total_seconds() / 3600.0)
            rec["min_obs_time"] = min_it.strftime("%Y-%m-%dT%H:%M:%S%z")
            rec["max_obs_time"] = max_it.strftime("%Y-%m-%dT%H:%M:%S%z")
            rec["age_hours"] = round(age_h, 2)
            if age_h > stale_hours_imd:
                stale_reasons.append(
                    f"Latest IMD issue time {rec['max_obs_time']} is {age_h:.1f}h old (>{stale_hours_imd:.0f}h)"
                )
        else:
            stale_reasons.append("No parseable IMD Date/UTC/updated_at issue timestamp")

        if stale_reasons:
            rec["is_stale"] = True
            rec["stale_reason"] = "; ".join(stale_reasons)

        payload_hash = _imd_warning_content_sha256(features)
        hash_key = f"{source}:{today_ist}"
        if latest_hashes.get(hash_key) == payload_hash:
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
            return rec

        envelope = {
            "run_id": run_id,
            "fetched_at_utc": now_utc.isoformat(),
            "fetched_at_ist": now_ist.isoformat(),
            "source": source,
            "note": "Raw IMD Day_1..Day_5 codes and Day1_Color..Day5_Color values preserved unmapped.",
            "request_url": build_open_meteo_url(IMD_WFS_URL, params),
            "imd_issue_dates": rec["imd_issue_dates"],
            "imd_utc_codes": rec["imd_utc_codes"],
            "min_issue_time_ist": rec["min_obs_time"],
            "max_issue_time_ist": rec["max_obs_time"],
            "present_districts_count": len(found_dists),
            "missing_districts": missing_dists,
            "incomplete_rows": sorted(set(incomplete_rows)),
            "payload_sha256": payload_hash,
            "raw_response": payload,
        }
        snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"imd_warnings_{run_id}", ".json.gz")
        write_json_exclusive(snap_path, envelope, compress=True)
        latest_hashes[hash_key] = payload_hash
        rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")
        rec["new_records"] = len(features)
        rec["status"] = "STALE" if rec["is_stale"] else "OK"
    except Exception as exc:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _is_kerala_sachet_item(item: dict[str, Any]) -> bool:
    blob = " ".join([
        str(item.get("alert_source") or ""),
        str(item.get("area_description") or ""),
        str(item.get("area_covered") or ""),
    ]).lower()
    if "kerala" in blob or "thiruvananthapuram" in blob or "lakshadweep" in blob:
        return True
    return any(d.lower() in blob for d in KERALA_DISTRICTS_14)


def _extract_cap_sent_ist(xml_bytes: bytes) -> str | None:
    try:
        root = ET.fromstring(xml_bytes)
        for el in root.iter():
            if el.tag.endswith("}sent") or el.tag == "sent":
                if el.text:
                    return el.text.strip()
    except Exception:
        pass
    return None


def collect_sachet_kerala(
    session: requests.Session,
    data_dir: Path,
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
) -> dict[str, Any]:
    """Fetch NDMA SACHET active Kerala alerts & CAP XMLs independently from IMD."""
    source = "sachet_kerala"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "snapshot_path": None,
        "cap_xml_saved": 0,
        "error": None,
    }
    sub_errors: list[str] = []
    kl_alerts: list[dict[str, Any]] = []
    all_ok = False
    rss_ids: list[str] = []
    rss_ok = False

    try:
        ra = http_get_with_retry(session, SACHET_ALL_ALERTS_URL, timeout=(15, 30))
        all_arr = ra.json()
        if not isinstance(all_arr, list):
            raise ValueError(f"Expected list from SACHET FetchAllAlertDetails, got {type(all_arr).__name__}")
        kl_alerts = [it for it in all_arr if isinstance(it, dict) and _is_kerala_sachet_item(it)]
        all_ok = True
    except Exception as exc:
        sub_errors.append(f"FetchAllAlertDetails: {type(exc).__name__}: {exc}")

    try:
        rr = http_get_with_retry(session, SACHET_KERALA_RSS_URL, timeout=(15, 30))
        if not rr.text.strip():
            raise ValueError("Empty response from SACHET rss_kerala.xml")
        rss_ids = re.findall(r"FetchXMLFile\?identifier=(\d+)", rr.text)
        rss_ok = True
    except Exception as exc:
        sub_errors.append(f"rss_kerala.xml: {type(exc).__name__}: {exc}")

    if not all_ok and not rss_ok:
        rec["status"] = "FAILED"
        rec["error"] = " | ".join(sub_errors)
        return rec

    seen_path = data_dir / "state" / "sachet_seen_ids.json"
    seen_data = load_json_dict(seen_path)
    seen_ids = set(str(x) for x in seen_data.get("seen_identifiers", []))

    candidate_ids: list[str] = []
    for it in kl_alerts:
        if it.get("identifier") is not None:
            candidate_ids.append(str(it["identifier"]).strip())
    candidate_ids.extend(rss_ids)
    unique_ids = list(dict.fromkeys(cid for cid in candidate_ids if cid))

    sent_times: list[str] = []
    saved_cap_paths: list[str] = []
    for cid in unique_ids:
        if cid in seen_ids:
            continue
        try:
            rx = http_get_with_retry(session, SACHET_CAP_XML_URL, params={"identifier": cid}, timeout=(15, 30))
            if b"<" not in rx.content or b"alert" not in rx.content.lower():
                raise ValueError(f"Unexpected CAP XML body for identifier={cid}")
            sent_txt = _extract_cap_sent_ist(rx.content)
            if sent_txt:
                sent_times.append(sent_txt)
            cap_path = unique_path(data_dir / "snapshots" / "sachet_cap" / today_ist, f"cap_{cid}", ".xml.gz")
            with open(cap_path, "xb") as raw_fh:
                with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
                    gz.write(rx.content)
            seen_ids.add(cid)
            saved_cap_paths.append(str(cap_path.relative_to(data_dir)).replace("\\", "/"))
        except Exception as exc:
            sub_errors.append(f"FetchXMLFile({cid}): {type(exc).__name__}: {exc}")

    if saved_cap_paths:
        save_json_dict(seen_path, {"seen_identifiers": sorted(seen_ids), "updated_at_utc": now_utc.isoformat()})

    saved_json = False
    if all_ok:
        alerts_hash = hashlib.sha256(
            json.dumps(
                sorted(kl_alerts, key=lambda x: str(x.get("identifier", ""))),
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        hash_key = f"{source}:{today_ist}"
        if latest_hashes.get(hash_key) != alerts_hash:
            envelope = {
                "run_id": run_id,
                "fetched_at_utc": now_utc.isoformat(),
                "fetched_at_ist": now_ist.isoformat(),
                "source": source,
                "note": "Raw active SACHET Kerala alerts preserved without severity conversion.",
                "rss_identifiers": rss_ids,
                "payload_sha256": alerts_hash,
                "raw_alerts": kl_alerts,
            }
            snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"sachet_alerts_{run_id}", ".json.gz")
            write_json_exclusive(snap_path, envelope, compress=True)
            latest_hashes[hash_key] = alerts_hash
            rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")
            saved_json = True

    if sent_times:
        rec["min_obs_time"] = min(sent_times)
        rec["max_obs_time"] = max(sent_times)
    rec["cap_xml_saved"] = len(saved_cap_paths)
    rec["cap_xml_paths"] = saved_cap_paths
    rec["new_records"] = len(saved_cap_paths) + (len(kl_alerts) if saved_json else 0)

    if sub_errors:
        rec["status"] = "FAILED"
        rec["error"] = " | ".join(sub_errors)
    elif rec["new_records"] == 0:
        rec["status"] = "UNCHANGED_SKIPPED"
    else:
        rec["status"] = "OK"
    return rec


def _fetch_nwdp_via_datastore(
    session: requests.Session,
    resource_id: str,
    now_ist: datetime,
    lookback_days: int = 14,
    max_wall_sec: float | None = None,
) -> pd.DataFrame:
    """Query CKAN datastore_search filtered to State='Kerala' over the past N days (strictly <= lookback_days)."""
    records_by_id: dict[Any, dict[str, Any]] = {}
    start_mono = time.monotonic()
    cutoff_ist = (now_ist - timedelta(days=lookback_days)).replace(hour=0, minute=0, second=0, microsecond=0)
    for d_off in range(lookback_days):
        if max_wall_sec is not None and (time.monotonic() - start_mono) > max_wall_sec:
            raise TimeoutError(f"NWDP datastore query exceeded {max_wall_sec:.1f}s wall-clock limit")
        dmy = (now_ist - timedelta(days=d_off)).strftime("%d-%m-%Y")
        offset = 0
        while True:
            if max_wall_sec is not None and (time.monotonic() - start_mono) > max_wall_sec:
                raise TimeoutError(f"NWDP datastore query exceeded {max_wall_sec:.1f}s wall-clock limit")
            resp = http_get_with_retry(
                session,
                NWDP_CKAN_DATASTORE_URL,
                params={
                    "resource_id": resource_id,
                    "filters": json.dumps({"State": "Kerala"}),
                    "q": json.dumps({"Data Acquisition Time": dmy}),
                    "limit": 2000,
                    "offset": offset,
                },
                timeout=(15, 60),
                retries=2,
                backoff_sec=1.5,
            )
            res = resp.json().get("result") or {}
            recs = res.get("records") or []
            for row in recs:
                rid_row = row.get("_id")
                clean_row = {
                    k: ("" if v is None else str(v))
                    for k, v in row.items()
                    if k not in ("_id", "rank")
                }
                records_by_id[rid_row if rid_row is not None else len(records_by_id)] = clean_row
            total = int(res.get("total") or 0)
            offset += len(recs)
            if not recs or offset >= total:
                break
    if not records_by_id:
        return pd.DataFrame()
    df_out = pd.DataFrame(list(records_by_id.values()))
    if "Data Acquisition Time" in df_out.columns:
        obs_ts = pd.to_datetime(df_out["Data Acquisition Time"], dayfirst=True, errors="coerce")
        keep = obs_ts.notna() & (obs_ts.dt.tz_localize(IST, ambiguous="NaT", nonexistent="shift_forward") >= cutoff_ist)
        df_out = df_out[keep].reset_index(drop=True)
    return df_out


def _fetch_nwdp_via_csv_stream(
    session: requests.Session,
    url: str,
    max_wall_sec: float | None = None,
) -> pd.DataFrame:
    """Stream full NWDP CSV to temp file, enforcing Content-Length and wall-clock deadline, then filter to Kerala."""
    import tempfile
    last_exc: Exception | None = None
    tmp_csv_path: Path | None = None
    start_mono = time.monotonic()
    for attempt in range(2):
        try:
            with session.get(url, headers=HEADERS, timeout=(20, 300), stream=True) as resp:
                resp.raise_for_status()
                cl_hdr = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
                expected_len = int(cl_hdr) if (cl_hdr and str(cl_hdr).isdigit()) else None
                bytes_read = 0
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tf:
                    tmp_csv_path = Path(tf.name)
                    for bchunk in resp.iter_content(chunk_size=1024 * 256):
                        if max_wall_sec is not None and (time.monotonic() - start_mono) > max_wall_sec:
                            raise TimeoutError(f"NWDP CSV download exceeded {max_wall_sec:.1f}s wall-clock limit")
                        if bchunk:
                            tf.write(bchunk)
                            bytes_read += len(bchunk)
                if expected_len is not None and bytes_read != expected_len:
                    raise IOError(f"Truncated NWDP CSV download: received {bytes_read} of {expected_len} bytes")
                if bytes_read == 0:
                    raise IOError("Empty NWDP CSV response (0 bytes)")
            break
        except TimeoutError:
            if tmp_csv_path and tmp_csv_path.exists():
                tmp_csv_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_exc = exc
            if tmp_csv_path and tmp_csv_path.exists():
                tmp_csv_path.unlink(missing_ok=True)
                tmp_csv_path = None
            if max_wall_sec is not None and (time.monotonic() - start_mono) > max_wall_sec:
                raise TimeoutError(f"NWDP CSV download exceeded {max_wall_sec:.1f}s wall-clock limit") from exc
            if attempt == 0:
                time.sleep(3.0)
    if tmp_csv_path is None:
        assert last_exc is not None
        raise last_exc

    try:
        kl_chunks = []
        for chunk in pd.read_csv(
            tmp_csv_path,
            dtype=str,
            keep_default_na=False,
            chunksize=200000,
            low_memory=False,
        ):
            if "State" not in chunk.columns or "Data Acquisition Time" not in chunk.columns or "Station" not in chunk.columns:
                raise ValueError(f"Unexpected NWDP CSV columns: {chunk.columns.tolist()[:10]}")
            m_kl = chunk["State"].str.lower().str.contains("kerala", na=False)
            if m_kl.any():
                kl_chunks.append(chunk[m_kl].copy())
    finally:
        tmp_csv_path.unlink(missing_ok=True)
    return pd.concat(kl_chunks, ignore_index=True) if kl_chunks else pd.DataFrame()


def _check_full_baseline_status(
    now_ist: datetime,
    latest_hashes: dict[str, str],
    index_path: Path,
    source: str,
) -> tuple[str, str | None]:
    """Check whether a local full NWDP baseline exists and is <=10 days old."""
    last_full_raw = latest_hashes.get(f"last_full_nwdp:{source}")
    if not index_path.exists() or not last_full_raw:
        return "MISSING_BASELINE", "NO_FULL_BASELINE: run local full NWDP sync (--only-nwdp --full-nwdp)"
    try:
        last_dt = datetime.fromisoformat(last_full_raw)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=IST)
    except ValueError:
        return "MISSING_BASELINE", "NO_FULL_BASELINE: unparseable last_full_nwdp timestamp"
    age_days = (now_ist - last_dt).total_seconds() / 86400.0
    if age_days > 10.0:
        return (
            "OVERDUE",
            f"FULL_SYNC_OVERDUE: last full sync {last_dt.strftime('%Y-%m-%d')} is {age_days:.1f}d old (>10d); run local --only-nwdp --full-nwdp",
        )
    return "OK", None


def collect_nwdp_source(
    session: requests.Session,
    data_dir: Path,
    src_cfg: dict[str, Any],
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
    full_nwdp: bool = False,
    max_wall_sec: float | None = None,
) -> dict[str, Any]:
    """Collect NWDP CWC river records:
    - full_nwdp=False (default / GitHub Actions): strictly 14-day datastore lookback, NEVER falls back to full CSV.
      Logs clearly if no local full baseline exists or last full sync is >10 days old.
    - full_nwdp=True (local PC weekly): streams full CSV and compares by (Station, Data Acquisition Time).
    """
    source = src_cfg["key"]
    stale_hours = float(src_cfg["stale_hours"])
    url = src_cfg["url"]
    resource_id = src_cfg.get("resource_id")
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    is_full_sync = bool(full_nwdp)
    index_path = data_dir / "state" / f"nwdp_index_{source}.tsv.gz"
    base_status, base_warn = ("OK", None) if is_full_sync else _check_full_baseline_status(now_ist, latest_hashes, index_path, source)

    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "sync_mode": "full_csv" if is_full_sync else "daily_14d",
        "baseline_status": base_status,
        "baseline_warning": base_warn,
        "status": "FAILED",
        "new_records": 0,
        "revised_records": 0,
        "kerala_total_rows": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": bool(base_warn),
        "stale_reason": base_warn,
        "snapshot_path": None,
        "error": None,
    }
    try:
        head_sig = None
        try:
            hr = session.head(url, headers=HEADERS, timeout=(10, 20), allow_redirects=True)
            if hr.status_code == 200 and getattr(hr, "headers", None):
                etag = str(hr.headers.get("ETag", "")).strip()
                lmod = str(hr.headers.get("Last-Modified", "")).strip()
                clen = str(hr.headers.get("Content-Length", "")).strip()
                if etag or (lmod and clen):
                    head_sig = f"{etag}|{lmod}|{clen}"
        except Exception:
            head_sig = None

        head_key = f"last_full_head:{source}" if is_full_sync else f"head:{source}"
        if head_sig and latest_hashes.get(head_key) == head_sig and index_path.exists():
            prev_obs_raw = latest_hashes.get(f"obs:{source}")
            stale_reasons = [base_warn] if base_warn else []
            if prev_obs_raw:
                prev_obs = json.loads(prev_obs_raw)
                rec["min_obs_time"] = prev_obs.get("min_obs_time")
                rec["max_obs_time"] = prev_obs.get("max_obs_time")
                rec["kerala_total_rows"] = prev_obs.get("kerala_total_rows", 0)
                if rec["max_obs_time"]:
                    max_dt = datetime.fromisoformat(rec["max_obs_time"]).replace(tzinfo=IST)
                    age_h = max(0.0, (now_ist - max_dt).total_seconds() / 3600.0)
                    rec["age_hours"] = round(age_h, 2)
                    if age_h > stale_hours:
                        stale_reasons.append(f"Latest Kerala obs {rec['max_obs_time']} is {age_h:.1f}h old (>{stale_hours:.0f}h)")
            if is_full_sync:
                latest_hashes[f"last_full_nwdp:{source}"] = now_ist.isoformat()
            rec["is_stale"] = len(stale_reasons) > 0
            rec["stale_reason"] = "; ".join(stale_reasons) if stale_reasons else None
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
            return rec

        if is_full_sync:
            df_kl = _fetch_nwdp_via_csv_stream(session, url, max_wall_sec=max_wall_sec)
        else:
            if not resource_id:
                raise ValueError(f"No CKAN resource_id configured for daily_14d source {source}")
            # Strictly filtered 14-day datastore query; never falls back to full CSV download
            df_kl = _fetch_nwdp_via_datastore(
                session, resource_id, now_ist, lookback_days=14, max_wall_sec=max_wall_sec
            )

        stale_reasons = [base_warn] if base_warn else []
        if len(df_kl) == 0:
            rec["kerala_total_rows"] = 0
            stale_reasons.append(
                "Zero Kerala rows in 14-day datastore window (full CSV download disabled in daily_14d mode)"
                if not is_full_sync else f"Zero Kerala rows found in {source}"
            )
            rec["is_stale"] = True
            rec["stale_reason"] = "; ".join(stale_reasons)
            rec["status"] = "STALE"
            return rec

        rec["kerala_total_rows"] = len(df_kl)
        val_col = src_cfg.get("val_col") if src_cfg.get("val_col") in df_kl.columns else df_kl.columns[-1]

        obs_dt = pd.to_datetime(df_kl["Data Acquisition Time"], dayfirst=True, errors="coerce")
        obs_iso = obs_dt.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")
        df_kl["_collector_fetched_at_utc"] = now_utc.isoformat()
        df_kl["_obs_time_iso"] = obs_iso

        valid_obs = obs_dt[df_kl[val_col].astype(str).str.strip() != ""]
        if valid_obs.notna().any():
            min_dt = valid_obs.min().to_pydatetime().replace(tzinfo=IST)
            max_dt = valid_obs.max().to_pydatetime().replace(tzinfo=IST)
            age_h = max(0.0, (now_ist - max_dt).total_seconds() / 3600.0)
            rec["min_obs_time"] = min_dt.strftime("%Y-%m-%dT%H:%M:%S")
            rec["max_obs_time"] = max_dt.strftime("%Y-%m-%dT%H:%M:%S")
            rec["age_hours"] = round(age_h, 2)
            if age_h > stale_hours:
                stale_reasons.append(f"Latest Kerala obs {rec['max_obs_time']} is {age_h:.1f}h old (>{stale_hours:.0f}h)")
        else:
            stale_reasons.append(f"No rows with populated {val_col!r} in {source}")

        rec["is_stale"] = len(stale_reasons) > 0
        rec["stale_reason"] = "; ".join(stale_reasons) if stale_reasons else None

        st_time_index = load_station_time_index(index_path)

        keep_mask = []
        change_types = []
        n_new = 0
        n_rev = 0
        pending_updates: dict[tuple[str, str], str] = {}
        for st_raw, tm_raw, val_raw in zip(df_kl["Station"], df_kl["Data Acquisition Time"], df_kl[val_col]):
            key = (str(st_raw).strip(), str(tm_raw).strip())
            v_str = str(val_raw)
            cur_known = pending_updates.get(key, st_time_index.get(key))
            if cur_known is None:
                keep_mask.append(True)
                change_types.append("new")
                pending_updates[key] = v_str
                n_new += 1
            elif cur_known != v_str:
                keep_mask.append(True)
                change_types.append("revision")
                pending_updates[key] = v_str
                n_rev += 1
            else:
                keep_mask.append(False)

        df_delta = df_kl[keep_mask].copy()
        if len(df_delta) > 0:
            df_delta["_collector_change_type"] = change_types
            snap_path = unique_path(data_dir / "snapshots" / "nwdp_river" / source / today_ist, f"{source}_{run_id}", ".csv.gz")
            csv_bytes = df_delta.to_csv(index=False).encode("utf-8")
            with open(snap_path, "xb") as raw_fh:
                with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
                    gz.write(csv_bytes)

            st_time_index.update(pending_updates)
            write_station_time_index(index_path, st_time_index)
            rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")

        if head_sig:
            latest_hashes[f"head:{source}"] = head_sig
            if is_full_sync:
                latest_hashes[f"last_full_head:{source}"] = head_sig
        else:
            latest_hashes.pop(f"head:{source}", None)
            if is_full_sync:
                latest_hashes.pop(f"last_full_head:{source}", None)

        if is_full_sync:
            latest_hashes[f"last_full_nwdp:{source}"] = now_ist.isoformat()
        latest_hashes[f"obs:{source}"] = json.dumps({
            "min_obs_time": rec["min_obs_time"],
            "max_obs_time": rec["max_obs_time"],
            "kerala_total_rows": rec["kerala_total_rows"],
        })

        rec["new_records"] = len(df_delta)
        rec["revised_records"] = n_rev
        if len(df_delta) == 0:
            rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
        else:
            rec["status"] = "STALE" if rec["is_stale"] else "OK"
    except Exception as exc:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _ffs_parse_ist(raw_ts: Any) -> datetime | None:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        else:
            dt = dt.astimezone(IST)
        return dt
    except ValueError:
        return None


def _ffs_is_valid_numeric(raw_val: Any) -> bool:
    """Return True only if raw_val is a finite non-sentinel reading (excludes None/-9990)."""
    if raw_val is None:
        return False
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return False
    if v != v or abs(v) == float("inf"):
        return False
    return v > -900.0


def _ffs_compute_since_ist(last_obs_iso: str | None, now_ist: datetime) -> datetime:
    """Compute bounded incremental lookback window: >=now-14d and <=now-72h (with 24h overlap)."""
    default_since = now_ist - timedelta(hours=72)
    floor_since = now_ist - timedelta(days=14)
    if not last_obs_iso:
        return default_since
    last_dt = _ffs_parse_ist(last_obs_iso)
    if last_dt is None:
        return default_since
    overlap_dt = min(last_dt - timedelta(hours=24), default_since)
    return max(overlap_dt, floor_since)


def collect_cwc_ffs_periyar_pamba(
    session: requests.Session,
    data_dir: Path,
    now_utc: datetime,
    run_id: str,
    latest_hashes: dict[str, str],
    stale_hours_ffs: float = 6.0,
) -> dict[str, Any]:
    """Collect near-live CWC Flood Forecasting (ffs.india-water.gov.in) hourly water levels
    (HHS only for river gauges; HHS/FIN/FOU/STR for Periyar reservoirs) for Periyar & Pamba.

    Raw values and sentinels (e.g. -9990) are preserved verbatim; missing dataValue becomes "".
    Per-station errors and lags are tracked explicitly so stale/offline gauges never look normal.
    """
    source = "cwc_ffs_periyar_pamba"
    now_ist = now_utc.astimezone(IST)
    today_ist = now_ist.strftime("%Y-%m-%d")
    index_path = data_dir / "state" / "ffs_index_periyar_pamba.tsv.gz"
    rec: dict[str, Any] = {
        "run_id": run_id,
        "fetched_at_utc": now_utc.isoformat(),
        "fetched_at_ist": now_ist.isoformat(),
        "source": source,
        "status": "FAILED",
        "new_records": 0,
        "revised_records": 0,
        "stations_expected": len(CWC_FFS_PERIYAR_PAMBA_STATIONS),
        "stations_succeeded": 0,
        "min_obs_time": None,
        "max_obs_time": None,
        "age_hours": None,
        "is_stale": False,
        "stale_reason": None,
        "stale_stations": [],
        "station_errors": {},
        "per_station_latest": {},
        "snapshot_path": None,
        "error": None,
    }

    ffs_index = load_station_time_index(index_path)
    pending_updates: dict[tuple[str, str], str] = {}
    delta_rows: list[dict[str, Any]] = []
    n_new = 0
    n_rev = 0
    river_latest_dts: list[datetime] = []
    all_latest_dts: list[datetime] = []
    stale_stations: list[str] = []
    station_errors: dict[str, str] = {}
    per_station_latest: dict[str, dict[str, Any]] = {}

    for st_cfg in CWC_FFS_PERIYAR_PAMBA_STATIONS:
        st_code = st_cfg["code"]
        st_name = st_cfg["name"]
        st_basin = st_cfg["basin"]
        st_kind = st_cfg["kind"]
        allowed_dtypes = set(st_cfg["datatypes"])
        wm_key = f"ffs_last_obs:{st_code}"
        since_dt = _ffs_compute_since_ist(latest_hashes.get(wm_key), now_ist)
        spec = {
            "where": {
                "expression": {
                    "valueIsRelationField": False,
                    "fieldName": "id.stationCode",
                    "operator": "eq",
                    "value": st_code,
                }
            },
            "and": {
                "expression": {
                    "valueIsRelationField": False,
                    "fieldName": "id.dataTime",
                    "operator": "gt",
                    "value": since_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            },
        }
        try:
            resp = http_get_with_retry(
                session,
                CWC_FFS_DATA_URL,
                params={"specification": json.dumps(spec, separators=(",", ":"))},
                timeout=(15, 45),
                retries=2,
                backoff_sec=1.5,
                headers=CWC_FFS_HEADERS,
            )
            arr = resp.json()
            if not isinstance(arr, list):
                raise ValueError(f"Expected list from CWC FFS for {st_code}, got {type(arr).__name__}")
        except Exception as exc:
            station_errors[st_code] = f"{type(exc).__name__}: {exc}"
            if st_kind == "river":
                stale_stations.append(f"{st_code}({st_name}):fetch_error")
            continue

        rec["stations_succeeded"] += 1
        hhs_times: list[datetime] = []

        for item in arr:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id") if isinstance(item.get("id"), dict) else {}
            dtype_code = str(item_id.get("datatypeCode") or "").strip().upper()
            if dtype_code not in allowed_dtypes:
                continue
            dt_obj = _ffs_parse_ist(item_id.get("dataTime"))
            if dt_obj is None:
                continue
            obs_iso = dt_obj.strftime("%Y-%m-%dT%H:%M:%S")
            raw_val = item.get("dataValue")
            val_str = "" if raw_val is None else str(raw_val)

            if dtype_code == "HHS" and _ffs_is_valid_numeric(raw_val):
                hhs_times.append(dt_obj)

            idx_key = (f"{st_code}|{dtype_code}", obs_iso)
            cur_known = pending_updates.get(idx_key, ffs_index.get(idx_key))
            if cur_known is None:
                change_type = "new"
                n_new += 1
            elif cur_known != val_str:
                change_type = "revision"
                n_rev += 1
            else:
                continue

            pending_updates[idx_key] = val_str
            delta_rows.append({
                "station_code": st_code,
                "station_name": st_name,
                "basin": st_basin,
                "kind": st_kind,
                "datatype_code": dtype_code,
                "data_time_ist": str(item_id.get("dataTime") or obs_iso),
                "value_raw": val_str,
                "unit_note": CWC_FFS_UNIT_NOTES.get(dtype_code, ""),
                "_obs_time_iso": obs_iso,
                "_collector_fetched_at_utc": now_utc.isoformat(),
                "_collector_change_type": change_type,
            })

        st_latest_dt = max(hhs_times) if hhs_times else _ffs_parse_ist(latest_hashes.get(wm_key))
        if st_latest_dt is not None:
            latest_iso = st_latest_dt.strftime("%Y-%m-%dT%H:%M:%S")
            latest_hashes[wm_key] = latest_iso
            age_h = max(0.0, (now_ist - st_latest_dt).total_seconds() / 3600.0)
            st_stale = age_h > stale_hours_ffs
            all_latest_dts.append(st_latest_dt)
            if st_kind == "river":
                river_latest_dts.append(st_latest_dt)
                if st_stale:
                    stale_stations.append(f"{st_code}({st_name}):{latest_iso}({age_h:.1f}h)")
            per_station_latest[st_code] = {
                "name": st_name,
                "kind": st_kind,
                "latest_hhs_ist": latest_iso,
                "age_hours": round(age_h, 2),
                "is_stale": st_stale,
            }
        else:
            if st_kind == "river":
                stale_stations.append(f"{st_code}({st_name}):no_hhs_obs")
            per_station_latest[st_code] = {
                "name": st_name,
                "kind": st_kind,
                "latest_hhs_ist": None,
                "age_hours": None,
                "is_stale": True,
            }

    if delta_rows:
        df_delta = pd.DataFrame(delta_rows)
        snap_path = unique_path(data_dir / "snapshots" / source / today_ist, f"{source}_{run_id}", ".csv.gz")
        csv_bytes = df_delta.to_csv(index=False).encode("utf-8")
        with open(snap_path, "xb") as raw_fh:
            with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
                gz.write(csv_bytes)
        ffs_index.update(pending_updates)
        write_station_time_index(index_path, ffs_index)
        rec["snapshot_path"] = str(snap_path.relative_to(data_dir)).replace("\\", "/")

    ref_dts = river_latest_dts or all_latest_dts
    if ref_dts:
        min_dt = min(ref_dts)
        max_dt = max(ref_dts)
        worst_age = max(0.0, (now_ist - min_dt).total_seconds() / 3600.0)
        rec["min_obs_time"] = min_dt.strftime("%Y-%m-%dT%H:%M:%S")
        rec["max_obs_time"] = max_dt.strftime("%Y-%m-%dT%H:%M:%S")
        rec["age_hours"] = round(worst_age, 2)

    rec["new_records"] = len(delta_rows)
    rec["revised_records"] = n_rev
    rec["stale_stations"] = stale_stations
    rec["station_errors"] = station_errors
    rec["per_station_latest"] = per_station_latest

    if stale_stations:
        rec["is_stale"] = True
        rec["stale_reason"] = (
            f"{len(stale_stations)} river gauge(s) stale/missing (limit {stale_hours_ffs:.1f}h): "
            f"{'; '.join(stale_stations[:6])}"
        )

    if station_errors:
        rec["status"] = "FAILED"
        rec["error"] = "; ".join(f"{k}: {v}" for k, v in sorted(station_errors.items()))
    elif len(delta_rows) == 0:
        rec["status"] = "STALE_UNCHANGED" if rec["is_stale"] else "UNCHANGED_SKIPPED"
    else:
        rec["status"] = "STALE" if rec["is_stale"] else "OK"
    return rec


def run_collection(
    data_dir: Path,
    centroids_path: Path = DEFAULT_CENTROIDS,
    include_archive: bool = True,
    skip_nwdp: bool = False,
    only_nwdp: bool = False,
    only_warnings: bool = False,
    include_warnings: bool = False,
    only_ffs: bool = False,
    include_ffs: bool = False,
    stale_hours_kseb: float = 36.0,
    stale_hours_imd: float = 30.0,
    stale_hours_ffs: float = 6.0,
    now_utc: datetime | None = None,
    full_nwdp: bool = False,
    nwdp_budget_sec: float | None = 1200.0,
    nwdp_source_timeout_sec: float | None = 480.0,
) -> tuple[list[dict[str, Any]], int]:
    """Run collection steps incrementally, persisting logs and hashes after every completed source."""
    if skip_nwdp and only_nwdp:
        raise ValueError("Cannot specify both skip_nwdp=True and only_nwdp=True")
    if only_warnings and only_nwdp:
        raise ValueError("Cannot specify both only_warnings=True and only_nwdp=True")
    if only_ffs and (only_nwdp or only_warnings):
        raise ValueError("Cannot combine only_ffs=True with only_nwdp=True or only_warnings=True")

    now_utc = now_utc or datetime.now(timezone.utc)
    run_id = now_utc.strftime("%Y%m%dT%H%M%SZ")

    hashes_path = data_dir / "state" / "latest_payload_hashes.json"
    latest_hashes = load_json_dict(hashes_path)
    log_path = data_dir / "logs" / "collection_runs.jsonl"

    results: list[dict[str, Any]] = []
    with requests.Session() as session:
        if not only_nwdp and not only_warnings and not only_ffs:
            centroids = json.loads(centroids_path.read_text(encoding="utf-8"))
            rec_fc = collect_open_meteo_forecast(session, data_dir, centroids, now_utc, run_id, latest_hashes)
            append_log_record(log_path, rec_fc)
            save_json_dict(hashes_path, latest_hashes)
            results.append(rec_fc)

            if include_archive:
                rec_ar = collect_open_meteo_archive(session, data_dir, centroids, now_utc, run_id, latest_hashes)
                append_log_record(log_path, rec_ar)
                save_json_dict(hashes_path, latest_hashes)
                results.append(rec_ar)

            rec_dm = collect_kseb_live(session, data_dir, now_utc, run_id, latest_hashes, stale_hours_kseb=stale_hours_kseb)
            append_log_record(log_path, rec_dm)
            save_json_dict(hashes_path, latest_hashes)
            results.append(rec_dm)

        if only_warnings or include_warnings:
            rec_imd = collect_imd_district_warnings(
                session, data_dir, now_utc, run_id, latest_hashes, stale_hours_imd=stale_hours_imd,
            )
            append_log_record(log_path, rec_imd)
            save_json_dict(hashes_path, latest_hashes)
            results.append(rec_imd)

            rec_sach = collect_sachet_kerala(session, data_dir, now_utc, run_id, latest_hashes)
            append_log_record(log_path, rec_sach)
            save_json_dict(hashes_path, latest_hashes)
            results.append(rec_sach)

        if only_ffs or include_ffs:
            rec_ffs = collect_cwc_ffs_periyar_pamba(
                session, data_dir, now_utc, run_id, latest_hashes, stale_hours_ffs=stale_hours_ffs,
            )
            append_log_record(log_path, rec_ffs)
            save_json_dict(hashes_path, latest_hashes)
            results.append(rec_ffs)

        if not skip_nwdp and not only_warnings and not only_ffs:
            nwdp_start = time.monotonic()
            for src_cfg in NWDP_CWC_SOURCES:
                if nwdp_budget_sec is not None:
                    rem = nwdp_budget_sec - (time.monotonic() - nwdp_start)
                    if rem <= 0:
                        rec_to = {
                            "run_id": run_id,
                            "fetched_at_utc": now_utc.isoformat(),
                            "fetched_at_ist": now_utc.astimezone(IST).isoformat(),
                            "source": src_cfg["key"],
                            "sync_mode": "full_csv" if full_nwdp else "daily_14d",
                            "status": "FAILED",
                            "new_records": 0,
                            "revised_records": 0,
                            "kerala_total_rows": 0,
                            "min_obs_time": None,
                            "max_obs_time": None,
                            "age_hours": None,
                            "is_stale": False,
                            "stale_reason": None,
                            "snapshot_path": None,
                            "error": f"TimeoutError: NWDP step budget ({nwdp_budget_sec:.0f}s) exhausted before starting source",
                        }
                        append_log_record(log_path, rec_to)
                        results.append(rec_to)
                        continue
                    src_cap = min(rem, nwdp_source_timeout_sec) if nwdp_source_timeout_sec is not None else rem
                else:
                    src_cap = nwdp_source_timeout_sec

                rec_nv = collect_nwdp_source(
                    session, data_dir, src_cfg, now_utc, run_id, latest_hashes,
                    full_nwdp=full_nwdp, max_wall_sec=src_cap,
                )
                append_log_record(log_path, rec_nv)
                if rec_nv["status"] != "FAILED":
                    save_json_dict(hashes_path, latest_hashes)
                results.append(rec_nv)

    any_failed = any(r["status"] == "FAILED" for r in results)
    return results, (1 if any_failed else 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily flood & hydro-met snapshot collector for 2027 evaluation.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Target directory for immutable snapshots & logs.")
    parser.add_argument("--centroids", type=Path, default=DEFAULT_CENTROIDS, help="Path to district centroids JSON.")
    parser.add_argument("--no-archive", action="store_true", help="Skip separate Open-Meteo archive fetch.")
    parser.add_argument("--skip-nwdp", action="store_true", help="Collect fast feeds only (Open-Meteo Forecast/Archive + KSEB).")
    parser.add_argument("--only-nwdp", action="store_true", help="Collect NWDP CWC river feeds only.")
    parser.add_argument("--only-warnings", action="store_true", help="Collect only IMD district warnings and SACHET Kerala CAP alerts.")
    parser.add_argument("--include-warnings", action="store_true", help="Also collect IMD warnings & SACHET CAP alerts alongside daily fast feeds.")
    parser.add_argument("--only-ffs", action="store_true", help="Collect only CWC FFS near-live Periyar/Pamba hourly readings.")
    parser.add_argument("--include-ffs", action="store_true", help="Also collect CWC FFS near-live Periyar/Pamba hourly readings.")
    parser.add_argument("--full-nwdp", action="store_true", help="Force full NWDP CSV download instead of 14-day datastore lookback.")
    parser.add_argument("--nwdp-budget-sec", type=float, default=1200.0, help="Overall NWDP time budget in seconds (<= step timeout).")
    parser.add_argument("--nwdp-source-timeout-sec", type=float, default=480.0, help="Per-source NWDP wall-clock download limit in seconds.")
    parser.add_argument("--stale-hours-kseb", type=float, default=36.0, help="Staleness cutoff for KSEB dam readings.")
    parser.add_argument("--stale-hours-imd", type=float, default=30.0, help="Staleness cutoff for IMD warning issue time.")
    parser.add_argument("--stale-hours-ffs", type=float, default=6.0, help="Staleness cutoff for CWC FFS river readings.")
    args = parser.parse_args()

    if args.skip_nwdp and args.only_nwdp:
        parser.error("--skip-nwdp and --only-nwdp cannot be used together.")
    if args.only_warnings and args.only_nwdp:
        parser.error("--only-warnings and --only-nwdp cannot be used together.")
    if args.only_ffs and (args.only_nwdp or args.only_warnings):
        parser.error("--only-ffs cannot be combined with --only-nwdp or --only-warnings.")

    results, rc = run_collection(
        data_dir=args.data_dir,
        centroids_path=args.centroids,
        include_archive=not args.no_archive,
        skip_nwdp=args.skip_nwdp,
        only_nwdp=args.only_nwdp,
        only_warnings=args.only_warnings,
        include_warnings=args.include_warnings,
        only_ffs=args.only_ffs,
        include_ffs=args.include_ffs,
        stale_hours_kseb=args.stale_hours_kseb,
        stale_hours_imd=args.stale_hours_imd,
        stale_hours_ffs=args.stale_hours_ffs,
        full_nwdp=args.full_nwdp,
        nwdp_budget_sec=args.nwdp_budget_sec,
        nwdp_source_timeout_sec=args.nwdp_source_timeout_sec,
    )
    for r in results:
        print(
            f"[{r['status']}] {r['source']} | mode={r.get('sync_mode', '-')} | new={r['new_records']} | "
            f"rev={r.get('revised_records', 0)} | obs={r['min_obs_time']}..{r['max_obs_time']} | "
            f"age_h={r['age_hours']} | stale={r['stale_reason']} | err={r['error']}",
            flush=True,
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
