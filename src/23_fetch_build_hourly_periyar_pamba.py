"""
23_fetch_build_hourly_periyar_pamba.py
--------------------------------------
Builds the hourly 6h / 24h / 48h gauge-level dataset for Kerala's Periyar & Pamba basins
across 2018-01-01 .. 2026-12-26 on a 4x-daily 6h grid (02:00, 08:00, 14:00, 20:00 IST):

1. Open-Meteo ERA5 Historical Hourly Precipitation (Asia/Kolkata) at all 9 river gauges
   + Idukki & Idamalayar reservoir coordinates.
2. Clean CWC hourly water levels (HHS, meter) for the 9 gauges:
   - Applies Stage 3 explicit pre-2026 datum offsets (MADAMON +90m, MANIKAL +75m, PULLAKKAYAR +93.465m)
   - Enforces physical bounds around <=2021 station median ([tr_med - 6.0, tr_med + 18.0]) to drop
     decimal/missing-digit typos (VANDIPERIYAR 91.21, MADAMON 9652, MANIKAL 753.545, PULLAKKAYAR 9433)
   - Applies dry-season isolated jump guard (>+5.5m above median when rain_7d < 20mm)
   - Preserves hourly values natively (no HQ0 required, matching live CWC FFS availability!).
3. Strict causal features (<= t) including gauge HHS level, 6h/12h/24h/48h rate of change,
   obs_age_hours, upstream river gauge state, lagged KSEB daily inflow/outflow/storage, and
   1h..30d hourly rain accumulations.
4. Surge definition (hourly): rwl_z(tau) >= 2.5 AND rain_7d(tau) >= 50 mm, evaluated over
   future windows (t, t+6h], (t, t+24h], (t, t+48h] with strict split-boundary masking.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np
import pandas as pd
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
STAGE3_DIR = os.path.join(DATA, "stage3_2026")
KSEB_DIR = os.path.join(STAGE3_DIR, "kseb")
OUT_DIR = os.path.join(DATA, "hourly_periyar_pamba")
os.makedirs(OUT_DIR, exist_ok=True)

OM_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TRAIN_BASELINE_END = "2021-12-31 23:59:59"

GAUGES = [
    {
        "station_code": "012-SWRDKOCHI", "station": "NEELEESWARAM", "basin": "Periyar",
        "district": "Ernakulam", "lat": 10.183611, "lon": 76.495556,
        "upstream_station": "VANDIPERIYAR", "kseb_dams": ["Idukki", "Idamalayar"],
        "warning_m": 9.0, "danger_m": 10.0, "hfl_m": 12.4,
    },
    {
        "station_code": "016-SWRDKOCHI", "station": "VANDIPERIYAR", "basin": "Periyar",
        "district": "Idukki", "lat": 9.573333, "lon": 77.090556,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 794.2, "danger_m": 795.2, "hfl_m": 797.13,
    },
    {
        "station_code": "011-SWRDKOCHI", "station": "ARANGALI", "basin": "Chalakudy/Periyar",
        "district": "Thrissur", "lat": 10.286111, "lon": 76.322222,
        "upstream_station": None, "kseb_dams": ["Sholayar", "Poringalkuthu"],
        "warning_m": 7.1, "danger_m": 8.1, "hfl_m": 10.58,
    },
    {
        "station_code": "018-SWRDKOCHI", "station": "MALAKKARA", "basin": "Pamba",
        "district": "Pathanamthitta", "lat": 9.329167, "lon": 76.663889,
        "upstream_station": "MADAMON", "kseb_dams": ["Pamba", "Anathode", "Moozhiyar"],
        "warning_m": 6.0, "danger_m": 7.0, "hfl_m": 9.58,
    },
    {
        "station_code": "038-SWRDKOCHI", "station": "MADAMON", "basin": "Pamba",
        "district": "Pathanamthitta", "lat": 9.363889, "lon": 76.837778,
        "upstream_station": None, "kseb_dams": ["Pamba", "Anathode", "Moozhiyar"],
        "warning_m": 100.0, "danger_m": 101.0, "hfl_m": 111.0,
    },
    {
        "station_code": "032-SWRDKOCHI", "station": "MANIKAL", "basin": "Pamba",
        "district": "Kottayam", "lat": 9.531111, "lon": 76.912222,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 77.4, "danger_m": 78.4, "hfl_m": None,
    },
    {
        "station_code": "017-SWRDKOCHI", "station": "KALLOOPPARA", "basin": "Manimala/Pamba",
        "district": "Pathanamthitta", "lat": 9.403611, "lon": 76.650278,
        "upstream_station": "PULLAKKAYAR", "kseb_dams": [],
        "warning_m": 5.0, "danger_m": 6.0, "hfl_m": 9.64,
    },
    {
        "station_code": "020-SWRDKOCHI", "station": "THUMPAMON", "basin": "Achankovil/Pamba",
        "district": "Pathanamthitta", "lat": 9.227778, "lon": 76.700000,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 9.0, "danger_m": 10.0, "hfl_m": 13.735,
    },
    {
        "station_code": "035-SWRDKOCHI", "station": "PULLAKKAYAR", "basin": "Manimala/Pamba",
        "district": "Kottayam", "lat": 9.574444, "lon": 76.886111,
        "upstream_station": None, "kseb_dams": [],
        "warning_m": 96.2, "danger_m": 97.2, "hfl_m": None,
    },
]

# Pre-2026 documented datum fixes for the 9 gauges (identical to Stage 3)
DATUM_FIXES = [
    ("MANIKAL",     "lt", 30.0, +75.00),
    ("PULLAKKAYAR", "lt", 20.0, +93.465),
    ("MADAMON",     "lt", 25.0, +90.00),
]


def fetch_hourly_rain_2018_2026() -> pd.DataFrame:
    out_p = os.path.join(OUT_DIR, "om_hourly_2018_2026.parquet")
    if os.path.exists(out_p):
        df = pd.read_parquet(out_p)
        if len(df) > 600000:
            print(f"Using cached hourly Open-Meteo precipitation: {out_p} ({df.shape})", flush=True)
            return df

    print("Fetching hourly Open-Meteo ERA5 precipitation (2018-01-01 .. 2026-12-26) for 9 gauges...", flush=True)
    lats = ",".join(str(g["lat"]) for g in GAUGES)
    lons = ",".join(str(g["lon"]) for g in GAUGES)
    chunks = []
    for s_dt, e_dt in [("2018-01-01", "2020-12-31"), ("2021-01-01", "2023-12-31"), ("2024-01-01", "2026-12-26")]:
        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": s_dt,
            "end_date": e_dt,
            "hourly": "precipitation",
            "timezone": "Asia/Kolkata",
        }
        for attempt in range(4):
            r = requests.get(OM_ARCHIVE_URL, params=params, timeout=(15, 120))
            if r.status_code == 200:
                arr = r.json()
                for g, loc_obj in zip(GAUGES, arr):
                    h = loc_obj["hourly"]
                    chunks.append(pd.DataFrame({
                        "station": g["station"],
                        "dt": pd.to_datetime(h["time"]),
                        "precip_mm": np.nan_to_num(pd.to_numeric(h["precipitation"], errors="coerce"), nan=0.0),
                    }))
                print(f"  Fetched batch {s_dt}..{e_dt}", flush=True)
                break
            time.sleep(2.0 * (attempt + 1))
        else:
            r.raise_for_status()

    df = pd.concat(chunks, ignore_index=True).drop_duplicates(["station", "dt"]).sort_values(["station", "dt"]).reset_index(drop=True)
    df.to_parquet(out_p, index=False)
    print(f"Saved hourly Open-Meteo: {out_p} ({df.shape})", flush=True)
    return df


def load_kseb_daily() -> dict[str, pd.DataFrame]:
    """Load KSEB dam records with decimal/scale cleaning matching Stage 3."""
    dam_map = {}
    target_dams = ["Idukki", "Idamalayar", "Sholayar", "Poringalkuthu", "Pamba", "Anathode", "Moozhiyar"]
    for dname in target_dams:
        fp = os.path.join(KSEB_DIR, f"{dname}.json")
        if not os.path.exists(fp):
            continue
        with open(fp, encoding="utf-8") as f:
            raw = json.load(f)
        frl = float(raw["fullReservoirLevel"]) if raw.get("fullReservoirLevel") else np.nan
        max_st = float(raw["maxStorage"]) if raw.get("maxStorage") else np.nan
        rows = []
        for entry in raw.get("data", []):
            dt = pd.to_datetime(entry.get("date"), format="%d.%m.%Y", errors="coerce")
            if pd.isna(dt):
                continue
            wl = pd.to_numeric(entry.get("waterLevel"), errors="coerce")
            sp = pd.to_numeric(entry.get("spillwayRelease"), errors="coerce")
            inflow = pd.to_numeric(entry.get("inflow"), errors="coerce")
            outflow = pd.to_numeric(entry.get("totalOutflow"), errors="coerce")
            st_mcm = pd.to_numeric(entry.get("storage"), errors="coerce")
            # Keep Stage 3 missingness invariant: NaN stays NaN
            if pd.notna(wl) and pd.notna(frl) and abs(wl - frl) > 250:
                wl = np.nan
            pct = (st_mcm / max_st * 100.0) if (pd.notna(st_mcm) and pd.notna(max_st) and max_st > 0) else np.nan
            hr = (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan
            rows.append({
                "date_dt": dt.normalize(),
                "storage_pct": pct,
                "headroom_m": hr,
                "spillway": sp,
                "inflow": inflow,
                "outflow": outflow,
            })
        ddf = pd.DataFrame(rows).drop_duplicates("date_dt").sort_values("date_dt").reset_index(drop=True)
        dam_map[dname] = ddf
    return dam_map


def clean_hourly_cwc(om_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    st_names = {g["station"] for g in GAUGES}
    files = [
        os.path.join(DATA, "rwl_manual_hr_cwc_031_1991_2020.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_031_2021_2025.csv"),
        os.path.join(STAGE3_DIR, "rwl_manual_hr_cwc_031_2026_2030.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_015_1991_2020.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_015_2021_2025.csv"),
        os.path.join(STAGE3_DIR, "rwl_manual_hr_cwc_015_2026_2030.csv"),
    ]
    parts = []
    for fpath in files:
        if not os.path.exists(fpath):
            continue
        for ch in pd.read_csv(
            fpath,
            usecols=["Station", "Data Acquisition Time", "River Water Level Manual Hourly (meter)"],
            chunksize=200000,
            low_memory=False,
        ):
            ch["station"] = ch["Station"].astype(str).str.strip().str.upper()
            sub = ch[ch["station"].isin(st_names)].copy()
            if len(sub):
                parts.append(sub[["station", "Data Acquisition Time", "River Water Level Manual Hourly (meter)"]])

    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["Data Acquisition Time"], dayfirst=True, errors="coerce")
    raw["rwl"] = pd.to_numeric(raw["River Water Level Manual Hourly (meter)"], errors="coerce")
    raw = raw.dropna(subset=["dt", "rwl"])
    raw = raw[(raw["dt"] >= "2018-01-01") & (raw["dt"] <= "2026-12-26 23:00:00") & (raw["rwl"] > -900.0)]
    raw["dt"] = raw["dt"].dt.floor("h")
    raw = raw.groupby(["station", "dt"], as_index=False)["rwl"].median()

    # Apply pre-2026 documented datum offsets
    for st, rule, thresh, off in DATUM_FIXES:
        m = (raw["station"] == st) & (raw["rwl"] < thresh)
        raw.loc[m, "rwl"] = raw.loc[m, "rwl"] + off

    # <=2021-12-31 physical range filter to drop mis-typed decimals (91.21, 9652, 753.5, 271.5)
    med_21 = raw[raw["dt"] <= TRAIN_BASELINE_END].groupby("station")["rwl"].median().to_dict()
    raw["med21"] = raw["station"].map(med_21)
    keep_phys = (raw["rwl"] >= raw["med21"] - 6.0) & (raw["rwl"] <= raw["med21"] + 18.0)
    dropped_phys = int((~keep_phys).sum())
    raw = raw[keep_phys].copy()

    # Merge rolling 7d (168h) causal rain to drop non-rain dry-season spikes (> +5.5m jump with rain_7d < 20mm)
    om_work = om_df.sort_values(["station", "dt"]).copy()
    om_work["rain_7d"] = om_work.groupby("station")["precip_mm"].transform(lambda s: s.rolling(168, min_periods=24).sum())
    raw = pd.merge(raw, om_work[["station", "dt", "rain_7d"]], on=["station", "dt"], how="left")
    dry_spike = (raw["rwl"] > raw["med21"] + 5.5) & (raw["rain_7d"].fillna(0.0) < 20.0)
    dropped_dry = int(dry_spike.sum())
    raw = raw[~dry_spike].copy()
    print(f"Cleaned CWC hourly HHS: rows={len(raw)} (phys_typo_dropped={dropped_phys}, dry_spikes_dropped={dropped_dry})", flush=True)

    # Compute <=2021-12-31 baseline mean & std
    norm_stats = {}
    tr = raw[raw["dt"] <= TRAIN_BASELINE_END]
    for g in GAUGES:
        st = g["station"]
        vals = tr.loc[tr["station"] == st, "rwl"].dropna()
        mu = float(vals.mean())
        sd = max(float(vals.std(ddof=1)), 0.15)
        norm_stats[st] = {
            "station_code": g["station_code"],
            "basin": g["basin"],
            "district": g["district"],
            "mu_18_21": round(mu, 4),
            "sd_18_21": round(sd, 4),
            "median_18_21": round(float(med_21[st]), 4),
            "n_hours_18_21": int(len(vals)),
            "warning_m": g["warning_m"],
            "danger_m": g["danger_m"],
            "hfl_m": g["hfl_m"],
        }
    raw["rwl_z"] = (raw["rwl"] - raw["station"].map(lambda s: norm_stats[s]["mu_18_21"])) / raw["station"].map(lambda s: norm_stats[s]["sd_18_21"])
    raw["is_surge_hr"] = ((raw["rwl_z"] >= 2.5) & (raw["rain_7d"].fillna(0.0) >= 50.0)).astype(int)
    return raw, norm_stats


def build_hourly_dataset():
    om_df = fetch_hourly_rain_2018_2026()
    cwc_df, norm_stats = clean_hourly_cwc(om_df)
    dam_map = load_kseb_daily()

    # Build continuous 1h index (2018-01-01 00:00 .. 2026-12-26 23:00) per station
    full_idx = pd.date_range("2018-01-01 00:00:00", "2026-12-26 23:00:00", freq="1h")
    n_hr = len(full_idx)

    # Precompute hourly rain rollings per station cleanly (strictly causal <= t)
    om_indexed = {}
    for g in GAUGES:
        st = g["station"]
        s = om_df[om_df["station"] == st].set_index("dt")["precip_mm"].reindex(full_idx).fillna(0.0)
        df_r = pd.DataFrame(index=full_idx)
        df_r["rain_1h"] = s
        for h in [3, 6, 12, 24, 48, 168, 336, 720]:
            lbl = f"rain_{h}h" if h < 168 else f"rain_{h//24}d"
            df_r[lbl] = s.rolling(h, min_periods=1).sum()
        df_r["rain_burst_6h_48h"] = df_r["rain_6h"] / np.maximum(df_r["rain_48h"], 1.0)
        om_indexed[st] = df_r

    # Precompute exact sparse/hourly CWC series + forward-filled latest (capped 18h for feature obs_age)
    cwc_sparse = {}
    cwc_ffill = {}
    for g in GAUGES:
        st = g["station"]
        sub = cwc_df[cwc_df["station"] == st].set_index("dt")
        s_rwl = sub["rwl"].reindex(full_idx)
        s_z = sub["rwl_z"].reindex(full_idx)
        s_sg = sub["is_surge_hr"].reindex(full_idx)
        cwc_sparse[st] = (s_rwl, s_z, s_sg)

        # Causal last observed timestamp (no look-ahead!)
        obs_t = pd.Series(np.where(s_z.notna(), full_idx, pd.NaT), index=full_idx).ffill(limit=18)
        age_h = (pd.Series(full_idx, index=full_idx) - obs_t).dt.total_seconds() / 3600.0
        z_ff = s_z.ffill(limit=18)
        rwl_ff = s_rwl.ffill(limit=18)
        df_c = pd.DataFrame({
            "rwl_latest": rwl_ff,
            "rwl_z_latest": z_ff,
            "obs_age_h": age_h,
            "dh_6h": rwl_ff - rwl_ff.shift(6),
            "dh_12h": rwl_ff - rwl_ff.shift(12),
            "dh_24h": rwl_ff - rwl_ff.shift(24),
            "dh_48h": rwl_ff - rwl_ff.shift(48),
            "rwl_z_max_24h": s_z.rolling(24, min_periods=1).max(),
            "is_surge_recent_6h": (s_sg.fillna(0).rolling(6, min_periods=1).max() > 0).astype(int),
        }, index=full_idx)
        cwc_ffill[st] = df_c

    # Decision timestamps: every 6h at 02:00, 08:00, 14:00, 20:00 IST
    grid_mask = full_idx.hour.isin([2, 8, 14, 20])
    grid_times = full_idx[grid_mask]
    split_grid = np.where(
        grid_times.year <= 2023, "train",
        np.where(grid_times.year == 2024, "cal", np.where(grid_times.year == 2025, "dev", "test")),
    )

    # Precompute daily KSEB aggregated metrics per gauge's upstream dam list (strictly causal:
    # if hour_ist < 10 -> use t_day - 1; else use t_day since KSEB updates 07:00 IST)
    dam_cache_feat = {}
    for g in GAUGES:
        st = g["station"]
        dlist = g["kseb_dams"]
        if not dlist:
            dam_cache_feat[st] = pd.DataFrame({
                "dam_storage_pct_max": np.nan,
                "dam_headroom_min_m": np.nan,
                "dam_spillway_sum": np.nan,
                "dam_inflow_max": np.nan,
                "dam_outflow_sum": np.nan,
            }, index=grid_times)
            continue
        # Shift each decision time to effective available KSEB observation date (10:00 IST safety buffer after 07:00 reading)
        eff_dates = pd.Series(
            np.where(grid_times.hour < 10, (grid_times - pd.Timedelta(days=1)).normalize(), grid_times.normalize()),
            index=grid_times,
        )
        per_dam = []
        for dm in dlist:
            ddf = dam_map[dm].set_index("date_dt")
            re = ddf.reindex(eff_dates.values)
            re.index = grid_times
            per_dam.append(re)
        st_pct = pd.concat([x["storage_pct"] for x in per_dam], axis=1).max(axis=1)
        hr_min = pd.concat([x["headroom_m"] for x in per_dam], axis=1).min(axis=1)
        sp_sum = pd.concat([x["spillway"] for x in per_dam], axis=1).sum(axis=1, min_count=1)
        in_max = pd.concat([x["inflow"] for x in per_dam], axis=1).max(axis=1)
        out_sum = pd.concat([x["outflow"] for x in per_dam], axis=1).sum(axis=1, min_count=1)
        dam_cache_feat[st] = pd.DataFrame({
            "dam_storage_pct_max": st_pct,
            "dam_headroom_min_m": hr_min,
            "dam_spillway_sum": sp_sum,
            "dam_inflow_max": in_max,
            "dam_outflow_sum": out_sum,
        }, index=grid_times)

    # Assemble all 9 gauges cleanly
    all_parts = []
    surge_profiles = {}
    grid_pos = np.where(grid_mask)[0]

    for g in GAUGES:
        st = g["station"]
        df_r = om_indexed[st].loc[grid_times].copy()
        df_c = cwc_ffill[st].loc[grid_times].copy()
        df_d = dam_cache_feat[st].copy()

        # Upstream gauge link if defined
        up_st = g["upstream_station"]
        if up_st and up_st in cwc_ffill:
            up_c = cwc_ffill[up_st].loc[grid_times]
            up_rwl_z = up_c["rwl_z_latest"].to_numpy()
            up_dh6 = up_c["dh_6h"].to_numpy()
        else:
            up_rwl_z = np.full(len(grid_times), np.nan)
            up_dh6 = np.full(len(grid_times), np.nan)

        # Future targets strictly (t+1h .. t+H] computed on raw 1h sparse surges,
        # requiring at least 1 observed reading inside future window & no split boundary crossing!
        _, s_z_1h, s_sg_1h = cwc_sparse[st]
        sg_arr = s_sg_1h.to_numpy()
        split_1h = np.where(
            full_idx.year <= 2023, 0,
            np.where(full_idx.year == 2024, 1, np.where(full_idx.year == 2025, 2, 3)),
        )

        targets = {}
        for H in [6, 24, 48]:
            y_arr = np.full(len(grid_pos), np.nan, dtype=float)
            for idx_g, p_i in enumerate(grid_pos):
                if p_i + H >= n_hr:
                    continue
                if split_1h[p_i] != split_1h[p_i + H]:
                    continue
                win = sg_arr[p_i + 1 : p_i + H + 1]
                valid_w = win[~np.isnan(win)]
                if len(valid_w) == 0:
                    continue
                y_arr[idx_g] = 1.0 if np.any(valid_w == 1.0) else 0.0
            targets[f"y_{H}h"] = y_arr

        # Historical gauge surge profile (2018-2025 reference)
        sg_mask_18_25 = (split_grid != "test") & (df_c["is_surge_recent_6h"].to_numpy() == 1)
        part = pd.DataFrame({
            "station_code": g["station_code"],
            "station": st,
            "basin": g["basin"],
            "district": g["district"],
            "dt": grid_times,
            "year": grid_times.year,
            "month": grid_times.month,
            "hour_ist": grid_times.hour,
            "split": split_grid,
            "sin_doy": np.sin(2 * np.pi * grid_times.dayofyear / 366.0),
            "cos_doy": np.cos(2 * np.pi * grid_times.dayofyear / 366.0),
            "elevation_m": float(norm_stats[st]["median_18_21"]),
            "rwl_latest": df_c["rwl_latest"].to_numpy(),
            "rwl_z_latest": df_c["rwl_z_latest"].to_numpy(),
            "obs_age_h": df_c["obs_age_h"].to_numpy(),
            "dh_6h": df_c["dh_6h"].to_numpy(),
            "dh_12h": df_c["dh_12h"].to_numpy(),
            "dh_24h": df_c["dh_24h"].to_numpy(),
            "dh_48h": df_c["dh_48h"].to_numpy(),
            "rwl_z_max_24h": df_c["rwl_z_max_24h"].to_numpy(),
            "is_surge_now": df_c["is_surge_recent_6h"].to_numpy(),
            "up_rwl_z": up_rwl_z,
            "up_dh_6h": up_dh6,
            "dam_storage_pct_max": df_d["dam_storage_pct_max"].to_numpy(),
            "dam_headroom_min_m": df_d["dam_headroom_min_m"].to_numpy(),
            "dam_spillway_sum": df_d["dam_spillway_sum"].to_numpy(),
            "dam_inflow_max": df_d["dam_inflow_max"].to_numpy(),
            "dam_outflow_sum": df_d["dam_outflow_sum"].to_numpy(),
        })
        for col_r in df_r.columns:
            part[col_r] = df_r[col_r].to_numpy()
        for tcol, tvals in targets.items():
            part[tcol] = tvals

        part_y24_ref = part[(part["year"] <= 2025) & (part["y_24h"] == 1)]
        surge_profiles[st] = {
            "station_code": g["station_code"],
            "basin": g["basin"],
            "district": g["district"],
            "lat": g["lat"],
            "lon": g["lon"],
            "warning_m": g["warning_m"],
            "danger_m": g["danger_m"],
            "n_surge_6h_slots_18_25": int(sg_mask_18_25.sum()),
            "median_24h_rain_at_24h_surge_mm": round(float(part_y24_ref["rain_24h"].median()), 1) if len(part_y24_ref) else None,
            "median_48h_rain_at_24h_surge_mm": round(float(part_y24_ref["rain_48h"].median()), 1) if len(part_y24_ref) else None,
            "p25_24h_rain_at_24h_surge_mm": round(float(part_y24_ref["rain_24h"].quantile(0.25)), 1) if len(part_y24_ref) else None,
        }
        all_parts.append(part)

    full_ds = pd.concat(all_parts, ignore_index=True).sort_values(["station", "dt"]).reset_index(drop=True)
    full_ds.to_parquet(os.path.join(OUT_DIR, "hourly_periyar_pamba_2018_2026.parquet"), index=False)
    with open(os.path.join(OUT_DIR, "gauge_norm_stats.json"), "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)
    with open(os.path.join(OUT_DIR, "gauge_surge_profiles.json"), "w", encoding="utf-8") as f:
        json.dump(surge_profiles, f, indent=2)

    print(f"Saved hourly dataset: {full_ds.shape}", flush=True)
    for sp in ["train", "cal", "dev"]:
        sub = full_ds[full_ds["split"] == sp]
        print(f"  {sp}: rows={len(sub)}, y_6h_pos={int(sub['y_6h'].sum(skipna=True))}, y_24h_pos={int(sub['y_24h'].sum(skipna=True))}, y_48h_pos={int(sub['y_48h'].sum(skipna=True))}")


if __name__ == "__main__":
    build_hourly_dataset()
