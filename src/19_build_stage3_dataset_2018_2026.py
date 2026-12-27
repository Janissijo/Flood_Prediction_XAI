"""
19_build_stage3_dataset_2018_2026.py
------------------------------------
Stage 3 unified dataset builder (2018-01-01 .. 2026-12-26) implementing PROTOCOL.md:
- Rain & ET0: Open-Meteo Archive (2018-2026), rain normalization fit strictly <=2021-12-31.
- Rivers: Continuous CWC hourly RWL (Basin-031 + Basin-009 Cauvery + recovered Basin-015)
  and daily Discharge (kl) across 2018-2026, with pre-2026 datum/spike cleaning (V-06),
  daily median aggregation, dry-season jump filtering, Q physical spike guard, and
  <=2021-12-31 station z-score baselines.
- Dams: 18 KSEB hydel JSONs (Irrigation excluded), fixing V-05 (NaN on missing wl/spill)
  and V-08 (Banasura Sagar FRL = 775.60 m).
- Targets: Preserved <=2021 surge rules + V-13 split-boundary target masking.
- Output: Data/stage3_2026/stage3_unified_2018_2026.parquet & Data/stage3_norm_stats.json.
NOTE: Prints diagnostic/event counts ONLY for <=2025; 2026 stays strictly unprinted/sealed.
"""

import glob
import json
import os
import re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
STAGE3_DIR = os.path.join(DATA, "stage3_2026")
KSEB_DIR = os.path.join(STAGE3_DIR, "kseb")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
os.makedirs(OUT_TBL, exist_ok=True)

DISTRICTS = [
    "Alappuzha", "Ernakulam", "Idukki", "Kannur", "Kasaragod", "Kollam",
    "Kottayam", "Kozhikode", "Malappuram", "Palakkad",
    "Pathanamthitta", "Thiruvananthapuram", "Thrissur", "Wayanad",
]
TRAIN_BASELINE_END = "2021-12-31"
DATA_START = "2018-01-01"
DATA_END = "2026-12-26"

CWC_DATUM_CORRECTIONS = [
    # Original 15 rules from Phase 2.1 (all pre-2024)
    {"station": "CWC:ADKASTHALA",       "rule": "lt", "thresh": 65.0,  "offset_m": +53.60, "note": "Align gauge height to ~91.7m datum"},
    {"station": "CWC:ARKKANNUR",        "rule": "lt", "thresh": 50.0,  "offset_m": +58.60, "note": "Align gauge height to ~82.4m datum"},
    {"station": "CWC:ARUVIPURAM",       "rule": "lt", "thresh": 45.0,  "offset_m": +86.20, "note": "Align gauge height to ~91.2m datum"},
    {"station": "CWC:CHAKKALAKUTH",     "rule": "lt", "thresh": 7.0,   "offset_m": +10.00, "note": "Add RL_of_zeroGauge (+10.0m)"},
    {"station": "CWC:KONDAZHY",         "rule": "lt", "thresh": 12.0,  "offset_m": +29.60, "note": "Align 2019 low-zero regime to ~30.0m"},
    {"station": "CWC:KOTTAPURAM",       "rule": "lt", "thresh": 8.0,   "offset_m": +14.30, "note": "Align 2019 low-zero regime to ~15.3m"},
    {"station": "CWC:KOTTATHARA",       "rule": "lt", "thresh": 100.0, "offset_m": +288.00,"note": "Add RL_of_zeroGauge (+288.0m MSL)"},
    {"station": "CWC:MANAKKAD",         "rule": "lt", "thresh": 15.0,  "offset_m": +32.00, "note": "Add RL_of_zeroGauge (+32.0m)"},
    {"station": "CWC:MANIKAL",          "rule": "lt", "thresh": 30.0,  "offset_m": +75.00, "note": "Add RL_of_zeroGauge (+75.0m)"},
    {"station": "CWC:MUTHANKERA",       "rule": "lt", "thresh": 100.0, "offset_m": +705.00,"note": "Add RL_of_zeroGauge (+705.0m MSL)"},
    {"station": "CWC:PALAKADAVU",       "rule": "date_ge", "cutoff": "2022-06-01", "offset_m": +4.10, "note": "Exact step change on 2022-06-01 (pre-2024)"},
    {"station": "CWC:PALLIPPADY",       "rule": "lt", "thresh": 10.0,  "offset_m": +19.00, "note": "Align low-zero hours (<10m)"},
    {"station": "CWC:POOKKAYAM",        "rule": "lt", "thresh": 15.0,  "offset_m": +29.00, "note": "Add RL_of_zeroGauge (+29.0m)"},
    {"station": "CWC:THOTTATHINKADAVU", "rule": "lt", "thresh": 13.0,  "offset_m": +16.70, "note": "Align local depth to ~21.4m datum"},
    {"station": "CWC:VELLAIKADAVU",     "rule": "lt", "thresh": 45.0,  "offset_m": +82.80, "note": "Align gauge height to ~90.8m datum"},
    # Stage 3 additions from <=2023 raw audit (V-06 + Basin 015 recovery)
    {"station": "CWC:ERINJIPUZHA",      "rule": "lt", "thresh": 7.0,   "offset_m": +9.10,  "note": "Add RL_of_zeroGauge (+9.10m)"},
    {"station": "CWC:NELLIPPALLI",      "rule": "lt", "thresh": 9.0,   "offset_m": +12.00, "note": "Recover -12.0m zero-datum drops"},
    {"station": "CWC:PULAMANTHOLE",     "rule": "lt", "thresh": 6.0,   "offset_m": +10.40, "note": "Add RL_of_zeroGauge (+10.40m)"},
    {"station": "CWC:PUDUR",            "rule": "lt", "thresh": 15.0,  "offset_m": +58.00, "note": "Add RL_of_zeroGauge (+58.0m)"},
    {"station": "CWC:MANKARA",          "rule": "lt", "thresh": 15.0,  "offset_m": +45.00, "note": "Add RL_of_zeroGauge (+45.0m)"},
    {"station": "CWC:KALATHUKADAVU",    "rule": "lt", "thresh": 12.0,  "offset_m": +22.00, "note": "Add RL_of_zeroGauge (+22.0m)"},
    {"station": "CWC:KALATHUKADAVU",    "rule": "between", "lo": 30.0, "hi": 33.0, "offset_m": -8.00, "note": "Remove Jun-Aug 2020 +30m mis-entered offset"},
    {"station": "CWC:PERUVAMPADAM",     "rule": "lt", "thresh": 10.0,  "offset_m": +18.00, "note": "Add RL_of_zeroGauge (+18.0m)"},
    {"station": "CWC:PERUVAMPADAM",     "rule": "between", "lo": 34.0, "hi": 55.0, "offset_m": -18.00, "note": "Remove Jul-Aug 2019 double rl0 offset"},
    {"station": "CWC:PULLAKKAYAR",      "rule": "lt", "thresh": 20.0,  "offset_m": +93.465,"note": "Add RL_of_zeroGauge (+93.465m)"},
    {"station": "CWC:MADAMON",          "rule": "lt", "thresh": 25.0,  "offset_m": +90.00, "note": "Add RL_of_zeroGauge (+90.0m)"},
]
EXCLUDED_RESERVOIR_STATIONS = {"CWC:IDAMALAYAR RESERVOIR", "CWC:IDUKKI (EB)/IDUKKI ARCH RESERVOIR"}

DAM_TO_DISTRICTS = {
    "Idukki": ["Idukki", "Ernakulam"], "Idamalayar": ["Idukki", "Ernakulam"],
    "Erattayar": ["Idukki", "Ernakulam"], "Kallar": ["Idukki", "Ernakulam"],
    "Kallarkutty": ["Idukki", "Ernakulam"], "Chenkulam": ["Idukki", "Ernakulam"],
    "Kundala": ["Idukki", "Ernakulam"], "Mattupetty": ["Idukki", "Ernakulam"],
    "Anayirankal": ["Idukki", "Ernakulam"], "Ponmudi": ["Idukki", "Ernakulam"],
    "Pambla": ["Idukki", "Ernakulam"],
    "Anathode": ["Pathanamthitta", "Alappuzha"], "Pamba": ["Pathanamthitta", "Alappuzha"],
    "Moozhiyar": ["Pathanamthitta", "Alappuzha"],
    "Sholayar": ["Thrissur", "Ernakulam"], "Poringalkuthu": ["Thrissur", "Ernakulam"],
    "Banasura_Sagar": ["Wayanad"], "Kakkayam": ["Kozhikode"],
}


def norm_dist(s):
    if pd.isna(s):
        return None
    s = str(s).strip().title()
    alias = {
        "Palghat": "Palakkad", "Trichur": "Thrissur", "Pattanamtitta": "Pathanamthitta",
        "Kasargod": "Kasaragod", "Allepey": "Alappuzha", "Trivandrum": "Thiruvananthapuram",
        "Quilon": "Kollam", "Calicut": "Kozhikode", "Cannanore": "Kannur", "Cochin": "Ernakulam",
    }
    return alias.get(s, s)


def split_label(year: int) -> str:
    if year <= 2023:
        return "train"
    if year == 2024:
        return "cal"
    if year == 2025:
        return "dev"
    return "test"


def count_separate_events_district(dates_arr, flags_arr, gap_days=2):
    """Count separate events on a daily sorted array where gaps >= gap_days start a new spell."""
    events = []
    cur_start = None
    cur_end = None
    last_pos_idx = None
    n_pos = 0
    for i, (dt, flg) in enumerate(zip(dates_arr, flags_arr)):
        if flg == 1:
            n_pos += 1
            if cur_start is None:
                cur_start = dt
                cur_end = dt
                last_pos_idx = i
            elif (i - last_pos_idx) <= (gap_days - 1):
                cur_end = dt
                last_pos_idx = i
            else:
                events.append((cur_start, cur_end))
                cur_start = dt
                cur_end = dt
                last_pos_idx = i
    if cur_start is not None:
        events.append((cur_start, cur_end))
    return n_pos, len(events), events


def main():
    print("1. Processing Open-Meteo 2018-2026 daily precipitation & ET0...", flush=True)
    df_om = pd.read_parquet(os.path.join(STAGE3_DIR, "open_meteo_weather_2018_2026.parquet"))
    df_om["district"] = df_om["district"].map(norm_dist)
    df_om = (
        df_om[df_om["district"].isin(DISTRICTS) & df_om["date"].between(DATA_START, DATA_END)]
        .sort_values(["district", "date"])
        .drop_duplicates(["district", "date"])
        .reset_index(drop=True)
    )
    df_om["era5_precip"] = pd.to_numeric(df_om["era5_precip"], errors="coerce").fillna(0.0)
    df_om["era5_et0"] = pd.to_numeric(df_om["era5_et0"], errors="coerce").fillna(3.5)

    train_om = df_om[df_om["date"] <= TRAIN_BASELINE_END]
    rain_stats = train_om.groupby("district")["era5_precip"].agg(["mean", "std"]).to_dict("index")

    rain_parts = []
    for d, grp in df_om.groupby("district", sort=False):
        grp = grp.sort_values("date").copy()
        r = grp["era5_precip"].astype(float)
        grp["rain_1d"] = r
        grp["rain_2d_sum"] = r.rolling(2, min_periods=1).sum()
        grp["rain_3d_sum"] = r.rolling(3, min_periods=1).sum()
        grp["rain_7d_sum"] = r.rolling(7, min_periods=1).sum()
        grp["rain_14d_sum"] = r.rolling(14, min_periods=1).sum()
        grp["rain_30d_sum"] = r.rolling(30, min_periods=1).sum()
        grp["rain_burst_ratio"] = grp["rain_3d_sum"] / (grp["rain_30d_sum"] + 1.0)
        mu = float(rain_stats[d]["mean"])
        sd = max(float(rain_stats[d]["std"]), 1e-4)
        grp["rain_zscore"] = (r - mu) / sd
        grp["water_balance_1d"] = r - grp["era5_et0"].astype(float)
        rain_parts.append(grp)
    df_rain = pd.concat(rain_parts, ignore_index=True)

    norm_meta = {
        d: {"rain_mean": float(rain_stats[d]["mean"]), "rain_std": max(float(rain_stats[d]["std"]), 1e-4)}
        for d in DISTRICTS
    }
    with open(os.path.join(DATA, "stage3_norm_stats.json"), "w", encoding="utf-8") as f:
        json.dump(norm_meta, f, indent=2)

    rain_7d_lookup = df_rain.set_index(["district", "date"])["rain_7d_sum"]

    print("2. Processing CWC RWL (031 + 009 + recovered 015) & Discharge (2018-2026, baselines <=2021)...", flush=True)
    rwl_col = "River Water Level Manual Hourly (meter)"
    rwl_paths = [
        os.path.join(DATA, "rwl_manual_hr_cwc_031_1991_2020.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_031_2021_2025.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_009_kerala_2018_2025.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_015_1991_2020.csv"),
        os.path.join(DATA, "rwl_manual_hr_cwc_015_2021_2025.csv"),
        os.path.join(STAGE3_DIR, "rwl_manual_hr_cwc_031_2026_2030.csv"),
        os.path.join(STAGE3_DIR, "rwl_manual_hr_cwc_009_2026_2030.csv"),
        os.path.join(STAGE3_DIR, "rwl_manual_hr_cwc_015_2026_2030.csv"),
    ]
    rwl_chunks = []
    usecols_rwl = ["Station", "District", "State", "Latitude", "Longitude", "Data Acquisition Time", rwl_col]
    for fp in rwl_paths:
        for chunk in pd.read_csv(fp, usecols=usecols_rwl, chunksize=400000, low_memory=False):
            chunk = chunk[chunk["State"].astype(str).str.lower().str.contains("kerala", na=False)].copy()
            if len(chunk) == 0:
                continue
            chunk["dt"] = pd.to_datetime(chunk["Data Acquisition Time"], dayfirst=True, errors="coerce")
            chunk["val"] = pd.to_numeric(chunk[rwl_col], errors="coerce")
            chunk = chunk.dropna(subset=["dt", "val"])
            chunk["date"] = chunk["dt"].dt.strftime("%Y-%m-%d")
            chunk = chunk[chunk["date"].between(DATA_START, DATA_END)].copy()
            if len(chunk) == 0:
                continue
            chunk["station_id"] = "CWC:" + chunk["Station"].astype(str).str.strip().str.upper()
            chunk["district"] = chunk["District"].map(norm_dist)
            chunk = chunk[chunk["district"].isin(DISTRICTS) & (~chunk["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS))].copy()
            if len(chunk) > 0:
                rwl_chunks.append(chunk[["station_id", "district", "Latitude", "Longitude", "date", "dt", "val"]])

    raw_rwl = pd.concat(rwl_chunks, ignore_index=True).drop_duplicates(subset=["station_id", "dt"]).reset_index(drop=True)

    # Apply explicit pre-2026 station datum rules
    for rule_info in CWC_DATUM_CORRECTIONS:
        sid = rule_info["station"]
        m = raw_rwl["station_id"] == sid
        if not m.any():
            continue
        rtype = rule_info["rule"]
        off = rule_info["offset_m"]
        if rtype == "date_ge":
            raw_rwl.loc[m & (raw_rwl["date"] >= rule_info["cutoff"]), "val"] += off
        elif rtype == "between":
            raw_rwl.loc[m & (raw_rwl["val"] >= rule_info["lo"]) & (raw_rwl["val"] <= rule_info["hi"]), "val"] += off
        else:
            raw_rwl.loc[m & (raw_rwl["val"] < rule_info["thresh"]), "val"] += off

    # <=2021 training median physical bound
    tr_rwl_med = raw_rwl[raw_rwl["date"] <= TRAIN_BASELINE_END].groupby("station_id")["val"].median()
    raw_rwl["tr_med"] = raw_rwl["station_id"].map(tr_rwl_med)
    raw_rwl = raw_rwl[
        raw_rwl["tr_med"].notna()
        & (raw_rwl["val"] >= raw_rwl["tr_med"] - 5.0)
        & (raw_rwl["val"] <= raw_rwl["tr_med"] + 13.0)
    ].copy()

    # Daily median aggregation (resists isolated intra-day +5m/+10m or typo hours)
    df_rwl_daily = (
        raw_rwl.groupby(["station_id", "district", "date"], as_index=False)["val"]
        .agg(rwl_max="median", rwl_mean="mean")
        .sort_values(["station_id", "date"])
        .reset_index(drop=True)
    )

    # Dry-season isolated RWL jump guard (V-06: drops dry Feb/Mar +10m plateaus like PALLIPPADY 2020-02-12..13)
    df_rwl_daily["rain_7d"] = df_rwl_daily.set_index(["district", "date"]).index.map(rain_7d_lookup).fillna(0.0).to_numpy()
    rwl_clean_parts = []
    n_rwl_dry_dropped = 0
    for sid, grp in df_rwl_daily.groupby("station_id", sort=False):
        grp = grp.sort_values("date").copy()
        prev_7d_med = grp["rwl_max"].rolling(7, min_periods=2).median().shift(1)
        bad_dry = prev_7d_med.notna() & ((grp["rwl_max"] - prev_7d_med).abs() > 6.0) & (grp["rain_7d"] < 20.0)
        n_rwl_dry_dropped += int(bad_dry.sum())
        grp = grp[~bad_dry].copy()
        rwl_clean_parts.append(grp)
    df_rwl_daily = pd.concat(rwl_clean_parts, ignore_index=True).drop(columns=["rain_7d"])
    print(f"  Daily RWL rows: {len(df_rwl_daily)} across {df_rwl_daily['station_id'].nunique()} stations (dry isolated jumps dropped={n_rwl_dry_dropped})", flush=True)

    # Discharge
    q_col = "Manual Daily River Water Discharge (m3/sec)"
    q_paths = [
        os.path.join(DATA, "river_discharge_manual_daily_cwc_kl_2001_2025.csv"),
        os.path.join(STAGE3_DIR, "river_discharge_manual_daily_cwc_kl_2026_2030.csv"),
    ]
    q_parts = []
    for qp in q_paths:
        dq = pd.read_csv(qp, usecols=["Station", "District", "Data Acquisition Time", q_col], low_memory=False)
        dq["dt"] = pd.to_datetime(dq["Data Acquisition Time"], dayfirst=True, errors="coerce")
        dq["q_max"] = pd.to_numeric(dq[q_col], errors="coerce")
        dq = dq.dropna(subset=["dt", "q_max"])
        dq["date"] = dq["dt"].dt.strftime("%Y-%m-%d")
        dq = dq[dq["date"].between(DATA_START, DATA_END)].copy()
        dq["station_id"] = "CWC:" + dq["Station"].astype(str).str.strip().str.upper()
        dq["district"] = dq["District"].map(norm_dist)
        dq = dq[dq["district"].isin(DISTRICTS) & (~dq["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS)) & (dq["q_max"] >= 0.0)].copy()
        q_parts.append(dq[["station_id", "district", "date", "q_max"]])

    df_q = pd.concat(q_parts, ignore_index=True).groupby(["station_id", "district", "date"], as_index=False)["q_max"].max()
    q_p99_train = df_q[df_q["date"] <= TRAIN_BASELINE_END].groupby("station_id")["q_max"].quantile(0.99)
    df_q["q_p99_tr"] = df_q["station_id"].map(q_p99_train)
    df_q["rain_7d"] = df_q.set_index(["district", "date"]).index.map(rain_7d_lookup).fillna(0.0).to_numpy()

    q_clean_parts = []
    n_q_spikes_dropped = 0
    for sid, grp in df_q.groupby("station_id", sort=False):
        grp = grp.sort_values("date").copy()
        dt_s = pd.to_datetime(grp["date"])
        d_prev = dt_s.diff(1).dt.days
        d_next = dt_s.shift(-1).sub(dt_s).dt.days
        prev_q = grp["q_max"].shift(1).where(d_prev <= 2, np.nan)
        next_q = grp["q_max"].shift(-1).where(d_next <= 2, np.nan)
        hi_cut = grp["q_p99_tr"].fillna(np.inf).clip(lower=180.0 / 1.1) * 1.1
        nb_wet = np.maximum(np.maximum(prev_q, next_q), 10.0)
        nb_dry = np.maximum(np.maximum(prev_q.fillna(0.0), next_q.fillna(0.0)), 10.0)
        is_wet_spike = prev_q.notna() & next_q.notna() & (grp["q_max"] > hi_cut) & (grp["q_max"] > 5.0 * nb_wet)
        is_dry_spike = (grp["rain_7d"] < 20.0) & (grp["q_max"] > hi_cut) & (grp["q_max"] > 3.5 * nb_dry)
        bad_q = is_wet_spike | is_dry_spike
        n_q_spikes_dropped += int(bad_q.sum())
        grp = grp[~bad_q].copy()
        q_clean_parts.append(grp)
    df_q = pd.concat(q_clean_parts, ignore_index=True).drop(columns=["q_p99_tr", "rain_7d"])
    print(f"  Daily Q rows: {len(df_q)} across {df_q['station_id'].nunique()} stations (physical Q spikes dropped={n_q_spikes_dropped})", flush=True)

    df_st = pd.merge(df_rwl_daily, df_q, on=["station_id", "district", "date"], how="outer")

    tr_st = df_st[df_st["date"] <= TRAIN_BASELINE_END]
    valid_rwl_st = set(tr_st.groupby("station_id")["rwl_max"].count().loc[lambda s: s >= 90].index)
    valid_q_st = set(tr_st.groupby("station_id")["q_max"].count().loc[lambda s: s >= 90].index)
    print(f"  Valid continuous CWC stations (fit <=2021): RWL={len(valid_rwl_st)}, Q={len(valid_q_st)}", flush=True)

    st_norm_parts = []
    for sid, grp in df_st.groupby("station_id"):
        grp = grp.sort_values("date").copy()
        dt_s = pd.to_datetime(grp["date"])
        d1_gap = dt_s.diff(1).dt.days
        d3_gap = dt_s.diff(3).dt.days
        if sid in valid_rwl_st:
            tr_r = grp.loc[grp["date"] <= TRAIN_BASELINE_END, "rwl_max"].dropna()
            mu_r, sd_r = float(tr_r.mean()), max(float(tr_r.std()), 0.15)
            grp["rwl_z"] = (grp["rwl_max"] - mu_r) / sd_r
            grp["rwl_rise_1d"] = np.where(d1_gap == 1, grp["rwl_z"].diff(1), np.nan)
            grp["rwl_rise_3d"] = np.where(d3_gap <= 4, grp["rwl_z"].diff(3), np.nan)
        else:
            grp["rwl_z"] = grp["rwl_rise_1d"] = grp["rwl_rise_3d"] = np.nan

        if sid in valid_q_st:
            tr_q = grp.loc[grp["date"] <= TRAIN_BASELINE_END, "q_max"].dropna()
            mu_q, sd_q = float(tr_q.mean()), max(float(tr_q.std()), 0.5)
            grp["q_z"] = (grp["q_max"] - mu_q) / sd_q
            grp["q_rise_1d"] = np.where(d1_gap == 1, grp["q_z"].diff(1), np.nan)
            grp["q_rise_3d"] = np.where(d3_gap <= 4, grp["q_z"].diff(3), np.nan)
        else:
            grp["q_z"] = grp["q_rise_1d"] = grp["q_rise_3d"] = np.nan
        st_norm_parts.append(grp)
    df_st_norm = pd.concat(st_norm_parts, ignore_index=True)

    ptm_up = {"CWC:MALAKKARA", "CWC:KALLOOPPARA", "CWC:THUMPAMON"}
    dist_rv_rows = []
    for dt, sub_dt in df_st_norm.groupby("date"):
        for d in DISTRICTS:
            sub_d = sub_dt[sub_dt["district"] == d]
            sub_use = sub_dt[sub_dt["station_id"].isin(ptm_up)] if d == "Alappuzha" else sub_d
            n_rwl = int(sub_use["rwl_z"].notna().sum())
            n_q = int(sub_use["q_z"].notna().sum())
            dist_rv_rows.append({
                "date": dt, "district": d,
                "active_rwl_gauges": n_rwl, "active_q_gauges": n_q,
                "river_rwl_z_max": float(sub_use["rwl_z"].max()) if n_rwl > 0 else np.nan,
                "river_rwl_z_mean": float(sub_use["rwl_z"].mean()) if n_rwl > 0 else np.nan,
                "river_q_z_max": float(sub_use["q_z"].max()) if n_q > 0 else np.nan,
                "river_q_z_mean": float(sub_use["q_z"].mean()) if n_q > 0 else np.nan,
                "river_rwl_rise_1d": float(sub_use["rwl_rise_1d"].max()) if sub_use["rwl_rise_1d"].notna().any() else np.nan,
                "river_rwl_rise_3d": float(sub_use["rwl_rise_3d"].max()) if sub_use["rwl_rise_3d"].notna().any() else np.nan,
                "river_q_rise_1d": float(sub_use["q_rise_1d"].max()) if sub_use["q_rise_1d"].notna().any() else np.nan,
                "river_q_rise_3d": float(sub_use["q_rise_3d"].max()) if sub_use["q_rise_3d"].notna().any() else np.nan,
            })
    df_rv = pd.DataFrame(dist_rv_rows)

    print("3. Processing 18 KSEB dams (V-05 missing!=0, V-08 Banasura FRL=775.60; Irrigation excluded)...", flush=True)
    def to_num(v):
        if v is None:
            return np.nan
        s = str(v).replace("%", "").strip()
        if s in ("", "-", "NA", "null"):
            return np.nan
        try:
            return float(s)
        except Exception:
            return np.nan

    def parse_dam_date(raw_s):
        s = str(raw_s or "").strip()
        m = re.match(r"^(\d{2})\.(\d{2})\.(\d{4})$", s)
        if m:
            return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
        m2 = re.match(r"^(\d{2})\.?(\d{2})(\d{4})$", s)
        if m2:
            return f"{m2.group(3)}-{m2.group(2)}-{m2.group(1)}"
        return None

    dam_daily = []
    for p in sorted(glob.glob(os.path.join(KSEB_DIR, "*.json"))):
        dkey = os.path.splitext(os.path.basename(p))[0]
        if dkey not in DAM_TO_DISTRICTS:
            continue
        obj = json.load(open(p, encoding="utf-8"))
        frl = 775.60 if dkey == "Banasura_Sagar" else to_num(obj.get("FRL"))  # V-08 verified FRL
        rule_lvl = to_num(obj.get("ruleLevel"))
        blue, orange, red = to_num(obj.get("blueLevel")), to_num(obj.get("orangeLevel")), to_num(obj.get("redLevel"))

        for row in obj.get("data", []):
            iso = parse_dam_date(row.get("date"))
            if not iso or not (DATA_START <= iso <= DATA_END):
                continue
            wl = to_num(row.get("waterLevel"))
            if pd.notna(wl):
                if dkey == "Anathode" and wl > 2000.0:
                    wl = wl / 100.0
                if pd.notna(frl) and (wl <= 10.0 or wl > frl + 25.0 or wl < frl - 95.0):
                    wl = np.nan

            spct = to_num(row.get("storagePercentage"))
            if pd.notna(spct) and (spct < 0.0 or spct > 110.0):
                spct = np.nan

            inflow = to_num(row.get("inflow"))
            tot_out = to_num(row.get("totalOutflow"))
            spill = to_num(row.get("spillwayRelease"))
            if pd.notna(inflow) and (inflow < 0.0 or inflow > 15000.0):
                inflow = np.nan
            if pd.notna(tot_out) and (tot_out < 0.0 or tot_out > 15000.0):
                tot_out = np.nan
            if pd.notna(spill) and (spill < 0.0 or spill > 15000.0):
                spill = np.nan

            headroom = (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan
            rule_hr = (rule_lvl - wl) if (pd.notna(rule_lvl) and pd.notna(wl)) else np.nan
            net_in = (inflow - tot_out) if (pd.notna(inflow) and pd.notna(tot_out)) else np.nan

            # V-05: Missing/invalid wl leaves dam_alert_tier as NaN (never 0!)
            if pd.isna(wl):
                tier = np.nan
            elif pd.notna(red) and wl >= red:
                tier = 3.0
            elif pd.notna(orange) and wl >= orange:
                tier = 2.0
            elif pd.notna(blue) and wl >= blue:
                tier = 1.0
            else:
                tier = 0.0

            for dist in DAM_TO_DISTRICTS[dkey]:
                dam_daily.append({
                    "date": iso, "district": dist,
                    "dam_storage_pct": spct,
                    "dam_headroom_m": headroom,
                    "dam_rule_headroom_m": rule_hr,
                    "dam_alert_tier": tier,
                    "dam_spillway": spill,  # V-05: NaN if missing
                    "dam_inflow": inflow,
                    "dam_outflow": tot_out,
                    "dam_net_inflow": net_in,
                })

    # sum(min_count=1) preserves NaN when no dam in the district-day has a valid reading (V-05)
    df_dam = pd.DataFrame(dam_daily).groupby(["date", "district"], as_index=False).agg(
        dam_storage_pct_max=("dam_storage_pct", "max"),
        dam_headroom_min_m=("dam_headroom_m", "min"),
        dam_rule_headroom_min_m=("dam_rule_headroom_m", "min"),
        dam_alert_tier_max=("dam_alert_tier", "max"),
        dam_spillway_sum=("dam_spillway", lambda s: s.sum(min_count=1)),
        dam_inflow_max=("dam_inflow", "max"),
        dam_outflow_sum=("dam_outflow", lambda s: s.sum(min_count=1)),
        dam_net_inflow_max=("dam_net_inflow", "max"),
    )

    print("4. Merging grid, terrain & computing targets with V-13 split-boundary masking...", flush=True)
    df_topo = pd.read_csv(os.path.join(DATA, "kerala_districts_fixed_topographic_features.csv"))
    df_topo["district"] = df_topo["ADM2_NAME"].map(norm_dist)
    df_topo = df_topo[["district", "elevation", "slope", "hand", "twi"]]

    master = pd.merge(df_rain, df_rv, on=["district", "date"], how="left")
    master = pd.merge(master, df_dam, on=["date", "district"], how="left")
    master = pd.merge(master, df_topo, on="district", how="left")

    master["dam_feed_active"] = master["dam_storage_pct_max"].notna().astype(int)
    master["active_rwl_gauges"] = master["active_rwl_gauges"].fillna(0).astype(int)
    master["active_q_gauges"] = master["active_q_gauges"].fillna(0).astype(int)
    master["has_river_sensor"] = ((master["active_rwl_gauges"] + master["active_q_gauges"]) > 0).astype(int)

    q_hit = master["river_q_z_max"].fillna(-99) >= 2.0
    rwl_hit = (master["river_rwl_z_max"].fillna(-99) >= 2.5) & (master["rain_7d_sum"] >= 50.0)
    master["surge_source"] = np.where(q_hit & rwl_hit, "both", np.where(q_hit, "q_only", np.where(rwl_hit, "rwl_only", "none")))
    master["is_river_surge_today"] = (q_hit | rwl_hit).astype(int)

    master = master.sort_values(["district", "date"]).reset_index(drop=True)
    dt_parsed = pd.to_datetime(master["date"])
    master["year"] = dt_parsed.dt.year
    master["month"] = dt_parsed.dt.month
    doy = dt_parsed.dt.dayofyear
    master["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    master["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    master["split"] = master["year"].map(split_label)

    # Targets + V-13 split-boundary masking
    sp0 = master["split"]
    s1 = master.groupby("district")["is_river_surge_today"].shift(-1)
    s2 = master.groupby("district")["is_river_surge_today"].shift(-2)
    s3 = master.groupby("district")["is_river_surge_today"].shift(-3)
    sp1 = master.groupby("district")["split"].shift(-1)
    sp2 = master.groupby("district")["split"].shift(-2)
    sp3 = master.groupby("district")["split"].shift(-3)

    master["y_surge_24h"] = np.where((sp1 == sp0) & s1.notna(), s1, np.nan)
    same3 = (sp1 == sp0) & (sp2 == sp0) & (sp3 == sp0) & s1.notna() & s2.notna() & s3.notna()
    master["y_surge_72h"] = np.where(same3, ((s1 == 1) | (s2 == 1) | (s3 == 1)).astype(float), np.nan)

    out_pq = os.path.join(STAGE3_DIR, "stage3_unified_2018_2026.parquet")
    master.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq}: shape={master.shape}")

    # ------------------------------------------------------------------
    # STRICTLY <=2025 DIAGNOSTICS (NEVER PRINT ANY 2026 COUNTS OR SCORES)
    # ------------------------------------------------------------------
    pre26 = master[master["year"] <= 2025].copy()
    print("\n=== PRE-2026 SPLIT SUMMARY: POSITIVES & SEPARATE EVENTS (gap >= 2 days) ===")
    for sp_name in ["train", "cal", "dev"]:
        sub = pre26[pre26["split"] == sp_name].sort_values(["district", "date"])
        yrs = f"{sub['year'].min()}-{sub['year'].max()}" if sub["year"].nunique() > 1 else f"{sub['year'].iloc[0]}"
        tot_s, tot_ev = 0, 0
        dist_details = []
        for d, dg in sub.groupby("district"):
            np_d, ne_d, _ = count_separate_events_district(dg["date"].to_numpy(), dg["is_river_surge_today"].to_numpy(), gap_days=2)
            tot_s += np_d
            tot_ev += ne_d
            if np_d > 0:
                dist_details.append(f"{d}:{np_d}d/{ne_d}ev")
        # Statewide episodes
        st_day = sub.groupby("date")["is_river_surge_today"].max().sort_index()
        _, st_ep, _ = count_separate_events_district(st_day.index.to_numpy(), st_day.to_numpy(), gap_days=2)

        y24_pos = int(sub["y_surge_24h"].fillna(0).sum())
        y72_pos = int(sub["y_surge_72h"].fillna(0).sum())
        y24_ev = sum(count_separate_events_district(dg["date"].to_numpy(), dg["y_surge_24h"].fillna(0).astype(int).to_numpy())[1] for _, dg in sub.groupby("district"))
        y72_ev = sum(count_separate_events_district(dg["date"].to_numpy(), dg["y_surge_72h"].fillna(0).astype(int).to_numpy())[1] for _, dg in sub.groupby("district"))
        months_pos = sorted(sub.loc[sub["is_river_surge_today"] == 1, "month"].unique().tolist())

        print(f"Split '{sp_name}' ({yrs}, rows={len(sub)}): today_pos={tot_s}, dist_events={tot_ev}, statewide_episodes={st_ep}, months_with_surge={months_pos}")
        print(f"  y_surge_24h: pos={y24_pos}, events={y24_ev} | y_surge_72h: pos={y72_pos}, events={y72_ev}")
        print(f"  by district: {', '.join(dist_details)}")

    # Monthly breakdown on 2024 & 2025
    for yr in [2024, 2025]:
        sy = pre26[pre26["year"] == yr]
        mb = sy.groupby("month")[["is_river_surge_today", "y_surge_24h", "y_surge_72h"]].sum().astype(int)
        mb = mb[mb.sum(axis=1) > 0]
        print(f"\nMonthly positives ({yr}):")
        print(mb.to_string())

    # 2024 Calibration Reliability Gate Check (PROTOCOL Section 4)
    cal = pre26[pre26["split"] == "cal"]
    cal_y24_pos = int(cal["y_surge_24h"].fillna(0).sum())
    cal_y72_pos = int(cal["y_surge_72h"].fillna(0).sum())
    cal_y24_ev = sum(count_separate_events_district(dg["date"].to_numpy(), dg["y_surge_24h"].fillna(0).astype(int).to_numpy())[1] for _, dg in cal.groupby("district"))
    cal_y72_ev = sum(count_separate_events_district(dg["date"].to_numpy(), dg["y_surge_72h"].fillna(0).astype(int).to_numpy())[1] for _, dg in cal.groupby("district"))
    cal_y24_mo = int(cal.loc[cal["y_surge_24h"] == 1, "month"].nunique())
    cal_y72_mo = int(cal.loc[cal["y_surge_72h"] == 1, "month"].nunique())
    gate_24 = (cal_y24_pos >= 25) and (cal_y24_ev >= 5) and (cal_y24_mo >= 2)
    gate_72 = (cal_y72_pos >= 25) and (cal_y72_ev >= 5) and (cal_y72_mo >= 2)
    print(f"\n2024 CALIBRATION RELIABILITY GATE (>=25 pos, >=5 events, >=2 months):")
    print(f"  24h: pos={cal_y24_pos}, events={cal_y24_ev}, months={cal_y24_mo} -> {'PASS' if gate_24 else 'FAIL'}")
    print(f"  72h: pos={cal_y72_pos}, events={cal_y72_ev}, months={cal_y72_mo} -> {'PASS' if gate_72 else 'FAIL'}")

    # Verify V-05 / V-06 / V-08 on <=2025
    print("\n=== V-05 / V-06 / V-08 CHECKS (<=2025) ===")
    rwl_ext = pre26[pre26["river_rwl_z_max"].notna()]["river_rwl_z_max"]
    q_ext = pre26[pre26["river_q_z_max"].notna()]["river_q_z_max"]
    print(f"  river_rwl_z_max range <=2025: [{rwl_ext.min():.2f}, {rwl_ext.max():.2f}] (rows <-4: {int((rwl_ext<-4).sum())}, >12: {int((rwl_ext>12).sum())})")
    print(f"  river_q_z_max range <=2025:   [{q_ext.min():.2f}, {q_ext.max():.2f}]")
    dam_miss_spill = pre26[pre26["dam_storage_pct_max"].isna() & (pre26["year"] >= 2020)]["dam_spillway_sum"].notna().sum()
    dam_miss_tier = pre26[pre26["dam_storage_pct_max"].isna() & (pre26["year"] >= 2020)]["dam_alert_tier_max"].notna().sum()
    print(f"  V-05 check (dam_storage_pct_max is NaN -> valid spill={int(dam_miss_spill)}, valid tier={int(dam_miss_tier)})")
    wyn24 = pre26[(pre26["district"] == "Wayanad") & (pre26["date"] == "2024-12-23")][["dam_storage_pct_max", "dam_headroom_min_m", "dam_rule_headroom_min_m"]]
    print("  V-08 Wayanad 2024-12-23 headroom sample:", wyn24.to_dict("records"))


if __name__ == "__main__":
    main()
