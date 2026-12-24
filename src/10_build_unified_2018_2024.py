"""
10_build_unified_2018_2024.py
------------------------------
Build the unified, zero-leakage 2018-2024 Kerala Flood & DDMA Dataset:
- Uses continuous CWC (Basin-031 + Basin-009 Cauvery) hourly RWL and daily Discharge (Q)
  across all 7 years (excludes Kerala SW telemetry due to 2023 blackout and ultrasonic
  air-gap polarity inversions, and excludes CWC reservoir elevation gauges).
- Replaces heuristic regime resets with a documented, auditable per-station datum offset
  table (outputs/tables/station_datum_shifts.csv) plus isolated hourly typo filtering,
  preserving multi-day flood crests (e.g., Pathanamthitta Aug 15-20, 2018).
- Fits ALL normalization stats (rain, ERA5-Land SM, CWC Q, AND CWC RWL) strictly on
  2018-2021 (TRAIN_END) — zero 2022-2024 leakage.
- Saves per-district normalization metadata to Data/phase2_norm_stats.json for clean UI use.
"""

import datetime, glob, json, os, re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
DAMS_DIR = os.path.join(DATA, "dams_cache")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
os.makedirs(OUT_TBL, exist_ok=True)

DISTRICTS = [
    "Alappuzha", "Ernakulam", "Idukki", "Kannur", "Kasaragod", "Kollam",
    "Kottayam", "Kozhikode", "Malappuram", "Palakkad", "Pathanamthitta",
    "Thiruvananthapuram", "Thrissur", "Wayanad"
]

TRAIN_END = "2021-12-31"

# Documented CWC datum corrections verified directly from raw CWC hourly series (2018-2024):
# Each entry aligns arbitrary-100m / missing-RL_of_zeroGauge regimes to a single station datum
# without altering any gradual flood wave (minimum regime jump >= 10m except PALAKADAVU fixed by date).
CWC_DATUM_CORRECTIONS = [
    {"station": "CWC:ADKASTHALA",      "rule": "val < 65.0",  "offset_m": +53.60, "note": "Align 2023-24 gauge height (~38.1m) to 2018-22 datum (~91.7m)"},
    {"station": "CWC:ARKKANNUR",       "rule": "val < 50.0",  "offset_m": +58.60, "note": "Align 2022-24 gauge height (~23.8m) to 2018-21 datum (~82.4m)"},
    {"station": "CWC:ARUVIPURAM",      "rule": "val < 45.0",  "offset_m": +86.20, "note": "Align 2021-24 gauge height (~5.0m) to 2018-20 datum (~91.2m)"},
    {"station": "CWC:CHAKKALAKUTH",    "rule": "val < 7.0",   "offset_m": +10.00, "note": "Add RL_of_zeroGauge (+10.0m) where omitted"},
    {"station": "CWC:KONDAZHY",        "rule": "val < 12.0",  "offset_m": +29.60, "note": "Align 2019 low-zero regime (~0.4m) to 2020-24 datum (~30.0m)"},
    {"station": "CWC:KOTTAPURAM",      "rule": "val < 8.0",   "offset_m": +14.30, "note": "Align 2019 low-zero regime (~1.0m) to 2020-24 datum (~15.3m)"},
    {"station": "CWC:KOTTATHARA",      "rule": "val < 100.0", "offset_m": +288.00,"note": "Add RL_of_zeroGauge (+288.0m MSL) where omitted in 2018"},
    {"station": "CWC:MANAKKAD",        "rule": "val < 15.0",  "offset_m": +32.00, "note": "Add RL_of_zeroGauge (+32.0m) where omitted in 2019"},
    {"station": "CWC:MANIKAL",         "rule": "val < 30.0",  "offset_m": +75.00, "note": "Add RL_of_zeroGauge (+75.0m) where omitted in 2024"},
    {"station": "CWC:MUTHANKERA",      "rule": "val < 100.0", "offset_m": +705.00,"note": "Add RL_of_zeroGauge (+705.0m MSL) where omitted on 2018-06-01"},
    {"station": "CWC:PALAKADAVU",      "rule": "date >= 2022-06-01", "offset_m": +4.10, "note": "Exact step change on 2022-06-01 (5.25m -> 1.08m)"},
    {"station": "CWC:PALLIPPADY",      "rule": "val < 10.0",  "offset_m": +19.00, "note": "Align rare low-zero hours (<10m) to 20.3m datum"},
    {"station": "CWC:POOKKAYAM",       "rule": "val < 15.0",  "offset_m": +29.00, "note": "Add RL_of_zeroGauge (+29.0m) where omitted"},
    {"station": "CWC:THOTTATHINKADAVU","rule": "val < 13.0",  "offset_m": +16.70, "note": "Align local depth (~4.7m) to ~21.4m datum"},
    {"station": "CWC:VELLAIKADAVU",    "rule": "val < 45.0",  "offset_m": +82.80, "note": "Align 2022-24 gauge height (~8.0m) to 2018-21 datum (~90.8m)"},
]
EXCLUDED_RESERVOIR_STATIONS = {"CWC:IDAMALAYAR RESERVOIR", "CWC:IDUKKI (EB)/IDUKKI ARCH RESERVOIR"}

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

def parse_doy_date(d_str):
    parts = str(d_str).strip().split("-")
    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    try:
        return datetime.date(y, m, d).strftime("%Y-%m-%d")
    except ValueError:
        return (datetime.date(y, 1, 1) + datetime.timedelta(days=d - 1)).strftime("%Y-%m-%d")

# 1. CHIRPS 2018-2024
print("1. Cleaning CHIRPS 2018-2024...", flush=True)
df_chirps = pd.read_csv(os.path.join(DATA, "kerala_districts_daily_chirps_2018_2024_real.csv"))
df_chirps["date"] = [parse_doy_date(x) for x in df_chirps["date"]]
df_chirps["district"] = df_chirps["district"].map(norm_dist)
df_chirps = df_chirps[df_chirps["district"].isin(DISTRICTS)].sort_values(["district", "date"]).drop_duplicates(["district", "date"]).reset_index(drop=True)

train_ch = df_chirps[df_chirps["date"] <= TRAIN_END]
rain_stats = train_ch.groupby("district")["precipitation"].agg(["mean", "std"]).to_dict("index")

ch_parts = []
for d, grp in df_chirps.groupby("district", sort=False):
    grp = grp.sort_values("date").copy()
    r = grp["precipitation"].astype(float)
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
    ch_parts.append(grp)
df_chirps = pd.concat(ch_parts, ignore_index=True)

# 2. Open-Meteo ERA5-Land Soil Moisture + ET0
print("2. Loading Open-Meteo ERA5-Land Soil Moisture (2018-2024)...", flush=True)
df_sm = pd.read_parquet(os.path.join(DATA, "open_meteo_soil_weather_2018_2024.parquet"))
df_sm["district"] = df_sm["district"].map(norm_dist)
df_sm = df_sm.sort_values(["district", "date"]).reset_index(drop=True)

train_sm = df_sm[df_sm["date"] <= TRAIN_END]
sm_stats = train_sm.groupby("district")["sm_28_100"].agg(["mean", "std"]).to_dict("index")
sm_deep_stats = train_sm.groupby("district")["sm_100_255"].agg(["mean", "std"]).to_dict("index")

sm_parts = []
for d, grp in df_sm.groupby("district", sort=False):
    grp = grp.sort_values("date").copy()
    grp["sm_root_zscore"] = (grp["sm_28_100"] - sm_stats[d]["mean"]) / max(float(sm_stats[d]["std"]), 1e-4)
    grp["sm_deep_zscore"] = (grp["sm_100_255"] - sm_deep_stats[d]["mean"]) / max(float(sm_deep_stats[d]["std"]), 1e-4)
    grp["sm_surface_rise_3d"] = grp["sm_0_7"] - grp["sm_0_7"].shift(3)
    grp["sm_root_rise_3d"] = grp["sm_28_100"] - grp["sm_28_100"].shift(3)
    sm_parts.append(grp)
df_sm = pd.concat(sm_parts, ignore_index=True)

# Save normalization parameters for UI consistency
norm_meta = {
    d: {
        "rain_mean": float(rain_stats[d]["mean"]),
        "rain_std": max(float(rain_stats[d]["std"]), 1e-4),
        "sm_root_mean": float(sm_stats[d]["mean"]),
        "sm_root_std": max(float(sm_stats[d]["std"]), 1e-4),
        "sm_deep_mean": float(sm_deep_stats[d]["mean"]),
        "sm_deep_std": max(float(sm_deep_stats[d]["std"]), 1e-4),
    }
    for d in DISTRICTS
}
with open(os.path.join(DATA, "phase2_norm_stats.json"), "w", encoding="utf-8") as f:
    json.dump(norm_meta, f, indent=2)

# 3. Continuous CWC River Gauges (Basin-031 + Basin-009 Cauvery) with Documented Datum Offsets
print("3. Processing continuous CWC RWL & Discharge (2018-2024)...", flush=True)
pd.DataFrame(CWC_DATUM_CORRECTIONS).to_csv(os.path.join(OUT_TBL, "station_datum_shifts.csv"), index=False)

rwl_col = "River Water Level Manual Hourly (meter)"
raw_rwl = pd.concat([
    pd.read_csv(os.path.join(DATA, fname), usecols=["Station", "District", "State", "Data Acquisition Time", rwl_col], low_memory=False)
    for fname in ["rwl_manual_hr_cwc_031_1991_2020.csv", "rwl_manual_hr_cwc_031_2021_2025.csv", "rwl_manual_hr_cwc_009_kerala_2018_2025.csv"]
], ignore_index=True)

raw_rwl = raw_rwl[raw_rwl["State"].astype(str).str.lower().str.contains("kerala", na=False)].copy()
raw_rwl["dt"] = pd.to_datetime(raw_rwl["Data Acquisition Time"], dayfirst=True, errors="coerce")
raw_rwl["val"] = pd.to_numeric(raw_rwl[rwl_col], errors="coerce")
raw_rwl = raw_rwl.dropna(subset=["dt", "val"])
raw_rwl["date"] = raw_rwl["dt"].dt.strftime("%Y-%m-%d")
raw_rwl = raw_rwl[raw_rwl["date"].between("2018-01-01", "2024-12-31")].copy()
raw_rwl["station_id"] = "CWC:" + raw_rwl["Station"].astype(str).str.strip().str.upper()
raw_rwl["district"] = raw_rwl["District"].map(norm_dist)
raw_rwl = raw_rwl[raw_rwl["district"].isin(DISTRICTS) & (~raw_rwl["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS))].copy()

# Apply documented datum alignments
corr_map = {r["station"]: r for r in CWC_DATUM_CORRECTIONS}
for sid, rule_info in corr_map.items():
    m = raw_rwl["station_id"] == sid
    if not m.any():
        continue
    rule = rule_info["rule"]
    off = rule_info["offset_m"]
    if rule.startswith("date >="):
        cutoff = rule.split(">=")[1].strip()
        raw_rwl.loc[m & (raw_rwl["date"] >= cutoff), "val"] += off
    else:
        thresh = float(rule.split("<")[1].strip())
        raw_rwl.loc[m & (raw_rwl["val"] < thresh), "val"] += off

# Reject ONLY blatant decimal/keying typo spikes (> median + 18m or < -5m) and use daily 90th-pct
# so single-hour keying errors cannot corrupt a day while real >=3h flood crests stay intact.
st_med = raw_rwl.groupby("station_id")["val"].transform("median")
raw_rwl = raw_rwl[(raw_rwl["val"] >= -5.0) & (raw_rwl["val"] <= st_med + 18.0)].copy()

df_rwl_daily = raw_rwl.groupby(["station_id", "district", "date"], as_index=False)["val"].agg(
    rwl_max=lambda x: float(np.percentile(x, 90)), rwl_mean="mean"
)

# CWC Daily Discharge (m3/sec)
df_q = pd.read_csv(
    os.path.join(DATA, "river_discharge_manual_daily_cwc_kl_2001_2025.csv"),
    usecols=["Station", "District", "Data Acquisition Time", "Manual Daily River Water Discharge (m3/sec)"],
    low_memory=False,
)
df_q["dt"] = pd.to_datetime(df_q["Data Acquisition Time"], dayfirst=True, errors="coerce")
df_q = df_q.dropna(subset=["dt"])
df_q["date"] = df_q["dt"].dt.strftime("%Y-%m-%d")
df_q = df_q[df_q["date"].between("2018-01-01", "2024-12-31")]
df_q["station_id"] = "CWC:" + df_q["Station"].astype(str).str.strip().str.upper()
df_q["district"] = df_q["District"].map(norm_dist)
df_q["q_max"] = pd.to_numeric(df_q["Manual Daily River Water Discharge (m3/sec)"], errors="coerce")
df_q = df_q[df_q["district"].isin(DISTRICTS) & (~df_q["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS)) & (df_q["q_max"] >= 0)]
df_q = df_q.groupby(["station_id", "district", "date"], as_index=False)["q_max"].max()

df_st = pd.merge(df_rwl_daily, df_q, on=["station_id", "district", "date"], how="outer")

# Strict 2018-2021 training baseline for BOTH RWL and Q (>= 90 training days)
tr_st = df_st[df_st["date"] <= TRAIN_END]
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
        tr_r = grp.loc[grp["date"] <= TRAIN_END, "rwl_max"].dropna()
        mu_r, sd_r = float(tr_r.mean()), max(float(tr_r.std()), 0.15)
        grp["rwl_z"] = (grp["rwl_max"] - mu_r) / sd_r
        grp["rwl_rise_1d"] = np.where(d1_gap == 1, grp["rwl_z"].diff(1), np.nan)
        grp["rwl_rise_3d"] = np.where(d3_gap <= 4, grp["rwl_z"].diff(3), np.nan)
    else:
        grp["rwl_z"] = grp["rwl_rise_1d"] = grp["rwl_rise_3d"] = np.nan

    if sid in valid_q_st:
        tr_q = grp.loc[grp["date"] <= TRAIN_END, "q_max"].dropna()
        mu_q, sd_q = float(tr_q.mean()), max(float(tr_q.std()), 0.5)
        grp["q_z"] = (grp["q_max"] - mu_q) / sd_q
        grp["q_rise_1d"] = np.where(d1_gap == 1, grp["q_z"].diff(1), np.nan)
        grp["q_rise_3d"] = np.where(d3_gap <= 4, grp["q_z"].diff(3), np.nan)
    else:
        grp["q_z"] = grp["q_rise_1d"] = grp["q_rise_3d"] = np.nan

    st_norm_parts.append(grp)

df_st_norm = pd.concat(st_norm_parts, ignore_index=True)

# Verify Pathanamthitta Aug 13-22, 2018 is intact!
ptm_check = df_st_norm[(df_st_norm["district"] == "Pathanamthitta") & (df_st_norm["date"].between("2018-08-14", "2018-08-21"))]
print("  Pathanamthitta Aug 14-21, 2018 peak Z-scores:")
print(ptm_check.groupby("date")[["rwl_z", "q_z"]].max().round(2).to_string())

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

# 4. KSEB 18 Major Dams
print("\n4. Processing 18 KSEB dam storage & headroom...", flush=True)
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

def to_num(v):
    if v is None: return np.nan
    s = str(v).replace("%", "").strip()
    if s in ("", "-"): return np.nan
    try: return float(s)
    except Exception: return np.nan

dam_daily = []
for p in sorted(glob.glob(os.path.join(DAMS_DIR, "kseb", "*.json"))):
    dkey = os.path.splitext(os.path.basename(p))[0]
    if dkey not in DAM_TO_DISTRICTS: continue
    obj = json.load(open(p, encoding="utf-8"))
    frl = to_num(obj.get("FRL"))
    blue, orange, red = to_num(obj.get("blueLevel")), to_num(obj.get("orangeLevel")), to_num(obj.get("redLevel"))
    for row in obj.get("data", []):
        dt_str = str(row.get("date", "")).strip()
        if not re.match(r"^\d{2}\.\d{2}\.\d{4}$", dt_str): continue
        iso = f"{dt_str[6:10]}-{dt_str[3:5]}-{dt_str[0:2]}"
        if not ("2018-01-01" <= iso <= "2024-12-31"): continue
        wl, spct, spill = to_num(row.get("waterLevel")), to_num(row.get("storagePercentage")), to_num(row.get("spillwayRelease"))
        headroom = (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan
        tier = 0
        if pd.notna(wl):
            if pd.notna(red) and wl >= red: tier = 3
            elif pd.notna(orange) and wl >= orange: tier = 2
            elif pd.notna(blue) and wl >= blue: tier = 1
        for dist in DAM_TO_DISTRICTS[dkey]:
            dam_daily.append({
                "date": iso, "district": dist, "dam_storage_pct": spct,
                "dam_headroom_m": headroom, "dam_alert_tier": tier,
                "dam_spillway": spill if pd.notna(spill) else 0.0,
            })

df_dam = pd.DataFrame(dam_daily).groupby(["date", "district"], as_index=False).agg(
    dam_storage_pct_max=("dam_storage_pct", "max"),
    dam_storage_pct_mean=("dam_storage_pct", "mean"),
    dam_headroom_min_m=("dam_headroom_m", "min"),
    dam_alert_tier_max=("dam_alert_tier", "max"),
    dam_spillway_sum=("dam_spillway", "sum"),
)

# 5. Reported Flood Events (KSDMA 2018/19/21 + IFI v3 non-landslide-only)
print("5. Building clean Reported Flood Events...", flush=True)
df_gt_old = pd.read_csv(os.path.join(DATA, "ground_truth_labels_2018_2019_2021_FINAL_v1.csv"))
df_gt_old["district"] = df_gt_old["district"].map(norm_dist)
ksdma_pos = df_gt_old[df_gt_old["ground_truth_risk"] >= 1][["date", "district", "ground_truth_risk"]].copy()

df_ifi = pd.read_csv(os.path.join(BASE, "audit_downloads", "external", "ifi", "India_Flood_Inventory_v3.csv"), low_memory=False)
kl_ifi = df_ifi[df_ifi["State"].astype(str).str.contains("Kerala", case=False, na=False)].copy()

def parse_ifi_date(s):
    s = str(s).strip().split()[0]
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%m-%d-%Y"):
        try: return datetime.datetime.strptime(s, fmt).date()
        except ValueError: continue
    return None

ifi_event_set = set()
for _, r in kl_ifi.iterrows():
    cause = str(r.get("Main Cause", "")).lower()
    if ("landslide" in cause or "landslip" in cause) and ("flood" not in cause):
        continue
    d1, d2 = parse_ifi_date(r.get("Start Date")), parse_ifi_date(r.get("End Date"))
    if d1 is None: continue
    if d2 is None or d2 < d1:
        s1 = str(r.get("Start Date")).strip().split()[0]
        try:
            alt = datetime.datetime.strptime(s1, "%m-%d-%Y").date()
            d1, d2 = (alt, d2) if (d2 and alt <= d2) else (d1, d1)
        except Exception:
            d2 = d1
    if d1.year < 2018 or d1.year > 2024 or (d2 - d1).days > 21: continue
    dist_str = str(r.get("Districts", ""))
    if dist_str.lower() == "nan" or not dist_str.strip(): continue
    for raw_d in dist_str.split(","):
        nd = norm_dist(raw_d)
        if nd in DISTRICTS:
            cur = d1
            while cur <= d2:
                ifi_event_set.add((cur.strftime("%Y-%m-%d"), nd))
                cur += datetime.timedelta(days=1)

# 6. Merge Full Panel
df_topo = pd.read_csv(os.path.join(DATA, "kerala_districts_fixed_topographic_features.csv"))
df_topo["district"] = df_topo["ADM2_NAME"].map(norm_dist)
df_topo = df_topo[["district", "elevation", "slope", "hand", "twi"]]

master = pd.merge(df_chirps, df_sm, on=["district", "date"], how="left")
master = pd.merge(master, df_rv, on=["date", "district"], how="left")
master = pd.merge(master, df_dam, on=["date", "district"], how="left")
master = pd.merge(master, df_topo, on="district", how="left")

master["water_balance_1d"] = master["rain_1d"] - master["era5_et0"].fillna(3.5)
master["saturation_x_burst"] = master["sm_root_zscore"].clip(lower=0) * master["rain_3d_sum"]
master["dam_feed_active"] = master["dam_storage_pct_max"].notna().astype(int)
master["active_rwl_gauges"] = master["active_rwl_gauges"].fillna(0).astype(int)
master["active_q_gauges"] = master["active_q_gauges"].fillna(0).astype(int)
master["has_river_sensor"] = ((master["active_rwl_gauges"] + master["active_q_gauges"]) > 0).astype(int)

q_hit = master["river_q_z_max"].fillna(-99) >= 2.0
rwl_hit = (master["river_rwl_z_max"].fillna(-99) >= 2.5) & (master["rain_7d_sum"] >= 50.0)
master["surge_source"] = np.where(q_hit & rwl_hit, "both", np.where(q_hit, "q_only", np.where(rwl_hit, "rwl_only", "none")))
master["is_river_surge_today"] = (q_hit | rwl_hit).astype(int)

ksdma_map = {(r["date"], r["district"]): int(r["ground_truth_risk"]) for _, r in ksdma_pos.iterrows()}
master["ksdma_risk_today"] = [ksdma_map.get((dt, d), 0) for dt, d in zip(master["date"], master["district"])]
master["ifi_flood_today"] = [1 if (dt, d) in ifi_event_set else 0 for dt, d in zip(master["date"], master["district"])]
master["any_flood_or_surge_today"] = (
    (master["is_river_surge_today"] == 1) | (master["ksdma_risk_today"] >= 1) | (master["ifi_flood_today"] == 1)
).astype(int)

master = master.sort_values(["district", "date"]).reset_index(drop=True)
master["year"] = pd.to_datetime(master["date"]).dt.year
master["month"] = pd.to_datetime(master["date"]).dt.month
doy = pd.to_datetime(master["date"]).dt.dayofyear
master["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
master["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

for col_src, pref in [("is_river_surge_today", "y_surge"), ("any_flood_or_surge_today", "y_hazard")]:
    s1 = master.groupby("district")[col_src].shift(-1)
    s2 = master.groupby("district")[col_src].shift(-2)
    s3 = master.groupby("district")[col_src].shift(-3)
    master[f"{pref}_24h"] = s1
    master[f"{pref}_72h"] = ((s1 == 1) | (s2 == 1) | (s3 == 1)).astype(float)
    master.loc[s1.isna() | s2.isna() | s3.isna(), f"{pref}_72h"] = np.nan

out_pq = os.path.join(DATA, "phase2_unified_2018_2024.parquet")
master.to_parquet(out_pq, index=False)
print(f"\nSaved {out_pq} shape={master.shape}", flush=True)
print("\nSurge label source breakdown in 2023-2024 Test:")
print(master[master["year"].isin([2023, 2024])]["surge_source"].value_counts().to_string())
print("\nYearly positives:")
print(master.groupby("year")[["is_river_surge_today", "ksdma_risk_today", "ifi_flood_today", "y_surge_24h", "y_surge_72h", "y_hazard_72h"]].sum().astype(int).to_string())
print("\nCleaned RWL Z-score summary:")
print(master["river_rwl_z_max"].describe().round(3).to_string())
