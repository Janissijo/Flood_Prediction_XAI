"""
13_build_unified_2018_2025.py
------------------------------
Build the clean, live-aligned, zero-leakage 2018-2025 Kerala DDMA Dataset:
- Rainfall & ET0: Open-Meteo historical daily (2018-2025) so offline train/val/test
  and Live Operations share exact precipitation physics (mismatched soil layers dropped).
- Rivers: Continuous CWC (Basin-031 + Basin-009 Cauvery) hourly RWL & daily Q (2018-2025)
  with documented station datum shifts & strict <=2021 baseline stats (no 2022-2025 leakage).
- Dams: 18 KSEB JSON caches (2020-2025) with decimal-typo & date repairs, extracting both
  storage/FRL headroom/spillway AND inflow/totalOutflow/net_inflow/ruleLevel headroom.
- Exports:
    * Data/phase2_1_unified_2018_2025.parquet
    * Data/phase2_1_norm_stats.json
    * Data/kerala_sensors_map.json (stations & dams for zoomed-in district map)
NOTE: Prints diagnostic checks ONLY for <=2022 so 2025 stays sealed until final evaluation.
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
    "Kottayam", "Kozhikode", "Malappuzha" if False else "Malappuram", "Palakkad",
    "Pathanamthitta", "Thiruvananthapuram", "Thrissur", "Wayanad"
]
TRAIN_END = "2021-12-31"

CWC_DATUM_CORRECTIONS = [
    {"station": "CWC:ADKASTHALA",      "rule": "val < 65.0",  "offset_m": +53.60, "note": "Align gauge height to ~91.7m datum"},
    {"station": "CWC:ARKKANNUR",       "rule": "val < 50.0",  "offset_m": +58.60, "note": "Align gauge height to ~82.4m datum"},
    {"station": "CWC:ARUVIPURAM",      "rule": "val < 45.0",  "offset_m": +86.20, "note": "Align gauge height to ~91.2m datum"},
    {"station": "CWC:CHAKKALAKUTH",    "rule": "val < 7.0",   "offset_m": +10.00, "note": "Add RL_of_zeroGauge (+10.0m)"},
    {"station": "CWC:KONDAZHY",        "rule": "val < 12.0",  "offset_m": +29.60, "note": "Align 2019 low-zero regime to ~30.0m"},
    {"station": "CWC:KOTTAPURAM",      "rule": "val < 8.0",   "offset_m": +14.30, "note": "Align 2019 low-zero regime to ~15.3m"},
    {"station": "CWC:KOTTATHARA",      "rule": "val < 100.0", "offset_m": +288.00,"note": "Add RL_of_zeroGauge (+288.0m MSL)"},
    {"station": "CWC:MANAKKAD",        "rule": "val < 15.0",  "offset_m": +32.00, "note": "Add RL_of_zeroGauge (+32.0m)"},
    {"station": "CWC:MANIKAL",         "rule": "val < 30.0",  "offset_m": +75.00, "note": "Add RL_of_zeroGauge (+75.0m)"},
    {"station": "CWC:MUTHANKERA",      "rule": "val < 100.0", "offset_m": +705.00,"note": "Add RL_of_zeroGauge (+705.0m MSL)"},
    {"station": "CWC:PALAKADAVU",      "rule": "date >= 2022-06-01", "offset_m": +4.10, "note": "Exact step change on 2022-06-01"},
    {"station": "CWC:PALLIPPADY",      "rule": "val < 10.0",  "offset_m": +19.00, "note": "Align low-zero hours (<10m)"},
    {"station": "CWC:POOKKAYAM",       "rule": "val < 15.0",  "offset_m": +29.00, "note": "Add RL_of_zeroGauge (+29.0m)"},
    {"station": "CWC:THOTTATHINKADAVU","rule": "val < 13.0",  "offset_m": +16.70, "note": "Align local depth to ~21.4m datum"},
    {"station": "CWC:VELLAIKADAVU",    "rule": "val < 45.0",  "offset_m": +82.80, "note": "Align gauge height to ~90.8m datum"},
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

print("1. Processing Open-Meteo 2018-2025 daily precipitation & ET0...", flush=True)
df_om = pd.read_parquet(os.path.join(DATA, "open_meteo_weather_2018_2025.parquet"))
df_om["district"] = df_om["district"].map(norm_dist)
df_om = df_om[df_om["district"].isin(DISTRICTS)].sort_values(["district", "date"]).drop_duplicates(["district", "date"]).reset_index(drop=True)

train_om = df_om[df_om["date"] <= TRAIN_END]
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
with open(os.path.join(DATA, "phase2_1_norm_stats.json"), "w", encoding="utf-8") as f:
    json.dump(norm_meta, f, indent=2)

print("2. Processing continuous CWC RWL & Discharge (2018-2025, fit <=2021)...", flush=True)
pd.DataFrame(CWC_DATUM_CORRECTIONS).to_csv(os.path.join(OUT_TBL, "station_datum_shifts.csv"), index=False)

rwl_col = "River Water Level Manual Hourly (meter)"
raw_rwl = pd.concat([
    pd.read_csv(os.path.join(DATA, fname), usecols=["Station", "District", "State", "Latitude", "Longitude", "Data Acquisition Time", rwl_col], low_memory=False)
    for fname in ["rwl_manual_hr_cwc_031_1991_2020.csv", "rwl_manual_hr_cwc_031_2021_2025.csv", "rwl_manual_hr_cwc_009_kerala_2018_2025.csv"]
], ignore_index=True)

raw_rwl = raw_rwl[raw_rwl["State"].astype(str).str.lower().str.contains("kerala", na=False)].copy()
raw_rwl["dt"] = pd.to_datetime(raw_rwl["Data Acquisition Time"], dayfirst=True, errors="coerce")
raw_rwl["val"] = pd.to_numeric(raw_rwl[rwl_col], errors="coerce")
raw_rwl = raw_rwl.dropna(subset=["dt", "val"])
raw_rwl["date"] = raw_rwl["dt"].dt.strftime("%Y-%m-%d")
raw_rwl = raw_rwl[raw_rwl["date"].between("2018-01-01", "2025-12-31")].copy()
raw_rwl["station_id"] = "CWC:" + raw_rwl["Station"].astype(str).str.strip().str.upper()
raw_rwl["district"] = raw_rwl["District"].map(norm_dist)
raw_rwl = raw_rwl[raw_rwl["district"].isin(DISTRICTS) & (~raw_rwl["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS))].copy()

corr_map = {r["station"]: r for r in CWC_DATUM_CORRECTIONS}
for sid, rule_info in corr_map.items():
    m = raw_rwl["station_id"] == sid
    if not m.any():
        continue
    rule, off = rule_info["rule"], rule_info["offset_m"]
    if rule.startswith("date >="):
        cutoff = rule.split(">=")[1].strip()
        raw_rwl.loc[m & (raw_rwl["date"] >= cutoff), "val"] += off
    else:
        thresh = float(rule.split("<")[1].strip())
        raw_rwl.loc[m & (raw_rwl["val"] < thresh), "val"] += off

# Compute spike-guard median STRICTLY on <=2021 (zero 2022-2025 leakage)
tr_rwl_med = raw_rwl[raw_rwl["date"] <= TRAIN_END].groupby("station_id")["val"].median()
raw_rwl["tr_med"] = raw_rwl["station_id"].map(tr_rwl_med)
raw_rwl = raw_rwl[raw_rwl["tr_med"].notna() & (raw_rwl["val"] >= -5.0) & (raw_rwl["val"] <= raw_rwl["tr_med"] + 18.0)].copy()

rwl_coords = raw_rwl.groupby(["station_id", "district"], as_index=False)[["Latitude", "Longitude"]].median()
df_rwl_daily = raw_rwl.groupby(["station_id", "district", "date"], as_index=False)["val"].agg(
    rwl_max=lambda x: float(np.percentile(x, 90)), rwl_mean="mean"
)

df_q = pd.read_csv(
    os.path.join(DATA, "river_discharge_manual_daily_cwc_kl_2001_2025.csv"),
    usecols=["Station", "District", "Latitude", "Longitude", "Data Acquisition Time", "Manual Daily River Water Discharge (m3/sec)"],
    low_memory=False,
)
df_q["dt"] = pd.to_datetime(df_q["Data Acquisition Time"], dayfirst=True, errors="coerce")
df_q = df_q.dropna(subset=["dt"])
df_q["date"] = df_q["dt"].dt.strftime("%Y-%m-%d")
df_q = df_q[df_q["date"].between("2018-01-01", "2025-12-31")]
df_q["station_id"] = "CWC:" + df_q["Station"].astype(str).str.strip().str.upper()
df_q["district"] = df_q["District"].map(norm_dist)
df_q["q_max"] = pd.to_numeric(df_q["Manual Daily River Water Discharge (m3/sec)"], errors="coerce")
df_q = df_q[df_q["district"].isin(DISTRICTS) & (~df_q["station_id"].isin(EXCLUDED_RESERVOIR_STATIONS)) & (df_q["q_max"] >= 0)]
q_coords = df_q.groupby(["station_id", "district"], as_index=False)[["Latitude", "Longitude"]].median()
df_q = df_q.groupby(["station_id", "district", "date"], as_index=False)["q_max"].max()

df_st = pd.merge(df_rwl_daily, df_q, on=["station_id", "district", "date"], how="outer")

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

print("3. Processing 18 KSEB dams with typo/date fixes & inflow/outflow/rule features...", flush=True)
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
    if s in ("", "-", "NA", "null"): return np.nan
    try: return float(s)
    except Exception: return np.nan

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
dam_map_points = []
for p in sorted(glob.glob(os.path.join(DAMS_DIR, "kseb", "*.json"))):
    dkey = os.path.splitext(os.path.basename(p))[0]
    if dkey not in DAM_TO_DISTRICTS:
        continue
    obj = json.load(open(p, encoding="utf-8"))
    frl = to_num(obj.get("FRL"))
    rule_lvl = to_num(obj.get("ruleLevel"))
    blue, orange, red = to_num(obj.get("blueLevel")), to_num(obj.get("orangeLevel")), to_num(obj.get("redLevel"))
    if pd.notna(obj.get("latitude")) and pd.notna(obj.get("longitude")):
        dam_map_points.append({
            "name": obj.get("name", dkey.replace("_", " ")),
            "kind": "KSEB Dam",
            "lat": round(float(obj["latitude"]), 5),
            "lon": round(float(obj["longitude"]), 5),
            "districts": DAM_TO_DISTRICTS[dkey],
        })

    for row in obj.get("data", []):
        iso = parse_dam_date(row.get("date"))
        if not iso or not ("2018-01-01" <= iso <= "2025-12-31"):
            continue
        wl = to_num(row.get("waterLevel"))
        if pd.notna(wl):
            # Repair Anathode missing-decimal keying typo (97343.00 -> 973.43)
            if dkey == "Anathode" and wl > 2000.0:
                wl = wl / 100.0
            # Filter out remaining decimal-shift / 0.0 keying errors relative to known FRL
            if pd.notna(frl) and (wl <= 10.0 or wl > frl + 25.0 or wl < frl - 95.0):
                wl = np.nan

        spct = to_num(row.get("storagePercentage"))
        if pd.notna(spct) and (spct < 0.0 or spct > 110.0):
            spct = np.nan

        inflow = to_num(row.get("inflow"))
        tot_out = to_num(row.get("totalOutflow"))
        spill = to_num(row.get("spillwayRelease"))
        if pd.notna(inflow) and (inflow < 0.0 or inflow > 15000.0): inflow = np.nan
        if pd.notna(tot_out) and (tot_out < 0.0 or tot_out > 15000.0): tot_out = np.nan
        if pd.notna(spill) and (spill < 0.0 or spill > 15000.0): spill = np.nan

        headroom = (frl - wl) if (pd.notna(frl) and pd.notna(wl)) else np.nan
        rule_hr = (rule_lvl - wl) if (pd.notna(rule_lvl) and pd.notna(wl)) else np.nan
        net_in = (inflow - tot_out) if (pd.notna(inflow) and pd.notna(tot_out)) else np.nan

        tier = 0
        if pd.notna(wl):
            if pd.notna(red) and wl >= red: tier = 3
            elif pd.notna(orange) and wl >= orange: tier = 2
            elif pd.notna(blue) and wl >= blue: tier = 1

        for dist in DAM_TO_DISTRICTS[dkey]:
            dam_daily.append({
                "date": iso, "district": dist,
                "dam_storage_pct": spct,
                "dam_headroom_m": headroom,
                "dam_rule_headroom_m": rule_hr,
                "dam_alert_tier": tier,
                "dam_spillway": spill if pd.notna(spill) else 0.0,
                "dam_inflow": inflow,
                "dam_outflow": tot_out,
                "dam_net_inflow": net_in,
            })

df_dam = pd.DataFrame(dam_daily).groupby(["date", "district"], as_index=False).agg(
    dam_storage_pct_max=("dam_storage_pct", "max"),
    dam_headroom_min_m=("dam_headroom_m", "min"),
    dam_rule_headroom_min_m=("dam_rule_headroom_m", "min"),
    dam_alert_tier_max=("dam_alert_tier", "max"),
    dam_spillway_sum=("dam_spillway", "sum"),
    dam_inflow_max=("dam_inflow", "max"),
    dam_outflow_sum=("dam_outflow", "sum"),
    dam_net_inflow_max=("dam_net_inflow", "max"),
)

# Save sensors map JSON for Streamlit zoomed-in district map
all_st_coords = pd.concat([
    rwl_coords[rwl_coords["station_id"].isin(valid_rwl_st)].assign(kind="CWC River Level"),
    q_coords[q_coords["station_id"].isin(valid_q_st)].assign(kind="CWC Discharge"),
], ignore_index=True)
all_st_coords = all_st_coords.groupby(["station_id", "district"], as_index=False).agg(
    lat=("Latitude", "median"), lon=("Longitude", "median"), kind=("kind", lambda x: " & ".join(sorted(set(x))))
)
station_points = [
    {
        "name": r["station_id"].replace("CWC:", ""),
        "kind": r["kind"],
        "lat": round(float(r["lat"]), 5),
        "lon": round(float(r["lon"]), 5),
        "districts": ["Alappuzha", "Pathanamthitta"] if ("CWC:" + r["station_id"].replace("CWC:", "")) in ptm_up else [r["district"]],
    }
    for _, r in all_st_coords.iterrows()
    if pd.notna(r["lat"]) and pd.notna(r["lon"])
]
with open(os.path.join(DATA, "kerala_sensors_map.json"), "w", encoding="utf-8") as f:
    json.dump({"stations": station_points, "dams": dam_map_points}, f, indent=2)

print("4. Attaching clean labels (2018-2025 CWC surges + 2018-2023 IFI/KSDMA)...", flush=True)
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
    if d2 is None or d2 < d1: d2 = d1
    if d1.year < 2018 or d1.year > 2023 or (d2 - d1).days > 21: continue
    dist_str = str(r.get("Districts", ""))
    if dist_str.lower() == "nan" or not dist_str.strip(): continue
    for raw_d in dist_str.split(","):
        nd = norm_dist(raw_d)
        if nd in DISTRICTS:
            cur = d1
            while cur <= d2:
                ifi_event_set.add((cur.strftime("%Y-%m-%d"), nd))
                cur += datetime.timedelta(days=1)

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

s1 = master.groupby("district")["is_river_surge_today"].shift(-1)
s2 = master.groupby("district")["is_river_surge_today"].shift(-2)
s3 = master.groupby("district")["is_river_surge_today"].shift(-3)
master["y_surge_24h"] = s1
master["y_surge_72h"] = ((s1 == 1) | (s2 == 1) | (s3 == 1)).astype(float)
master.loc[s1.isna() | s2.isna() | s3.isna(), "y_surge_72h"] = np.nan

h1 = master.groupby("district")["any_flood_or_surge_today"].shift(-1)
h2 = master.groupby("district")["any_flood_or_surge_today"].shift(-2)
h3 = master.groupby("district")["any_flood_or_surge_today"].shift(-3)
master["y_hazard_72h"] = ((h1 == 1) | (h2 == 1) | (h3 == 1)).astype(float)
master.loc[h1.isna() | h2.isna() | h3.isna(), "y_hazard_72h"] = np.nan
# Mark 2024-2025 IFI-less y_hazard_72h honestly: keep raw column but set y_hazard_72h_valid = (year <= 2023)
master.loc[master["year"] >= 2024, "y_hazard_72h"] = np.nan

out_pq = os.path.join(DATA, "phase2_1_unified_2018_2025.parquet")
master.to_parquet(out_pq, index=False)
print(f"Saved {out_pq} shape={master.shape}")
print("Checks on <=2022 ONLY (2025 kept sealed):")
print(master[master["year"] <= 2022].groupby("year")[["is_river_surge_today", "y_surge_24h", "y_surge_72h", "y_hazard_72h"]].sum().astype(int).to_string())
print("Cleaned KSEB Dam Headroom & Inflow stats (2020-2022):")
print(master[master["year"] <= 2022][["dam_storage_pct_max", "dam_headroom_min_m", "dam_rule_headroom_min_m", "dam_inflow_max", "dam_net_inflow_max"]].describe().round(2).to_string())
