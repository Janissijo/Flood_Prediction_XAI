"""
08_fetch_external_datasets.py
-----------------------------
Fetch & cache open, verifiable external datasets for Phase 2 (2018-2024) Kerala DDMA system:
1. Compute clean WGS84 14-district centroids from CWC + Kerala SW stations (and reproject kerala_districts.geojson if pyproj is available).
2. Fetch Open-Meteo ERA5-Land daily soil moisture (0-7, 7-28, 28-100, 100-255 cm) for 2018-2024 across all 14 districts.
3. Cache Kerala Dam Water Levels (18 KSEB + 20 Irrigation JSONs + live snapshots) from amith-vp/Kerala-Dam-Water-Levels.
4. Stream NWDP CWC Cauvery (Basin 009) manual hourly RWL (1991-2020 & 2021-2025), filtering strictly to State=='Kerala' & years 2018-2025.
"""

import json, os, time, urllib.request, io
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
DAMS_DIR = os.path.join(DATA, "dams_cache")
os.makedirs(os.path.join(DAMS_DIR, "kseb"), exist_ok=True)
os.makedirs(os.path.join(DAMS_DIR, "irrigation"), exist_ok=True)

def fetch_bytes(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def fetch_json(url, timeout=45):
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))

# 1. Clean WGS84 centroids from verified station coordinates
print("=== 1. Building clean WGS84 14-district centroids ===", flush=True)
dfs_st = [
    pd.read_csv(os.path.join(DATA, "river_discharge_manual_daily_cwc_kl_2001_2025.csv"), usecols=["Station", "District", "Latitude", "Longitude"]).dropna(),
    pd.read_csv(os.path.join(BASE, "audit_downloads", "nwdp", "rwl_tel_hr_kerala_sw_999_2021_2025.csv"), usecols=["Station", "District", "Latitude", "Longitude"]).dropna(),
]
df_coords = pd.concat(dfs_st, ignore_index=True).drop_duplicates("Station")
df_coords["District"] = (
    df_coords["District"].astype(str).str.strip().str.upper()
    .replace({"PALGHAT": "PALAKKAD", "TRICHUR": "THRISSUR"})
)
df_coords = df_coords[df_coords["Latitude"].between(8.0, 12.9) & df_coords["Longitude"].between(74.8, 77.6)]
med = df_coords.groupby("District")[["Latitude", "Longitude"]].median()

centroids = {
    dist.title(): {"lat": round(float(row["Latitude"]), 4), "lon": round(float(row["Longitude"]), 4)}
    for dist, row in med.iterrows()
}
assert len(centroids) == 14, f"Expected 14 districts, got {len(centroids)}"
centroids_path = os.path.join(DATA, "kerala_district_centroids.json")
with open(centroids_path, "w", encoding="utf-8") as f:
    json.dump(centroids, f, indent=2)
print("Saved WGS84 centroids:", centroids, flush=True)

# Optional: reproject kerala_districts.geojson from EPSG:7755 -> EPSG:4326 if pyproj exists
kl_geo_path = os.path.join(DATA, "kerala_districts.geojson")
kl_geo_4326 = os.path.join(DATA, "kerala_districts_wgs84.geojson")
try:
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:7755", "EPSG:4326", always_xy=True)
    with open(kl_geo_path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    def tx_coords(c):
        if isinstance(c[0], (int, float)):
            lon, lat = tr.transform(c[0], c[1])
            return [round(lon, 5), round(lat, 5)]
        return [tx_coords(x) for x in c]
    for feat in gj["features"]:
        feat["geometry"]["coordinates"] = tx_coords(feat["geometry"]["coordinates"])
    with open(kl_geo_4326, "w", encoding="utf-8") as f:
        json.dump(gj, f)
    print(f"Reprojected {kl_geo_4326} to EPSG:4326", flush=True)
except Exception as e:
    print(f"Skipping GeoJSON reprojection ({e})", flush=True)

# 2. Fetch Open-Meteo ERA5-Land soil moisture (2018-2024)
print("\n=== 2. Fetching Open-Meteo ERA5-Land Soil Moisture (2018-2024) ===", flush=True)
sm_out = os.path.join(DATA, "open_meteo_soil_weather_2018_2024.parquet")
records = []
for dname, c in sorted(centroids.items()):
    lat, lon = c["lat"], c["lon"]
    dist_rows = {}
    for s_dt, e_dt in [("2018-01-01", "2021-12-31"), ("2022-01-01", "2024-12-31")]:
        url_sm = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            f"&start_date={s_dt}&end_date={e_dt}"
            "&daily=soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean,"
            "soil_moisture_28_to_100cm_mean,soil_moisture_100_to_255cm_mean"
            "&models=era5_land&timezone=Asia/Kolkata"
        )
        for attempt in range(3):
            try:
                js = fetch_json(url_sm, timeout=60)
                dl = js["daily"]
                for i, dt in enumerate(dl["time"]):
                    dist_rows[dt] = {
                        "district": dname,
                        "date": dt,
                        "sm_0_7": dl["soil_moisture_0_to_7cm_mean"][i],
                        "sm_7_28": dl["soil_moisture_7_to_28cm_mean"][i],
                        "sm_28_100": dl["soil_moisture_28_to_100cm_mean"][i],
                        "sm_100_255": dl["soil_moisture_100_to_255cm_mean"][i],
                    }
                break
            except Exception as e:
                print(f"  Retry SM {dname} {s_dt}: {e}", flush=True)
                time.sleep(2)
        time.sleep(0.25)
    records.extend(dist_rows.values())
    print(f"  {dname}: {len(dist_rows)} days", flush=True)

df_sm = pd.DataFrame(records)
df_sm.to_parquet(sm_out, index=False)
print(f"Saved {sm_out} shape={df_sm.shape}", flush=True)

# 3. Fetch Kerala Dam Water Levels (amith-vp/Kerala-Dam-Water-Levels)
print("\n=== 3. Downloading Kerala Dam Water Levels cache ===", flush=True)
for fname in ["live.json", "irrigation_live.json"]:
    try:
        raw = fetch_bytes(f"https://raw.githubusercontent.com/amith-vp/Kerala-Dam-Water-Levels/main/{fname}", timeout=20)
        with open(os.path.join(DAMS_DIR, fname), "wb") as f:
            f.write(raw)
        print(f"  Saved {fname} ({len(raw)} bytes)", flush=True)
    except Exception as e:
        print(f"  Error {fname}: {e}", flush=True)

for folder, sub in [("historic_data", "kseb"), ("irrigation_historic_data", "irrigation")]:
    try:
        items = fetch_json(f"https://api.github.com/repos/amith-vp/Kerala-Dam-Water-Levels/contents/{folder}", timeout=20)
        for it in items:
            if it["name"].endswith(".json"):
                raw = fetch_bytes(it["download_url"], timeout=20)
                with open(os.path.join(DAMS_DIR, sub, it["name"]), "wb") as f:
                    f.write(raw)
        print(f"  Cached {len(items)} files in {sub}/", flush=True)
    except Exception as e:
        print(f"  Error {folder}: {e}", flush=True)

# 4. Stream NWDP CWC Cauvery (Basin 009) Manual Hourly RWL (Kerala 2018-2025)
print("\n=== 4. Downloading NWDP CWC Cauvery (Basin 009) Kerala RWL (2018-2025) ===", flush=True)
cwc009_urls = [
    ("1991_2020", "https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/3e9b3cde-9d04-4c58-af03-4d4a43cc661b/download/rwl_manual_hr_cwc_009_1991_2020.csv"),
    ("2021_2025", "https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/5af1557b-bbd3-4551-990c-6bea414b702e/download/rwl_manual_hr_cwc_009_2021_2025.csv"),
]
c009_out = os.path.join(DATA, "rwl_manual_hr_cwc_009_kerala_2018_2025.csv")
total_kept = 0
header_written = False
with open(c009_out, "w", encoding="utf-8", newline="") as out_f:
    for tag, url in cwc009_urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
                hdr = text_stream.readline()
                if not header_written:
                    out_f.write(hdr)
                    header_written = True
                kept_here = 0
                for line in text_stream:
                    if ",Kerala," in line:
                        if tag == "2021_2025" or any(y in line for y in ["-2018 ", "-2019 ", "-2020 "]):
                            out_f.write(line)
                            kept_here += 1
                total_kept += kept_here
                print(f"  Cauvery {tag}: kept {kept_here:,} Kerala rows", flush=True)
        except Exception as e:
            print(f"  Cauvery {tag} error: {e}", flush=True)

print(f"Saved {c009_out} total Kerala rows={total_kept:,}", flush=True)
