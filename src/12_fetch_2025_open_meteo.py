"""
12_fetch_2025_open_meteo.py
----------------------------
Fetch Open-Meteo daily precipitation & ET0 for 2018-2025 across all 14 Kerala districts
(reuses 2018-2024 from open_meteo_soil_weather_2018_2024.parquet and appends 2025 ONLY
from archive-api.open-meteo.com so training/validation/2025-test rainfall shares 1:1 API physics).
Does NOT touch any 2025 river target labels.
"""

import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
centroids = json.load(open(os.path.join(DATA, "kerala_district_centroids.json"), encoding="utf-8"))

def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def fetch_2025(dname, lat, lon):
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
        "&start_date=2025-01-01&end_date=2025-12-31"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&timezone=Asia/Kolkata"
    )
    js = None
    for att in range(4):
        try:
            js = fetch_json(url, timeout=30)
            break
        except Exception as e:
            time.sleep(1.5 * (att + 1))
    if js is None:
        raise RuntimeError(f"Failed Open-Meteo 2025 fetch for {dname}")
    dl = js["daily"]
    return [
        {
            "district": dname,
            "date": dt,
            "era5_precip": dl["precipitation_sum"][i],
            "era5_et0": dl["et0_fao_evapotranspiration"][i],
        }
        for i, dt in enumerate(dl["time"])
    ]

df_old = pd.read_parquet(os.path.join(DATA, "open_meteo_soil_weather_2018_2024.parquet"))
df_old = df_old[["district", "date", "era5_precip", "era5_et0"]].copy()

print("Fetching Open-Meteo 2025 precipitation & ET0 for 14 districts...", flush=True)
rows_2025 = []
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(fetch_2025, d, c["lat"], c["lon"]) for d, c in sorted(centroids.items())]
    for fut in as_completed(futs):
        rows_2025.extend(fut.result())

df_2025 = pd.DataFrame(rows_2025)
df_all = pd.concat([df_old, df_2025], ignore_index=True)
df_all = df_all.sort_values(["district", "date"]).drop_duplicates(["district", "date"]).reset_index(drop=True)

# Fill rare missing ET0 or precip cleanly with 0 / 3.5 fallback check report
print("Missingness before fill:")
print(df_all.isna().sum().to_string())
df_all["era5_precip"] = df_all["era5_precip"].fillna(0.0)
df_all["era5_et0"] = df_all["era5_et0"].fillna(3.5)

out_pq = os.path.join(DATA, "open_meteo_weather_2018_2025.parquet")
df_all.to_parquet(out_pq, index=False)
print(f"Saved {out_pq}: shape={df_all.shape}, min={df_all['date'].min()}, max={df_all['date'].max()}")
