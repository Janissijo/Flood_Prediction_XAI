"""
09_fetch_open_meteo_2018_2024.py
--------------------------------
Fetch Open-Meteo ERA5-Land daily soil moisture (0-7, 7-28, 28-100, 100-255 cm)
and ERA5 precipitation + ET0 for all 14 Kerala districts across 2018-2024.
Uses small 1-district x 1-year calls with ThreadPoolExecutor(3) and checkpointing.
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

def fetch_dist_year(dname, lat, lon, yr):
    s_dt, e_dt = f"{yr}-01-01", f"{yr}-12-31"
    url_sm = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
        f"&start_date={s_dt}&end_date={e_dt}"
        "&daily=soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean,"
        "soil_moisture_28_to_100cm_mean,soil_moisture_100_to_255cm_mean"
        "&models=era5_land&timezone=Asia/Kolkata"
    )
    js_sm = None
    for att in range(4):
        try:
            js_sm = fetch_json(url_sm, timeout=25)
            break
        except Exception as e:
            time.sleep(1.5 * (att + 1))
    if js_sm is None:
        return []

    url_et = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
        f"&start_date={s_dt}&end_date={e_dt}"
        "&daily=precipitation_sum,et0_fao_evapotranspiration"
        "&timezone=Asia/Kolkata"
    )
    js_et = None
    for att in range(3):
        try:
            js_et = fetch_json(url_et, timeout=25)
            break
        except Exception:
            time.sleep(1.0 * (att + 1))

    dl = js_sm["daily"]
    et_dl = js_et["daily"] if js_et else None
    rows = []
    for i, dt in enumerate(dl["time"]):
        rows.append({
            "district": dname,
            "date": dt,
            "sm_0_7": dl["soil_moisture_0_to_7cm_mean"][i],
            "sm_7_28": dl["soil_moisture_7_to_28cm_mean"][i],
            "sm_28_100": dl["soil_moisture_28_to_100cm_mean"][i],
            "sm_100_255": dl["soil_moisture_100_to_255cm_mean"][i],
            "era5_precip": et_dl["precipitation_sum"][i] if et_dl else None,
            "era5_et0": et_dl["et0_fao_evapotranspiration"][i] if et_dl else None,
        })
    return rows

tasks = [(d, c["lat"], c["lon"], yr) for d, c in sorted(centroids.items()) for yr in range(2018, 2025)]
print(f"Launching {len(tasks)} district-year requests with 4 workers...", flush=True)
t0 = time.time()
all_rows = []
done = 0
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = {ex.submit(fetch_dist_year, *t): t for t in tasks}
    for fut in as_completed(futs):
        t = futs[fut]
        res = fut.result()
        all_rows.extend(res)
        done += 1
        if done % 14 == 0 or done == len(tasks):
            print(f"  Progress: {done}/{len(tasks)} ({len(all_rows):,} rows) in {time.time()-t0:.1f}s", flush=True)

df = pd.DataFrame(all_rows).sort_values(["district", "date"]).reset_index(drop=True)
out_pq = os.path.join(DATA, "open_meteo_soil_weather_2018_2024.parquet")
df.to_parquet(out_pq, index=False)
print(f"Saved {out_pq} shape={df.shape}\nNulls:\n{df.isna().sum()}", flush=True)
