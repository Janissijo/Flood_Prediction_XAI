"""
16_fetch_previous_runs_rain.py
-------------------------------
Fetch archived Open-Meteo Day-0, Day-1, Day-2, Day-3 forecast runs across all
14 Kerala districts from 2024-03-01 to 2025-12-31 (covers all 4 Kerala seasons
in both 2024 Train and 2025 Out-of-Time Test).
"""

import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
centroids = json.load(open(os.path.join(DATA, "kerala_district_centroids.json"), encoding="utf-8"))

CHUNKS = [
    ("2024-03-01", "2024-08-31"),
    ("2024-09-01", "2024-12-31"),
    ("2025-01-01", "2025-06-30"),
    ("2025-07-01", "2025-12-31"),
]

def fetch_chunk(dname, lat, lon, s_dt, e_dt):
    url = (
        f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&start_date={s_dt}&end_date={e_dt}"
        "&hourly=precipitation,precipitation_previous_day1,precipitation_previous_day2,precipitation_previous_day3"
        "&timezone=Asia/Kolkata"
    )
    js = None
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=35) as r:
                js = json.loads(r.read().decode("utf-8"))
            break
        except Exception:
            time.sleep(1.5 * (att + 1))
    if js is None:
        raise RuntimeError(f"Failed Previous-Runs {dname} {s_dt}..{e_dt}")
    df = pd.DataFrame(js["hourly"])
    df["date"] = df["time"].str[:10]
    cols = ["precipitation", "precipitation_previous_day1", "precipitation_previous_day2", "precipitation_previous_day3"]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    daily = df.groupby("date", as_index=False)[cols].sum(min_count=12)
    daily["district"] = dname
    return daily.rename(columns={
        "precipitation": "fc_day0_mm",
        "precipitation_previous_day1": "fc_lead1d_mm",
        "precipitation_previous_day2": "fc_lead2d_mm",
        "precipitation_previous_day3": "fc_lead3d_mm",
    })

tasks = [(d, c["lat"], c["lon"], s, e) for d, c in sorted(centroids.items()) for (s, e) in CHUNKS]
print(f"Fetching {len(tasks)} district-window Previous-Runs chunks...", flush=True)
t0 = time.time()
parts = []
done = 0
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(fetch_chunk, *t) for t in tasks]
    for fut in as_completed(futs):
        parts.append(fut.result())
        done += 1
        if done % 14 == 0 or done == len(tasks):
            print(f"  Progress: {done}/{len(tasks)} in {time.time()-t0:.1f}s", flush=True)

df_all = pd.concat(parts, ignore_index=True).sort_values(["district", "date"]).drop_duplicates(["district", "date"]).reset_index(drop=True)
out_pq = os.path.join(DATA, "open_meteo_previous_runs_2024_2025.parquet")
df_all.to_parquet(out_pq, index=False)
print(f"Saved {out_pq}: shape={df_all.shape}, min={df_all['date'].min()}, max={df_all['date'].max()}")
print("Null counts:\n" + df_all.isna().sum().to_string())
