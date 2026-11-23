"""
01_clean_chirps.py
------------------
Clean daily CHIRPS satellite rainfall for 14 Kerala districts (2018-2021):
- Fix YYYY-MM-DOY dates to ISO YYYY-MM-DD
- Standardize district names (e.g. Pattanamtitta -> Pathanamthitta)
- Verify 0 invalid or duplicate dates
- Calculate Antecedent Precipitation Index (API, k=0.92)
- Calculate 3d, 7d, 14d, 30d rolling rainfall sums
- Save clean dataset to Data/chirps_clean_2018_2021.parquet
"""

import os
import datetime
import pandas as pd
import numpy as np

def parse_doy_date(d_str):
    parts = str(d_str).strip().split('-')
    year = int(parts[0])
    month = int(parts[1])
    day_val = int(parts[2])
    try:
        dt = datetime.date(year, month, day_val)
        return dt, False
    except ValueError:
        # Day value is DOY (Day of Year)
        dt = datetime.date(year, 1, 1) + datetime.timedelta(days=day_val - 1)
        return dt, True

def main():
    raw_path = os.path.join("Data", "kerala_districts_daily_chirps_2018_2024_real.csv")
    print(f"Loading raw CHIRPS from {raw_path}...")
    df = pd.read_csv(raw_path)
    print(f"Total raw records: {len(df):,}")

    # Fix dates
    dates = []
    doy_flags = []
    for d in df['date']:
        dt, is_doy = parse_doy_date(d)
        dates.append(dt)
        doy_flags.append(is_doy)

    df['date_dt'] = dates
    df['is_doy_fixed'] = doy_flags
    df['date'] = [d.strftime('%Y-%m-%d') for d in dates]

    fixed_count = sum(doy_flags)
    standard_count = len(doy_flags) - fixed_count
    print(f"Standard ISO dates: {standard_count:,}")
    print(f"DOY dates fixed: {fixed_count:,}")
    assert fixed_count == 32760, f"Expected 32,760 fixed dates, got {fixed_count}"

    # Standardize district naming
    # Normalize 'Pattanamtitta' -> 'Pathanamthitta'
    df['district'] = df['district'].replace({'Pattanamtitta': 'Pathanamthitta'})
    unique_districts = sorted(df['district'].unique())
    print(f"Unique districts ({len(unique_districts)}): {unique_districts}")
    assert len(unique_districts) == 14, f"Expected 14 districts, got {len(unique_districts)}"

    # Filter to 2018-01-01 through 2021-12-31
    mask_scope = (df['date'] >= '2018-01-01') & (df['date'] <= '2021-12-31')
    df_scope = df[mask_scope].copy()
    print(f"Records in 2018-2021 scope: {len(df_scope):,}")

    # Expected: 1461 calendar days * 14 districts = 20,454 rows
    assert len(df_scope) == 20454, f"Expected 20,454 rows, got {len(df_scope)}"

    # Verify duplicate dates
    dups = df_scope.duplicated(subset=['district', 'date']).sum()
    print(f"Duplicate (district, date) entries: {dups}")
    assert dups == 0, f"Expected 0 duplicates, found {dups}"

    # Sort deterministically
    df_scope = df_scope.sort_values(by=['district', 'date']).reset_index(drop=True)

    # Compute API (k=0.92) and rolling sums per district
    # API_t = rain_t + 0.92 * API_{t-1}
    k = 0.92
    api_series = []
    roll_3d = []
    roll_7d = []
    roll_14d = []
    roll_30d = []

    for dist, group in df_scope.groupby('district', sort=False):
        rains = group['precipitation'].values
        api_vals = np.zeros(len(rains), dtype=np.float64)
        curr_api = 0.0
        for i, r in enumerate(rains):
            curr_api = r + k * curr_api
            api_vals[i] = curr_api
        api_series.extend(api_vals)

        # Rolling sums (closed='both' or min_periods=1)
        # Using pandas series rolling
        s = pd.Series(rains)
        roll_3d.extend(s.rolling(window=3, min_periods=1).sum().values)
        roll_7d.extend(s.rolling(window=7, min_periods=1).sum().values)
        roll_14d.extend(s.rolling(window=14, min_periods=1).sum().values)
        roll_30d.extend(s.rolling(window=30, min_periods=1).sum().values)

    df_scope['rainfall_api_k92'] = api_series
    df_scope['rain_roll_3d'] = roll_3d
    df_scope['rain_roll_7d'] = roll_7d
    df_scope['rain_roll_14d'] = roll_14d
    df_scope['rain_roll_30d'] = roll_30d

    # Drop temporary columns
    out_cols = [
        'district', 'date', 'precipitation', 'rainfall_api_k92',
        'rain_roll_3d', 'rain_roll_7d', 'rain_roll_14d', 'rain_roll_30d'
    ]
    df_out = df_scope[out_cols].copy()

    # Save to parquet and csv
    out_parquet = os.path.join("Data", "chirps_clean_2018_2021.parquet")
    out_csv = os.path.join("Data", "chirps_clean_2018_2021.csv")
    df_out.to_parquet(out_parquet, index=False)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved cleaned CHIRPS to {out_parquet} and {out_csv}")
    print("\nSample Output:")
    print(df_out.head(10))
    print("\nSummary Statistics:")
    print(df_out.describe())

if __name__ == "__main__":
    main()
