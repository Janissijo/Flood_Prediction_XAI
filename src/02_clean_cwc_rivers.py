"""
02_clean_cwc_rivers.py
----------------------
Process Central Water Commission (CWC) river water level (RWL) and discharge records:
- Filter to the 29 continuous 2018-2021 Kerala stations across:
    * Data/rwl_manual_hr_cwc_031_1991_2020.csv
    * Data/rwl_manual_hr_cwc_031_2021_2025.csv
    * Data/river_discharge_manual_daily_cwc_kl_2001_2025.csv
- Normalize 'PALGHAT' -> 'PALAKKAD' and district names.
- Aggregate hourly RWL to daily max/mean and daily discharge to daily max/mean.
- Reindex to full daily calendar (2018-01-01 to 2021-12-31 = 1,461 days).
- Save missing-day audit for Aug 2018, Aug 2019, and Oct 2021 to outputs/tables/cwc_gap_audit.csv.
- Map upstream Pathanamthitta gauges (MALAKKARA, KALLOOPPARA, THUMPAMON) as inflow proxies for Alappuzha.
- Aggregate to 14 districts and save clean parquet datasets.
"""

import os
import pandas as pd
import numpy as np

CONTINUOUS_29_STATIONS = [
    'ADKASTHALA', 'ARANGALI', 'ARKKANNUR', 'ARUVIPURAM', 'AYILAM', 
    'CHAKKALAKUTH', 'ERINJIPUZHA', 'KALAMPUR', 'KALLOOPPARA', 'KARATHODU', 
    'KIDANGOOR', 'KOTTATHARA', 'KUMBIDI', 'KUNIYIL', 'KUTTYADI', 
    'MALAKKARA', 'MANKARA', 'MUTHANKERA', 'NEELEESWARAM', 'NELLIPPALLI', 
    'PATTAZHY', 'PERUMANNU', 'POOKKAYAM', 'PUDUR', 'PULAMANTHOLE', 
    'RAMAMANGALAM', 'THUMPAMON', 'VANDIPERIYAR', 'VELLAIKADAVU'
]

# Standard district mapping for the 29 stations (using Title case to match standard 14 districts)
STATION_METADATA = {
    'ADKASTHALA': {'district': 'Kasaragod', 'river': 'Shiriya'},
    'ARANGALI': {'district': 'Thrissur', 'river': 'Periyar'},
    'ARKKANNUR': {'district': 'Kollam', 'river': 'Ithikkara'},
    'ARUVIPURAM': {'district': 'Thiruvananthapuram', 'river': 'Neyyar'},
    'AYILAM': {'district': 'Thiruvananthapuram', 'river': 'Vamanapuram'},
    'CHAKKALAKUTH': {'district': 'Malappuram', 'river': 'Kudhirapuzha'},
    'ERINJIPUZHA': {'district': 'Kasaragod', 'river': 'Payaswani'},
    'KALAMPUR': {'district': 'Ernakulam', 'river': 'Muvattupuzha'},
    'KALLOOPPARA': {'district': 'Pathanamthitta', 'river': 'Pamba'},
    'KARATHODU': {'district': 'Malappuram', 'river': 'Kadalundi'},
    'KIDANGOOR': {'district': 'Kottayam', 'river': 'Meenachil'},
    'KOTTATHARA': {'district': 'Palakkad', 'river': 'Cauvery'},
    'KUMBIDI': {'district': 'Palakkad', 'river': 'Bharathapuzha'},
    'KUNIYIL': {'district': 'Malappuram', 'river': 'Chaliyar'},
    'KUTTYADI': {'district': 'Kozhikode', 'river': 'Kuttyadi'},
    'MALAKKARA': {'district': 'Pathanamthitta', 'river': 'Pamba'},
    'MANKARA': {'district': 'Palakkad', 'river': 'Bharathapuzha'},
    'MUTHANKERA': {'district': 'Wayanad', 'river': 'Cauvery'},
    'NEELEESWARAM': {'district': 'Ernakulam', 'river': 'Periyar'},
    'NELLIPPALLI': {'district': 'Kollam', 'river': 'Kallada'},
    'PATTAZHY': {'district': 'Kollam', 'river': 'Kallada'},
    'PERUMANNU': {'district': 'Kannur', 'river': 'Valapatnam'},
    'POOKKAYAM': {'district': 'Kasaragod', 'river': 'Chandragiri'},
    'PUDUR': {'district': 'Palakkad', 'river': 'Bharathapuzha'},
    'PULAMANTHOLE': {'district': 'Palakkad', 'river': 'Bharathapuzha'},
    'RAMAMANGALAM': {'district': 'Ernakulam', 'river': 'Muvattupuzha'},
    'THUMPAMON': {'district': 'Pathanamthitta', 'river': 'Pamba'},
    'VANDIPERIYAR': {'district': 'Idukki', 'river': 'Periyar'},
    'VELLAIKADAVU': {'district': 'Thiruvananthapuram', 'river': 'Karamana'}
}

PATHANAMTHITTA_INFLOW_STATIONS = ['MALAKKARA', 'KALLOOPPARA', 'THUMPAMON']

def main():
    print("--- 1. Loading CWC Hydrological Files ---")
    f_rwl1 = os.path.join("Data", "rwl_manual_hr_cwc_031_1991_2020.csv")
    f_rwl2 = os.path.join("Data", "rwl_manual_hr_cwc_031_2021_2025.csv")
    f_q = os.path.join("Data", "river_discharge_manual_daily_cwc_kl_2001_2025.csv")

    print(f"Reading {f_rwl1}...")
    df_rwl1 = pd.read_csv(f_rwl1, usecols=['Station', 'District', 'River', 'Data Acquisition Time', 'River Water Level Manual Hourly (meter)'])
    print(f"Reading {f_rwl2}...")
    df_rwl2 = pd.read_csv(f_rwl2, usecols=['Station', 'District', 'River', 'Data Acquisition Time', 'River Water Level Manual Hourly (meter)'])
    print(f"Reading {f_q}...")
    df_q = pd.read_csv(f_q, usecols=['Station', 'District', 'River', 'Data Acquisition Time', 'Manual Daily River Water Discharge (m3/sec)'])

    # Clean station names
    for df in [df_rwl1, df_rwl2, df_q]:
        df['Station'] = df['Station'].astype(str).str.strip().str.upper()

    # Filter to 29 continuous stations
    df_rwl1 = df_rwl1[df_rwl1['Station'].isin(CONTINUOUS_29_STATIONS)].copy()
    df_rwl2 = df_rwl2[df_rwl2['Station'].isin(CONTINUOUS_29_STATIONS)].copy()
    df_q = df_q[df_q['Station'].isin(CONTINUOUS_29_STATIONS)].copy()

    # Concat RWL
    df_rwl = pd.concat([df_rwl1, df_rwl2], ignore_index=True)
    df_rwl['dt'] = pd.to_datetime(df_rwl['Data Acquisition Time'], dayfirst=True, errors='coerce')
    df_rwl['date'] = df_rwl['dt'].dt.strftime('%Y-%m-%d')
    df_rwl = df_rwl[(df_rwl['date'] >= '2018-01-01') & (df_rwl['date'] <= '2021-12-31')].copy()

    df_q['dt'] = pd.to_datetime(df_q['Data Acquisition Time'], dayfirst=True, errors='coerce')
    df_q['date'] = df_q['dt'].dt.strftime('%Y-%m-%d')
    df_q = df_q[(df_q['date'] >= '2018-01-01') & (df_q['date'] <= '2021-12-31')].copy()

    print(f"In-scope records (2018-2021): RWL={len(df_rwl):,}, Discharge={len(df_q):,}")

    # Daily station aggregates
    rwl_col = 'River Water Level Manual Hourly (meter)'
    q_col = 'Manual Daily River Water Discharge (m3/sec)'

    rwl_daily = df_rwl.groupby(['Station', 'date'])[rwl_col].agg(
        rwl_max='max',
        rwl_mean='mean'
    ).reset_index()

    q_daily = df_q.groupby(['Station', 'date'])[q_col].agg(
        discharge_max='max',
        discharge_mean='mean'
    ).reset_index()

    station_daily = pd.merge(rwl_daily, q_daily, on=['Station', 'date'], how='outer')

    # Full daily calendar reindexing for all 29 stations (1461 days)
    calendar_dates = pd.date_range('2018-01-01', '2021-12-31', freq='D').strftime('%Y-%m-%d')
    full_idx = pd.MultiIndex.from_product([CONTINUOUS_29_STATIONS, calendar_dates], names=['Station', 'date'])
    station_daily_full = station_daily.set_index(['Station', 'date']).reindex(full_idx).reset_index()

    # Attach metadata
    station_daily_full['district'] = station_daily_full['Station'].map(lambda s: STATION_METADATA[s]['district'])
    station_daily_full['river'] = station_daily_full['Station'].map(lambda s: STATION_METADATA[s]['river'])

    print(f"Station daily calendar shape: {station_daily_full.shape} (Expected: 29 * 1461 = {29 * 1461})")
    assert len(station_daily_full) == 29 * 1461

    # Save station daily dataset
    out_st_parquet = os.path.join("Data", "cwc_stations_daily_2018_2021.parquet")
    station_daily_full.to_parquet(out_st_parquet, index=False)
    print(f"Saved station daily dataset to {out_st_parquet}")

    # --- 2. Generate Missing-Day Gap Audit for Disaster Windows ---
    print("\n--- 2. Generating Disaster Window Gap Audit ---")
    aug18_dates = set(pd.date_range('2018-08-01', '2018-08-31', freq='D').strftime('%Y-%m-%d'))
    aug19_dates = set(pd.date_range('2019-08-01', '2019-08-31', freq='D').strftime('%Y-%m-%d'))
    oct21_dates = set(pd.date_range('2021-10-01', '2021-10-31', freq='D').strftime('%Y-%m-%d'))

    audit_rows = []
    for st in CONTINUOUS_29_STATIONS:
        sub = station_daily_full[station_daily_full['Station'] == st]
        
        sub_18 = sub[sub['date'].isin(aug18_dates)]
        sub_19 = sub[sub['date'].isin(aug19_dates)]
        sub_21 = sub[sub['date'].isin(oct21_dates)]

        # Missing days where both RWL and Discharge are null
        both_miss_18 = (sub_18['rwl_max'].isna() & sub_18['discharge_max'].isna()).sum()
        both_miss_19 = (sub_19['rwl_max'].isna() & sub_19['discharge_max'].isna()).sum()
        both_miss_21 = (sub_21['rwl_max'].isna() & sub_21['discharge_max'].isna()).sum()

        audit_rows.append({
            'station_name': st,
            'river': STATION_METADATA[st]['river'],
            'district': STATION_METADATA[st]['district'],
            'aug_2018_missing_days': int(both_miss_18),
            'aug_2019_missing_days': int(both_miss_19),
            'oct_2021_missing_days': int(both_miss_21),
            'total_disaster_days': 93,
            'available_days': int(93 - (both_miss_18 + both_miss_19 + both_miss_21)),
            'pct_coverage': round((93 - (both_miss_18 + both_miss_19 + both_miss_21)) / 93.0 * 100, 2),
            'status': 'FULL_COVERAGE' if (both_miss_18 + both_miss_19 + both_miss_21) == 0 else 'PARTIAL_GAPS'
        })

    audit_df = pd.DataFrame(audit_rows)
    audit_out_csv = os.path.join("outputs", "tables", "cwc_gap_audit.csv")
    os.makedirs(os.path.dirname(audit_out_csv), exist_ok=True)
    audit_df.to_csv(audit_out_csv, index=False)
    print(f"Saved CWC gap audit to {audit_out_csv}")
    print(audit_df.to_string())

    # --- 3. District-Level River Aggregation & Alappuzha Upstream Proxy Mapping ---
    print("\n--- 3. District-Level Aggregation & Alappuzha Proxy Mapping ---")
    # For each date and district, aggregate available stations
    dist_records = []
    
    # Pre-split by date
    for dt_str in calendar_dates:
        sub_date = station_daily_full[station_daily_full['date'] == dt_str]
        
        # 13 standard districts
        for dist_name in sorted(set(STATION_METADATA[s]['district'] for s in CONTINUOUS_29_STATIONS)):
            sub_d = sub_date[sub_date['district'] == dist_name]
            
            rwl_max_val = sub_d['rwl_max'].max() if sub_d['rwl_max'].notna().any() else np.nan
            rwl_mean_val = sub_d['rwl_mean'].mean() if sub_d['rwl_mean'].notna().any() else np.nan
            q_max_val = sub_d['discharge_max'].max() if sub_d['discharge_max'].notna().any() else np.nan
            q_mean_val = sub_d['discharge_mean'].mean() if sub_d['discharge_mean'].notna().any() else np.nan
            
            dist_records.append({
                'date': dt_str,
                'district': dist_name,
                'cwc_rwl_max': rwl_max_val,
                'cwc_rwl_mean': rwl_mean_val,
                'cwc_discharge_max': q_max_val,
                'cwc_discharge_mean': q_mean_val
            })
            
        # Alappuzha: Upstream Pathanamthitta gauges (MALAKKARA, KALLOOPPARA, THUMPAMON)
        sub_alappuzha = sub_date[sub_date['Station'].isin(PATHANAMTHITTA_INFLOW_STATIONS)]
        alap_rwl_max = sub_alappuzha['rwl_max'].max() if sub_alappuzha['rwl_max'].notna().any() else np.nan
        alap_rwl_mean = sub_alappuzha['rwl_mean'].mean() if sub_alappuzha['rwl_mean'].notna().any() else np.nan
        alap_q_max = sub_alappuzha['discharge_max'].max() if sub_alappuzha['discharge_max'].notna().any() else np.nan
        alap_q_mean = sub_alappuzha['discharge_mean'].mean() if sub_alappuzha['discharge_mean'].notna().any() else np.nan
        
        dist_records.append({
            'date': dt_str,
            'district': 'Alappuzha',
            'cwc_rwl_max': alap_rwl_max,
            'cwc_rwl_mean': alap_rwl_mean,
            'cwc_discharge_max': alap_q_max,
            'cwc_discharge_mean': alap_q_mean
        })

    df_dist_cwc = pd.DataFrame(dist_records)
    print(f"District CWC shape: {df_dist_cwc.shape} (Expected: 14 * 1461 = {14 * 1461})")
    assert len(df_dist_cwc) == 14 * 1461

    out_dist_parquet = os.path.join("Data", "cwc_district_daily_2018_2021.parquet")
    df_dist_cwc.to_parquet(out_dist_parquet, index=False)
    print(f"Saved district CWC dataset to {out_dist_parquet}")

    print("\nSummary of District River Features:")
    print(df_dist_cwc.describe())

if __name__ == "__main__":
    main()
