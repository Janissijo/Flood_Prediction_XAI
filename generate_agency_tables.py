import os, glob, re
import pandas as pd
import numpy as np

nwdp_dir = r"D:\FLOOD\audit_downloads\nwdp"

cwc_files = [
    os.path.join(nwdp_dir, "river_discharge_manual_daily_cwc_kl_2001_2025.csv"),
    os.path.join(nwdp_dir, "river_velocity_discharge_manual_daily_cwc_kl_2021_2025.csv"),
    os.path.join(nwdp_dir, "rwl_manual_hr_cwc_031_1991_2020.csv"),
    os.path.join(nwdp_dir, "rwl_manual_hr_cwc_031_2021_2025.csv"),
]

kerala_sw_files = [
    os.path.join(nwdp_dir, "river_discharge_manual_daily_kerala_sw_kl_2001_2025.csv"),
    os.path.join(nwdp_dir, "rwl_tel_hr_kerala_sw_031_2021_2025.csv"),
    os.path.join(nwdp_dir, "rwl_tel_hr_kerala_sw_015_2021_2025.csv"),
    os.path.join(nwdp_dir, "rwl_tele_hr_kerala-sw_999_1991_2020.csv"),
    os.path.join(nwdp_dir, "rwl_tel_hr_kerala_sw_999_2021_2025.csv"),
]

def analyze_agency(agency_name, file_list):
    print(f"\n==========================================")
    print(f"Analyzing {agency_name} files...")
    
    station_stats = {}
    
    for fpath in file_list:
        if not os.path.exists(fpath):
            print(f"Skipping missing file: {fpath}")
            continue
        fname = os.path.basename(fpath)
        print(f"Processing {fname}...")
        
        df = pd.read_csv(fpath, low_memory=False)
        
        # Identify station column
        st_col = next((c for c in df.columns if 'station' in c.lower()), None)
        river_col = next((c for c in df.columns if c.lower() == 'river'), None)
        dist_col = next((c for c in df.columns if 'district' in c.lower() and 'code' not in c.lower()), None)
        time_col = next((c for c in df.columns if any(k in c.lower() for k in ['time', 'date'])), None)
        
        # Value columns
        val_cols = [c for c in df.columns if any(k in c.lower() for k in ['discharge', 'level', 'velocity', 'meter', 'm3/sec']) and 'code' not in c.lower() and 'is_' not in c.lower() and 'rl_' not in c.lower()]
        
        # parse datetime
        df['parsed_dt'] = pd.to_datetime(df[time_col], dayfirst=True, errors='coerce')
        
        # Filter for 2018-2021 scope or report full date range?
        # Let's compute both overall and 2018-2021 scope!
        grouped = df.groupby(st_col)
        for st_val, group in grouped:
            st_name = str(st_val).strip().upper()
            river = str(group[river_col].iloc[0] if river_col else '-')
            dist = str(group[dist_col].iloc[0] if dist_col else '-')
            
            # calculate missing values across value columns
            if val_cols:
                # missing is NaN or null or negative or sentinel
                missing_mask = group[val_cols].isna().all(axis=1)
                n_missing = missing_mask.sum()
            else:
                n_missing = 0
            
            total_r = len(group)
            min_d = group['parsed_dt'].dropna().min()
            max_d = group['parsed_dt'].dropna().max()
            
            if st_name not in station_stats:
                station_stats[st_name] = {
                    'river': river,
                    'district': dist,
                    'min_date': min_d,
                    'max_date': max_d,
                    'total_rows': total_r,
                    'missing_rows': n_missing,
                    'sources': [fname]
                }
            else:
                # update stats
                curr = station_stats[st_name]
                if pd.notna(min_d):
                    curr['min_date'] = min_d if pd.isna(curr['min_date']) else min(curr['min_date'], min_d)
                if pd.notna(max_d):
                    curr['max_date'] = max_d if pd.isna(curr['max_date']) else max(curr['max_date'], max_d)
                curr['total_rows'] += total_r
                curr['missing_rows'] += n_missing
                curr['sources'].append(fname)
                if curr['river'] in ['-', 'None', 'nan'] and river not in ['-', 'None', 'nan']:
                    curr['river'] = river
                if curr['district'] in ['-', 'None', 'nan'] and dist not in ['-', 'None', 'nan']:
                    curr['district'] = dist
                    
    # Generate summary list
    summary = []
    for st, data in sorted(station_stats.items()):
        pct_missing = (data['missing_rows'] / data['total_rows'] * 100) if data['total_rows'] > 0 else 0.0
        min_str = data['min_date'].strftime('%Y-%m-%d %H:%M') if pd.notna(data['min_date']) else 'N/A'
        max_str = data['max_date'].strftime('%Y-%m-%d %H:%M') if pd.notna(data['max_date']) else 'N/A'
        summary.append({
            'station_name': st,
            'river': data['river'],
            'district': data['district'],
            'min_date': min_str,
            'max_date': max_str,
            'total_rows': data['total_rows'],
            '%_missing': f"{pct_missing:.2f}%"
        })
    df_res = pd.DataFrame(summary)
    return df_res

df_cwc = analyze_agency("CWC (Central Water Commission)", cwc_files)
print("\n=== CWC Table ===")
print(df_cwc.to_markdown(index=False))

df_ksw = analyze_agency("Kerala SW (Kerala Surface Water Department)", kerala_sw_files)
print("\n=== Kerala SW Table ===")
print(df_ksw.to_markdown(index=False))

# Save markdown tables to disk
with open(r"D:\FLOOD\cwc_table.md", "w", encoding="utf-8") as f:
    f.write(df_cwc.to_markdown(index=False))
with open(r"D:\FLOOD\kerala_sw_table.md", "w", encoding="utf-8") as f:
    f.write(df_ksw.to_markdown(index=False))
print("\nTables saved to cwc_table.md and kerala_sw_table.md")
