"""
03_build_master_dataset.py
--------------------------
Build the master modeling dataset for the Explainable Two-Stage Flood Early Warning System:
- Merge:
    1. Ground truth risk labels (Data/ground_truth_labels_2018_2019_2021_FINAL_v1.csv)
    2. CHIRPS rainfall + API + rolling sums (Data/chirps_clean_2018_2021.parquet)
    3. CWC district river water levels & discharge (Data/cwc_district_daily_2018_2021.parquet)
    4. Static topographic terrain features (Data/kerala_districts_fixed_topographic_features.csv)
- Assert exactly 10,290 labeled rows.
- Annotate zero-leakage temporal split ('train' = 2018-2019, 'test' = 2021).
- Save clean master dataset to Data/master_dataset_clean.parquet (and Data/master_dataset_clean.csv).
"""

import os
import pandas as pd
import numpy as np

def main():
    print("--- 1. Loading Processed Datasets ---")
    f_labels = os.path.join("Data", "ground_truth_labels_2018_2019_2021_FINAL_v1.csv")
    f_chirps = os.path.join("Data", "chirps_clean_2018_2021.parquet")
    f_cwc = os.path.join("Data", "cwc_district_daily_2018_2021.parquet")
    f_terrain = os.path.join("Data", "kerala_districts_fixed_topographic_features.csv")

    df_labels = pd.read_csv(f_labels)
    df_chirps = pd.read_parquet(f_chirps)
    df_cwc = pd.read_parquet(f_cwc)
    df_terrain = pd.read_csv(f_terrain)

    print(f"Labels loaded: {len(df_labels):,} rows")
    print(f"CHIRPS loaded: {len(df_chirps):,} rows")
    print(f"CWC rivers loaded: {len(df_cwc):,} rows")
    print(f"Terrain features loaded: {len(df_terrain):,} rows")

    # --- 2. Align District Names ---
    # Standardize terrain district naming ('Pattanamtitta' -> 'Pathanamthitta')
    df_terrain['district'] = df_terrain['ADM2_NAME'].replace({'Pattanamtitta': 'Pathanamthitta'})
    terrain_cols = ['district', 'elevation', 'slope', 'hand', 'twi']
    df_terrain = df_terrain[terrain_cols]

    # --- 3. Deterministic Merge Sequence ---
    print("\n--- 3. Merging Master Dataset ---")
    merged = pd.merge(df_labels, df_chirps, on=['date', 'district'], how='left')
    assert len(merged) == 10290, f"Row count changed after CHIRPS merge! Expected 10,290, got {len(merged)}"

    merged = pd.merge(merged, df_cwc, on=['date', 'district'], how='left')
    assert len(merged) == 10290, f"Row count changed after CWC merge! Expected 10,290, got {len(merged)}"

    merged = pd.merge(merged, df_terrain, on=['district'], how='left')
    assert len(merged) == 10290, f"Row count changed after Terrain merge! Expected 10,290, got {len(merged)}"

    # --- 4. Zero-Leakage Split Annotation ---
    # Train: 2018-2019 (6,860 rows across 490 days)
    # Test: 2021 (3,430 rows across 245 days)
    # 2020 is excluded (0 rows)
    merged['year'] = pd.to_datetime(merged['date']).dt.year
    merged['split'] = np.where(merged['year'].isin([2018, 2019]), 'train', 'test')

    train_count = (merged['split'] == 'train').sum()
    test_count = (merged['split'] == 'test').sum()
    print(f"\nTemporal Split Breakdown:")
    print(f"  Train (2018-2019): {train_count:,} rows (66.67%)")
    print(f"  Test  (2021):      {test_count:,} rows (33.33%)")
    assert train_count == 6860, f"Expected 6,860 train rows, got {train_count}"
    assert test_count == 3430, f"Expected 3,430 test rows, got {test_count}"

    # Sort deterministically by date and district
    merged = merged.sort_values(by=['date', 'district']).reset_index(drop=True)

    # --- 5. Save Output ---
    out_parquet = os.path.join("Data", "master_dataset_clean.parquet")
    out_csv = os.path.join("Data", "master_dataset_clean.csv")
    merged.to_parquet(out_parquet, index=False)
    merged.to_csv(out_csv, index=False)
    print(f"\nSaved master dataset successfully:")
    print(f"  -> {out_parquet}")
    print(f"  -> {out_csv}")

    print("\nDataset Shape:", merged.shape)
    print("Columns:", merged.columns.tolist())
    print("\nClass Distribution by Split:")
    print(pd.crosstab(merged['split'], merged['ground_truth_risk'], margins=True))

if __name__ == "__main__":
    main()
