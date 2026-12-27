# Sealed 2025 Evaluation & Operational Honesty Report

**Scope:** Read-only verification of the frozen Phase 2.1 models (`outputs/models/phase2_1_y_surge_24h.json`, `phase2_1_y_surge_72h.json`, `phase2_1_calibration.json`) and [app_thesis_demo.py](file:///D:/FLOOD/app_thesis_demo.py) on the unseen `2025` test year. No models, features, calibrations, or thresholds were modified.

---

## 1. Test Input Audit: Did the 2025 Test Use Forecast Rain or Later-Recorded Rain?

**Short answer:** The `2025` test used **later-recorded historical archive daily rainfall** (`era5_precip` up to day `t`), **not** weather forecasts issued ahead of time on day `t`. However, no future (`t+1..t+3`) rainfall columns are part of the 31 flood-surge model features.

### Exact Code Citations
1. **Source of `2025` Rainfall (`later-recorded archive`):**
   - [src/12_fetch_2025_open_meteo.py](file:///D:/FLOOD/src/12_fetch_2025_open_meteo.py#L22-L47): Calls Open-Meteo's Historical Weather endpoint (`https://archive-api.open-meteo.com/v1/archive?start_date=2025-01-01&end_date=2025-12-31&daily=precipitation_sum,et0_fao_evapotranspiration`) retroactively in December 2026 to fetch completed daily `era5_precip` and `era5_et0`.
2. **Antecedent Feature Construction (Day `t` Observed, No `t+1..t+3` Future Rain):**
   - [src/13_build_unified_2018_2025.py](file:///D:/FLOOD/src/13_build_unified_2018_2025.py#L64-L89): Builds `rain_1d` (`era5_precip` on day `t`), rolling sums (`rain_2d_sum`, `rain_3d_sum`, `rain_7d_sum`, `rain_14d_sum`, `rain_30d_sum`), `rain_burst_ratio`, `rain_zscore`, and `water_balance_1d` strictly on `0..t`.
   - [src/15_train_freeze_and_eval_2025.py](file:///D:/FLOOD/src/15_train_freeze_and_eval_2025.py#L36-L51): `FEATURES_FULL` (`31` features) contains only those observed/archive inputs through day `t`, plus extended KSEB dam readings and CWC river telemetry on day `t` (`has_river_sensor = 1` on `4,698` of `5,110` rows in `2025`; `0` on `412` rows).
   - [src/15_train_freeze_and_eval_2025.py](file:///D:/FLOOD/src/15_train_freeze_and_eval_2025.py#L133-L185): Evaluates `te = df_25` (`year == 2025`) using those `archive-api` day-`t` features (not `previous-runs` / forecast-issued rainfall).
3. **Comparison to Live Operations (`app_thesis_demo.py`):**
   - [app_thesis_demo.py](file:///D:/FLOOD/app_thesis_demo.py#L173-L179) and [L544-L607](file:///D:/FLOOD/app_thesis_demo.py#L544-L607): Live mode reads `api.open-meteo.com/v1/forecast?past_days=30&forecast_days=4` for `rains[t_idx]` (`rain_1d`) and the trailing 30 days, while `forecast_rain_72h` and 14-day bias-calibrated `cal_forecast_rain_72h` (`t+1..t+3`) are **display-only** and do not enter `X_live[feats]`.
   - **Operational implication:** While Open-Meteo `archive-api` Day-0 precipitation aligns closely with Open-Meteo `Day-0` analysis, evaluating `rain_1d` on completed retroactive `archive-api` days (`00:00–23:59 IST`) is slightly cleaner/more optimistic than querying a live partial-day forecast midpoint and assumes zero ingestion lag for same-day rain and KSEB dam records.

---

## 2. Hits, Misses & False Alarms on Sealed 2025 at Current Alert Thresholds

Evaluated across `5,096` valid `24h` district-days (`265` surge positives, `5.20%` prevalence) and `5,068` valid `72h` district-days (`452` surge positives, `8.92%` prevalence).  
Current app alert tiers ([risk_tier](file:///D:/FLOOD/app_thesis_demo.py#L97-L104)): **Watch** (`>= 0.15`), **Alert** (`>= 0.35`), **Critical** (`>= 0.60`), alongside each target's 2022 validation-F1 cutoff (`Val-F1`) from [phase2_1_calibration.json](file:///D:/FLOOD/outputs/models/phase2_1_calibration.json).

### A. Next-24h River Surge (`y_surge_24h`: `n = 5,096`, `pos = 265`)

| Mode | Threshold | Hits (`TP`) | Misses (`FN`) | False Alarms (`FP`) | True Neg (`TN`) | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **With River Data** (`platt_present` all rows) | `Watch+ (>= 0.15)` | 208 | 57 | 330 | 4,501 | 0.3866 | 0.7849 | 0.5181 | 0.6120 |
| **With River Data** (`platt_present` all rows) | `Alert+ (>= 0.35)` | 169 | 96 | 141 | 4,690 | 0.5452 | 0.6377 | 0.5878 | 0.6120 |
| **With River Data** (`platt_present` all rows) | `Val-F1 (>= 0.309)` | 185 | 80 | 168 | 4,663 | 0.5241 | 0.6981 | 0.5987 | 0.6120 |
| **With River Data** (`platt_present` all rows) | `Critical (>= 0.60)` | 111 | 154 | 48 | 4,783 | 0.6981 | 0.4189 | 0.5236 | 0.6120 |
| **Without River Data (Live)** (`platt_missing`) | `Watch+ (>= 0.15)` | 160 | 105 | 479 | 4,352 | 0.2504 | 0.6038 | 0.3540 | 0.2988 |
| **Without River Data (Live)** (`platt_missing`) | `Alert+ (>= 0.35)` | 91 | 174 | 178 | 4,653 | 0.3383 | 0.3434 | 0.3408 | 0.2988 |
| **Without River Data (Live)** (`platt_missing`) | `Val-F1 (>= 0.365)` | 84 | 181 | 163 | 4,668 | 0.3401 | 0.3170 | 0.3281 | 0.2988 |
| **Without River Data (Live)** (`platt_missing`) | `Critical (>= 0.60)` | 35 | 230 | 49 | 4,782 | 0.4167 | 0.1321 | 0.2006 | 0.2988 |

### B. Next-72h River Surge (`y_surge_72h`: `n = 5,068`, `pos = 452`) — *Drives App Map Tiers*

| Mode | Threshold | Hits (`TP`) | Misses (`FN`) | False Alarms (`FP`) | True Neg (`TN`) | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **With River Data** (`platt_present` all rows) | `Watch+ (>= 0.15)` | 326 | 126 | 477 | 4,139 | 0.4060 | 0.7212 | 0.5195 | 0.5765 |
| **With River Data** (`platt_present` all rows) | `Alert+ (>= 0.35)` | 233 | 219 | 179 | 4,437 | 0.5655 | 0.5155 | 0.5394 | 0.5765 |
| **With River Data** (`platt_present` all rows) | `Val-F1 (>= 0.364)` | 233 | 219 | 166 | 4,450 | 0.5840 | 0.5155 | 0.5476 | 0.5765 |
| **With River Data** (`platt_present` all rows) | `Critical (>= 0.60)` | 144 | 308 | 55 | 4,561 | 0.7236 | 0.3186 | 0.4424 | 0.5765 |
| **Without River Data (Live)** (`platt_missing`) | `Watch+ (>= 0.15)` | 283 | 169 | 606 | 4,010 | 0.3183 | 0.6261 | 0.4221 | 0.3872 |
| **Without River Data (Live)** (`platt_missing`) | `Alert+ (>= 0.35)` | 176 | 276 | 244 | 4,372 | 0.4190 | 0.3894 | 0.4037 | 0.3872 |
| **Without River Data (Live)** (`platt_missing`) | `Val-F1 (>= 0.370)` | 166 | 286 | 225 | 4,391 | 0.4246 | 0.3673 | 0.3938 | 0.3872 |
| **Without River Data (Live)** (`platt_missing`) | `Critical (>= 0.60)` | 77 | 375 | 72 | 4,544 | 0.5168 | 0.1704 | 0.2562 | 0.3872 |

*(Note on `phase2_1_scored_2018_2025.parquet` actual-sensor routing in `2025`: `412` of `5,110` rows had `has_river_sensor == 0`, so routing those `412` rows through `platt_missing` shifts overall `With River Data` PR-AUC slightly to `0.6130` at `24h` [Alert+: `169 TP, 96 FN, 141 FP`] and `0.5728` at `72h` [Alert+: `233 TP, 219 FN, 185 FP`].)*

---

## 3. Comparison vs. Simple Rain-Threshold Rules (Chosen Strictly on Pre-2025 Data)

To test whether the frozen XGBoost models add skill over a simple threshold rule requiring zero machine learning, thresholds for `rain_1d`, `rain_3d_sum`, and `rain_7d_sum` were selected strictly on **pre-2025 data** (`2022 Val` and `2018–2024`) to maximize validation `F1`, then applied unchanged to Sealed `2025`.

### A. Next-24h River Surge (`2025`: `n = 5,096`, `pos = 265`)

| Model / Simple Rule | Threshold Source | Hits (`TP`) | Misses (`FN`) | False Alarms (`FP`) | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **XGBoost — With River Data (`Alert+ >=0.35`)** | 2022 Tiers | **169** | **96** | **141** | **0.5452** | **0.6377** | **0.5878** | **0.6120** |
| **XGBoost — Without River Data (`Alert+ >=0.35`)** | 2022 Tiers | 91 | 174 | 178 | 0.3383 | 0.3434 | 0.3408 | 0.2988 |
| Simple Rule: `rain_3d_sum >= 65.0 mm` | Best F1 on `2022 Val` | 178 | 87 | 451 | 0.2830 | 0.6717 | 0.3982 | 0.2995 |
| Simple Rule: `rain_3d_sum >= 80.0 mm` | Best F1 on `2018–2024` | 135 | 130 | 291 | 0.3169 | 0.5094 | 0.3907 | 0.2995 |
| Simple Rule: `rain_1d >= 27.5 mm` | Best F1 on `< 2025` | 136 | 129 | 317 | 0.3002 | 0.5132 | 0.3788 | 0.2607 |
| Fixed Rule: `rain_1d >= 64.5 mm` | IMD Heavy Rain cutoff | 30 | 235 | 54 | 0.3571 | 0.1132 | 0.1719 | 0.2607 |

### B. Next-72h River Surge (`2025`: `n = 5,068`, `pos = 452`)

| Model / Simple Rule | Threshold Source | Hits (`TP`) | Misses (`FN`) | False Alarms (`FP`) | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **XGBoost — With River Data (`Alert+ >=0.35`)** | 2022 Tiers | **233** | **219** | **179** | **0.5655** | **0.5155** | **0.5394** | **0.5765** |
| **XGBoost — Without River Data (`Alert+ >=0.35`)** | 2022 Tiers | 176 | 276 | 244 | 0.4190 | 0.3894 | 0.4037 | 0.3872 |
| Simple Rule: `rain_3d_sum >= 60.0 mm` | Best F1 on `2022 Val` | 288 | 164 | 409 | 0.4132 | 0.6372 | 0.5013 | 0.4130 |
| Simple Rule: `rain_3d_sum >= 70.0 mm` | Best F1 on `2018–2024` | 249 | 203 | 313 | 0.4431 | 0.5509 | 0.4911 | 0.4130 |
| Simple Rule: `rain_7d_sum >= 140.0 mm` | Best F1 on `< 2025` | 258 | 194 | 400 | 0.3921 | 0.5708 | 0.4649 | 0.3700 |
| Fixed Rule: `rain_3d_sum >= 100.0 mm` | Fixed heuristic | 129 | 323 | 154 | 0.4558 | 0.2854 | 0.3510 | 0.4130 |

### Honest Key Takeaways for the Thesis & Viva
1. **When CWC River Gauges Are Online:** XGBoost clearly outperforms every simple rain threshold across both horizons (`24h PR-AUC = 0.612 vs 0.300`; `72h PR-AUC = 0.577 vs 0.413`), delivering higher F1 (`0.588 / 0.539`) with **~43–52% fewer false alarms** than the pre-2025 `rain_3d_sum` threshold (`141 vs 291` at 24h; `179 vs 313` at 72h).
2. **When River Gauges Are Offline (`Live Operations` / `River-Missing`):** On `2025`, the unified River-Dropout model **does not outperform a simple `rain_3d_sum` threshold tuned before `2025`** (`24h PR-AUC: 0.299 vs 0.300`; `72h PR-AUC: 0.387 vs 0.413`; `72h F1: 0.404 vs 0.491` for `rain_3d_sum >= 70.0 mm`). As already visible in [phase2_1_sealed_2025.csv](file:///D:/FLOOD/outputs/tables/phase2_1_sealed_2025.csv), a standalone `Rain + Terrain only` XGBoost model (`PR-AUC = 0.349 / 0.443`) outperformed unified River-Dropout (`0.299 / 0.387`) in 2025, because sharing trees across river-present/missing copies and mixing `2018–2019` missing dam years diluted pure rainfall splits.
3. **Why Live CWC Telemetry Matters Most:** Real operational forecasting gains depend primarily on connecting a live CWC / Kerala Irrigation water-level and discharge stream (`River-Present` regime), rather than expecting meteorological tree splits alone to beat simple cumulative rainfall rules when river sensors are absent.
