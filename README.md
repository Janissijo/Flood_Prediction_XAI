# Explainable Two-Stage Flood Early Warning System (Kerala, India)

M.Sc. Data Science Thesis Project: Explainable Two-Stage Flood Early Warning System for all 14 districts of Kerala (2018–2021).

## Architecture
- **Stage 1 (LSTM Rainfall Forecasting):** Takes 30-day sequences of daily CHIRPS satellite precipitation per district to forecast 72-hour lead rainfall.
- **Stage 2 (XGBoost Risk Classification):** Combines Stage 1 forecasted rainfall, Antecedent Precipitation Index (API, $k=0.92$), CWC river water level and discharge features, and static topographic characteristics (elevation, slope, HAND, TWI) to predict daily Hydro-Meteorological Disaster Impact Risk (classes 0–3).
- **Explainability (SHAP):** Global TreeSHAP feature importance and local timeline waterfall/force plots explaining disaster transitions (specifically the October 2021 flash floods and August 2018/2019 mega-floods).

## Temporal Split & Zero Leakage Protocol
- **Training Set:** 2018–2019 (mega-floods and baseline monsoon periods).
- **Gap Year:** 2020 (excluded to avoid temporal autocorrelation and pandemic lockdown anomalies).
- **Test Set:** 2021 (strictly out-of-time evaluation on October 2021 extreme events).
- All scalers, imputers, and baseline normalizations are strictly fit on 2018–2019 data only.

## Hydrological Data Integrity
- Single-agency river telemetry: Exclusively Central Water Commission (CWC) 29 continuous stations (1991–2025 series).
- Ground truth risk labels: Derived deterministically from KSDMA daily situation reports and NDMA disaster records.

## Project Structure
```
FLOOD/
├── Data/                   # Raw datasets and processed parquet files (git-ignored)
├── audit_downloads/        # Audited external raw files and reports (git-ignored)
├── src/                    # Data cleaning, feature engineering, and model pipelines
│   ├── 01_clean_chirps.py
│   ├── 02_clean_cwc_rivers.py
│   └── 03_build_master_dataset.py
├── outputs/
│   ├── figures/            # Visualizations, SHAP summary plots, and risk maps
│   ├── tables/             # Gap audits, evaluation metrics, and ablation results
│   └── models/             # Serialized LSTM and XGBoost models
├── requirements.txt
├── .gitignore
└── README.md
```
