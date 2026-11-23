# Explainable Two-Stage Flood Early Warning System (Kerala, India)

M.Sc. Data Science Thesis Project: Explainable Two-Stage Flood Early Warning System for all 14 districts of Kerala (2018–2021).

## Architecture
- **Stage 1 (LSTM Rainfall Forecasting):** Takes 30-day continuous sequences of daily CHIRPS satellite precipitation per district + sin/cos day-of-year encoding + district one-hot vectors to forecast 72-hour lead rainfall.
- **Stage 2 (XGBoost Multi-Class Risk Classification):** Combines Stage 1 forecasted rainfall, short-burst precipitation metrics (1d, 2d, 3d, burstiness index), datum-independent CWC river z-scores and rise deltas, Antecedent Precipitation Index (API, $k=0.92$), and static topographic characteristics (elevation, slope, HAND, TWI) to predict daily Hydro-Meteorological Disaster Impact Risk (classes 0–3) and trigger a dedicated binary disaster warning head.
- **Explainability (SHAP):** Global TreeSHAP feature attribution beeswarm plots and local event timeline waterfall/peak driver annotations for the October 2021 flash flood disaster.

## Temporal Split & Zero-Leakage Protocol
- **Training Set:** 2018–2019 (mega-floods and baseline monsoon periods: 6,860 rows).
- **Gap Year:** 2020 (strictly excluded to avoid temporal autocorrelation and pandemic lockdown anomalies).
- **Test Set:** 2021 (strictly out-of-time evaluation on October 2021 extreme events: 3,430 rows).
- All scalers, station-level normalizations, burst statistics, and sample weights are strictly fit on 2018–2019 data only.

## Reproduction Pipeline
To reproduce the full thesis results end-to-end:

```bash
# 1. Clean CHIRPS rainfall, fix DOY dates, and compute API & rolling sums
python src/01_clean_chirps.py

# 2. Filter 29 continuous CWC stations, reindex calendar, and generate gap audit
python src/02_clean_cwc_rivers.py

# 3. Assemble the master labeled dataset (10,290 labeled rows)
python src/03_build_master_dataset.py

# 4. Train Stage 1 PyTorch LSTM Forecaster and generate out-of-sample forecasts
python src/04_train_lstm_stage1.py

# 5. Train Stage 2 XGBoost 3-way ablation models & binary warning head
python src/05_train_xgboost_stage2.py

# 6. Compute SHAP explanations and generate publication figures
python src/06_shap_and_evaluation.py
```

## Project Structure
```
FLOOD/
├── Data/                   # Raw datasets and processed parquet files (git-ignored)
├── audit_downloads/        # Audited external raw files and reports (git-ignored)
├── src/                    # Deterministic data pipelines, models, and evaluation
│   ├── 01_clean_chirps.py
│   ├── 02_clean_cwc_rivers.py
│   ├── 03_build_master_dataset.py
│   ├── 04_train_lstm_stage1.py
│   ├── 05_train_xgboost_stage2.py
│   └── 06_shap_and_evaluation.py
├── outputs/
│   ├── figures/            # Publication figures at 300 DPI
│   │   ├── fig1_ablation_comparison.png
│   │   ├── fig2_shap_global_summary.png
│   │   ├── fig3_confusion_matrix_2021.png
│   │   └── fig4_oct2021_timelines.png
│   ├── tables/             # Gap audits, evaluation metrics, and ablation results
│   │   ├── cwc_gap_audit.csv
│   │   ├── stage1_lstm_metrics.csv
│   │   ├── stage2_xgboost_metrics.csv
│   │   ├── stage2_confusion_matrix.csv
│   │   └── stage2_monthly_diagnostic.csv
│   ├── models/             # Serialized LSTM and XGBoost models
│   │   ├── lstm_stage1.pt
│   │   ├── xgb_stage2_full.json
│   │   └── xgb_stage2_binary.json
│   └── RESULTS_SUMMARY.md  # Comprehensive thesis discussion & findings synthesis
├── requirements.txt
├── .gitignore
└── README.md
```
