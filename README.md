# Kerala Flood Hazard Feasibility Study (2018–2021)

M.Sc. Data Science Thesis Project: A Feasibility Study and Experimental Evaluation of Multi-Source Machine Learning for Flood Hazard Classification across all 14 districts of Kerala (2018–2021).

## Architecture
- **Stage 1 (PyTorch LSTM Rainfall Forecasting):** Uses 30-day continuous sequences of daily CHIRPS precipitation per district + sin/cos day-of-year encoding + district one-hot vectors to forecast 24h, 48h, and 72h rainfall.
- **Stage 2 (XGBoost Multi-Class Hazard Classification):** Combines Stage 1 forecasted rainfall, short-burst precipitation metrics (1d, 2d, 3d, burstiness index), rainfall-derived Antecedent Precipitation Index (API, $k=0.92$), datum-independent CWC river z-scores and rise deltas, and static district topography (elevation, slope, HAND, TWI) to classify daily Hydro-Meteorological Disaster Impact Risk (classes 0–3) alongside a dedicated binary warning head.
  - `src/05_train_xgboost_stage2.py` evaluates **same-day risk ($t$)** (where Class 3 recall is 0.00% [0/4] across Models A–C and October 2021 alerts occur with 0-day advance lead time).
  - `src/07_train_xgboost_horizon_eval.py` evaluates **forward horizons ($t+1$, $t+2$, $t+3$)** using unchanged Phase 4B settings without re-tuning.
- **Explainability (SHAP):** `shap.TreeExplainer` attributions on the Stage 2 binary warning classifier (`fig2_shap_global_summary.png` and `fig4_oct2021_timelines.png`). Stage 1 LSTM has no SHAP attribution.

## Temporal Split & Tuning Disclosure
- **Training Set:** 2018–2019 (May–December: 6,860 rows; 2018 labels from KSDMA Memorandum, 2019 labels from Wikipedia/media archives).
- **Gap Year:** 2020 (excluded from label dataset).
- **Test Set:** 2021 (May–December: 3,430 rows; 50 positive disaster days clustered in October 15–19, 2021).
- All scalers, station-level normalizations, burst statistics, and sample weights are fit on 2018–2019 data only. However, Phase 4B feature additions and tree regularization hyperparameters were selected after inspecting initial 2021 same-day test errors.

## Reproduction Pipeline
To reproduce the pipeline end-to-end:

```bash
# 1. Clean CHIRPS rainfall, fix DOY dates, and compute API & rolling sums
python src/01_clean_chirps.py

# 2. Filter 29 continuous CWC stations, reindex calendar, and generate gap audit
python src/02_clean_cwc_rivers.py

# 3. Assemble the master labeled dataset (10,290 labeled rows)
python src/03_build_master_dataset.py

# 4. Train Stage 1 PyTorch LSTM Forecaster and generate out-of-sample forecasts
python src/04_train_lstm_stage1.py

# 5. Train Stage 2 XGBoost 3-way ablation models & binary warning head (same-day target t)
python src/05_train_xgboost_stage2.py

# 6. Compute Stage 2 SHAP explanations, figures, and summary report
python src/06_shap_and_evaluation.py

# 7. Evaluate forward horizons (t+1, t+2, t+3) using unchanged Phase 4B settings
python src/07_train_xgboost_horizon_eval.py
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
│   ├── 06_shap_and_evaluation.py
│   └── 07_train_xgboost_horizon_eval.py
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
│   │   ├── stage2_horizon_metrics.csv
│   │   ├── stage2_confusion_matrix.csv
│   │   └── stage2_monthly_diagnostic.csv
│   ├── models/             # Serialized LSTM and XGBoost models
│   │   ├── lstm_stage1.pt
│   │   ├── xgb_stage2_full.json
│   │   └── xgb_stage2_binary.json
│   └── RESULTS_SUMMARY.md  # Thesis discussion & findings synthesis
├── requirements.txt
├── .gitignore
└── README.md
```
