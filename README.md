# Kerala Flood Hazard Feasibility Study (2018–2021)

M.Sc. Data Science Thesis Project: A Feasibility Study and Experimental Evaluation of Multi-Source Machine Learning for Flood Hazard Classification across all 14 districts of Kerala (2018–2021).

**Live Interactive Demo:** https://janissijo-flood-prediction-xai-app-thesis-demo-mzrkfa.streamlit.app/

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

## Interactive Thesis Dashboard (`app_thesis_demo.py` & GitHub Pages)
Two honest, model-backed interfaces are provided (no hardcoded dam sliders or synthetic formulas):

1. **Live Streamlit Cloud App (`app_thesis_demo.py`):**
   - **Live URL:** https://janissijo-flood-prediction-xai-app-thesis-demo-mzrkfa.streamlit.app/
   - **Tab 1 (Oct 2021 Case Study Replay):** Replays `t+0` and `t+1..t+3` predictions across all 14 districts alongside CHIRPS rain, CWC river z-scores, and live `shap.TreeExplainer` attributions.
   - **Tab 2 (Live Model C What-If Explorer):** Runs live inference on `xgb_stage2_full.json` and `xgb_stage2_binary.json` across the actual 25 Model C features (including toggling missing CWC water-level inputs).
   - **Tab 3 (Data Audit & Verified Benchmarks):** Displays the CWC 29-station gap audit, Stage 1 LSTM metrics, and Stage 2 same-day vs. forward-horizon ablation tables.
2. **Zero-Install Browser App (`docs/index.html` — GitHub Pages Ready):**
   - Runs directly on any phone, tablet, or desktop browser via **GitHub Pages** (`Settings → Pages → Deploy from branch: main /docs`, live at `https://janissijo.github.io/Flood_Prediction_XAI/` once enabled).
   - Evaluates the exact exported Phase 4B XGBoost trees (`docs/data/models.json`, 452 KB) natively in JavaScript (`Math.fround` float32 parity within `3e-7` of Python XGBoost) alongside precomputed `shap.TreeExplainer` attributions and audited tables (`docs/data/replay_2021.json`, 288 KB).

Run Streamlit locally *(uses the 7 small processed `Data/` files tracked in Git; raw CSVs/GeoJSONs remain git-ignored)*:
```bash
streamlit run app_thesis_demo.py
```
*(Note: `app_v3.py` is an earlier UI mockup with hardcoded slider formulas and is not connected to the trained models.)*

## Project Structure
```
FLOOD/
├── Data/                   # 7 small processed files tracked (4.2 MB); raw CSVs/GeoJSONs git-ignored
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
├── docs/                   # Zero-install static web app for GitHub Pages
│   ├── index.html
│   └── data/
│       ├── models.json     # Compact Phase 4B XGBoost trees (binary + 4-class)
│       └── replay_2021.json
├── app_thesis_demo.py      # Model-backed Streamlit presentation dashboard
├── app_v3.py               # Early UI mockup (not connected to trained models)
├── requirements.txt
├── .gitignore
└── README.md
```
