# Kerala Flood Hazard Feasibility Study: Thesis Results & Verification Summary

This document synthesizes the deterministic experimental results, cross-agency verification findings, and explainability outputs for the M.Sc. Data Science thesis: **"A Feasibility Study and Experimental Evaluation of Multi-Source Machine Learning for Flood Hazard Classification in Kerala: Data Constraints, Model Behavior, and Event Case Studies"**.

---

## 1. Experimental Pipeline Architecture
```
CHIRPS Daily Precipitation (14 Districts)
       │
       ▼
[Stage 1: PyTorch LSTM Forecaster] ──────► 72h Rainfall Forecasts (t+1, t+2, t+3)
                                                                 │
CWC River Data (29 Stations; Basin-031 RWL + Daily Q)            │
  - Station-level Z-scores & 1d/3d Surge Deltas ─────────────────┼───► [Stage 2: XGBoost Classifier]
                                                                 │         │
District Topography (Elevation, Slope, HAND, TWI) ───────────────┤         ▼
                                                                 │   Same-Day Hazard Risk (0–3 at t)
Short-Burst Rain Dynamics (Rain 1d, 2d, 3d/30d, API k=0.92) ─────┘   & Forward Horizon Eval (t+1..t+3)
```

---

## 2. Quantitative Results & Ablation Study

### A. Stage 1 LSTM Rainfall Forecaster Performance
Evaluated on continuous 30-day lookback sequences across 14 Kerala districts:

| Split | Samples | 72h Overall RMSE (mm) | 72h Overall MAE (mm) | 72h $R^2$ | Extreme Days ($\ge 100$ mm) | Extreme RMSE (mm) | Extreme MAE (mm) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Train/Val (2018–2019)** | 9,814 | 40.6353 | 21.2643 | 0.0694 | 599 | 139.4844 | 128.4857 |
| **Test (2021 Out-of-Time)** | 5,068 | 31.7361 | 19.2953 | 0.1128 | 182 | 112.9819 | 103.3945 |
| **Overall** | 14,882 | 37.8405 | 20.5938 | 0.0803 | 781 | 133.7784 | 122.6386 |

*2021 Per-Horizon Skill vs. Baselines (N = 5,110 test sequences; 95% weekly bootstrap CIs, indicative only since effective sample is one flood week and zero-positive draws were excluded):*
- **24h (`d1`):** LSTM $\text{NSE} = +0.1189$ `[0.0328, 0.1860]`, $\text{RMSE} = 13.81\text{ mm}$ (vs. Persistence $\text{NSE} = -0.1116$, Climatology $\text{NSE} = -0.2586$).
- **48h (`d2`):** LSTM $\text{NSE} = +0.0486$ `[-0.0290, 0.1207]` (**marginal**; CI crosses zero), $\text{RMSE} = 14.35\text{ mm}$.
- **72h (`d3`):** LSTM $\text{NSE} = +0.0433$ `[-0.0453, 0.1171]` (**marginal**; CI crosses zero), $\text{RMSE} = 14.40\text{ mm}$.

### B. Stage 2 XGBoost 3-Way Ablation Study (2021 Test Set: Same-Day Target $t$, N=3,430)
Evaluated out-of-time on 2021 (50 active disaster days, 4 Class 3 days; random prevalence baseline = `0.0146`). *Disclosure: Phase 4B feature additions and tree regularization were selected after inspecting initial 2021 same-day test errors.*

| model                                          |   num_features |   macro_f1 |   weighted_f1 |   risk0_f1 |   risk1_f1 |   risk2_f1 |   risk3_f1 |   risk0_recall |   risk1_recall |   risk2_recall |   risk3_recall |   binary_disaster_precision |   binary_disaster_recall |   binary_disaster_f1 |   binary_disaster_pr_auc |   dedicated_head_recall |   dedicated_head_precision |   dedicated_head_f1 |   dedicated_head_pr_auc |
|:-----------------------------------------------|---------------:|-----------:|--------------:|-----------:|-----------:|-----------:|-----------:|---------------:|---------------:|---------------:|---------------:|----------------------------:|-------------------------:|---------------------:|-------------------------:|------------------------:|---------------------------:|--------------------:|------------------------:|
| Model A (Baseline: Rain + Terrain)             |             13 |     0.2456 |        0.9682 |     0.9825 |     0      |     0      |          0 |         0.9796 |         0      |           0    |              0 |                      0.0143 |                     0.02 |               0.0167 |                   0.0195 |                    0    |                     0      |              0      |                  0.0186 |
| Model B (+ Stage 1 LSTM Forecasts)             |             17 |     0.2436 |        0.9601 |     0.9743 |     0      |     0      |          0 |         0.9636 |         0      |           0    |              0 |                      0.0081 |                     0.02 |               0.0115 |                   0.0202 |                    0    |                     0      |              0      |                  0.0182 |
| Model C (Full Model: Rain + LSTM + CWC Rivers) |             25 |     0.2656 |        0.9507 |     0.9641 |     0.0476 |     0.0508 |          0 |         0.9417 |         0.0882 |           0.25 |              0 |                      0.0483 |                     0.2  |               0.0778 |                   0.0437 |                    0.22 |                     0.0453 |              0.0751 |                  0.0471 |

### C. Model C 4x4 Confusion Matrix (Test 2021, Same-Day Target $t$)
Evaluated across all 3,430 district-day instances (**Class 3 recall = `0.00%` [0/4] across Models A, B, and C; 0 days advance lead time during Oct 15–19, 2021**):

|               |   Pred_Risk_0 |   Pred_Risk_1 |   Pred_Risk_2 |   Pred_Risk_3 |
|:--------------|--------------:|--------------:|--------------:|--------------:|
| Actual_Risk_0 |          3183 |            86 |           102 |             9 |
| Actual_Risk_1 |            30 |             3 |             1 |             0 |
| Actual_Risk_2 |             6 |             3 |             3 |             0 |
| Actual_Risk_3 |             4 |             0 |             0 |             0 |

### D. Forward-Horizon Evaluation ($t+1$, $t+2$, $t+3$) & Matched-Recall Rain Baseline
Evaluated in `src/07_train_xgboost_horizon_eval.py` using unchanged Phase 4B settings (not re-tuned on forward targets; `outputs/tables/stage2_horizon_metrics.csv`):
- **Model C Binary Head (2021):** `t+0` PR-AUC `0.0471` (Recall `0.2200`, Prec `0.0453`) $\to$ `t+1` PR-AUC `0.0339` (Recall `0.1600`, Prec `0.0315`) $\to$ `t+2` PR-AUC `0.0286` (Recall `0.1000`, Prec `0.0202`) $\to$ `t+3` PR-AUC `0.0188` (Recall `0.1000`, Prec `0.0207`, close to the `0.0146–0.0148` prevalence baseline). Class 3 recall remains `0.00%` (`0/4`) at all horizons, and Model C detects `3/14` district event spells with `65–98` false-alarm spells.
- **Comparison vs. 3-Day Rain Rule (`rain_roll_3d`):** At `t+0`, continuous `rain_roll_3d` achieves PR-AUC `0.0446` (`>= 50 mm` reaches `0.80` recall / `943` FP; at matched `0.22` recall, `>= 92.4 mm` has `208` FP vs. `232` FP for Model C). At `t+2`/`t+3`, Model C shows slightly fewer false positives at matched recall (`634` vs. `967` FP at `t+2`; `416` vs. `974` FP at `t+3`), derived from `5–16` positive hits within one flood week (not conclusive).

---

## 3. Top 10 Global SHAP Feature Importances (Stage 2 Binary Head)

Computed via exact `shap.TreeExplainer` on Stage 2 (`xgb_stage2_binary.json`) over the 2021 Test Set *(Stage 1 LSTM has no SHAP attribution)*:

| feature             |   mean_abs_shap |
|:--------------------|----------------:|
| rain_roll_30d       |       1.2072    |
| rainfall_api_k92    |       0.794648  |
| stage1_pred_d3      |       0.48702   |
| cwc_rwl_zscore_max  |       0.439468  |
| cwc_rwl_zscore_mean |       0.427945  |
| rain_roll_14d       |       0.407992  |
| elevation           |       0.311075  |
| slope               |       0.157387  |
| cwc_rwl_rise_3d_max |       0.148984  |
| cwc_q_rise_3d_max   |       0.0952909 |

*Collinearity Note:* `rain_roll_30d` and `rainfall_api_k92` are both derived from the same CHIRPS daily precipitation series ($r = 0.9398$ in train, $0.8640$ in test); `rainfall_api_k92` is a rainfall-derived wetness proxy rather than independent in-situ soil moisture data.

---

## 4. Discussion & Limitations Section (Thesis Ready Bullet Points)

### 1. Documented Data Gaps vs. Possible Regime Shift (2018–2019 vs. Oct 2021)
- **Gauge Coverage & Basin Scope Constraints:** Seven of the 29 continuous stations (`KALAMPUR`, `KIDANGOOR`, `KOTTATHARA`, `KUNIYIL`, `MALAKKARA`, `MUTHANKERA`, `RAMAMANGALAM`) have zero water-level (RWL) records in the downloaded CWC Basin-031 files and contribute daily discharge ($Q$) only (`MUTHANKERA` and `KOTTATHARA` reside in Cauvery Basin 009, where NWDP publishes separate CWC telemetry/manual RWL files). Consequently, Kottayam and Wayanad have 100% missing RWL, leaving 2 of the 4 Class 3 days in 2021 (Kottayam, Oct 16–17) without RWL features.
- **Label Heterogeneity & Single-Event Test Scarcity:** The 2021 test set contains only 1 state-wide disaster window (Oct 15–19; 50 positive district-days, where 10 districts share an identical `Risk 1` pattern), and 2019 positive labels (`216` days) rely on Wikipedia/media archives rather than KSDMA memoranda. A convective short-burst shift in October 2021 relative to prolonged monsoon saturation in 2018–2019 is one plausible physical hypothesis alongside these measurement and label constraints.

### 2. Large Dam Regulation and Structural Boundary (PIB NRLD-2023 Verification)
- **PIB NRLD-2023 Verified Baseline:** Official Press Information Bureau release (PIB Rel ID 251604) states Kerala has **61 large dams** (**61 operational, 0 under construction**).
- **Hydrological Discontinuity:** Major reservoirs (e.g., Idukki, Idamalayar, Mullaperiyar, Kakki) modulate downstream flood waves through spillway operations. Because open, machine-readable historical hourly/daily dam-release time series could not be located during our archive search, downstream gauges reflect unmodeled operational releases alongside natural runoff.

### 3. KSDMA Disaster Label Granularity & Casualties Framing
- **Combined Flood-Landslide Fatalities:** Official KSDMA event reports (including the October 2021 Event Report, Table 3: 57 statewide fatalities from drowning, wall collapses, and landslides, with 17 in Kottayam and 12 in Idukki) combine fatalities across fluvial flooding and rainfall-triggered landslides under unified hydro-meteorological accounting.
- **Label Alignment:** Stage 2 ground-truth risk reflects composite *Hydro-Meteorological Disaster Impact Risk* rather than pure river inundation depth, contextualizing the role of static slope and elevation features in SHAP rankings.

---

## 5. Publication Figures Generated
All figures generated at 300 DPI and stored in `outputs/figures/`:
1. `outputs/figures/fig1_ablation_comparison.png`: 3-way ablation bar charts (PR-AUC vs. baseline and October recall at same-day target $t$).
2. `outputs/figures/fig2_shap_global_summary.png`: Global beeswarm plot for top 15 Stage 2 binary-head drivers.
3. `outputs/figures/fig3_confusion_matrix_2021.png`: Annotated 4x4 confusion matrix (`t+0`) with raw counts and class recall percentages.
4. `outputs/figures/fig4_oct2021_timelines.png`: 4-panel event timeline for Kottayam, Idukki, Alappuzha, and Pathanamthitta (showing zero alerts in Kottayam and Idukki, and peak-day alerts in Pathanamthitta and Alappuzha).
