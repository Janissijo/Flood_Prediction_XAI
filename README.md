# Kerala River Flood & DDMA Decision-Support System (2018–2025)

M.Sc. Data Science Thesis Project and Operational Decision-Support Prototype across all 14 districts of Kerala.

**Live Streamlit App:** https://janissijo-flood-prediction-xai-app-thesis-demo-mzrkfa.streamlit.app/

---

## Evolution from Phase 1 Feasibility Study to Current Operational System

This repository contains **both** the initial `2018–2021` thesis feasibility pipeline (`Phase 1`) and the extended `2018–2025` operational river-surge system (`Phase 2.1` + `Phase 2.2`) deployed in [app_thesis_demo.py](app_thesis_demo.py):

1. **Phase 1 — `2018–2021` Feasibility Baseline (`src/01`–`src/07`):**
   - **Architecture:** Stage 1 PyTorch LSTM rainfall forecaster (`30d` CHIRPS sequences) feeding Stage 2 XGBoost (`25` features combining CHIRPS burst metrics, Antecedent Precipitation Index API `r = 0.94`, CWC z-scores, and static topography) against KSDMA multi-class disaster labels (`0–3`).
   - **Finding:** Same-day test PR-AUC on `2021` was `0.0471` (`0/4` Class 3 recall), decaying to `0.0191` at `t+3`. Root causes were `CHIRPS` processing lag, `API` collinearity with rolling rainfall, mixed landslide/flood labels, and uniform `2021` advisory contamination.
   - **Note on LSTM:** The Stage 1 PyTorch LSTM belongs strictly to this `2018–2021` feasibility baseline. It is **not** used in the final Phase 2.1 operational model, which replaces LSTM-predicted rain with Open-Meteo precipitation and direct XGBoost inference.

2. **Phase 2.1 — Unified River-Dropout River-Surge System (`src/12`–`src/15`, Current Deployed Models):**
   - **Targets:** Gauge-defined CWC river surges (`Q >= +2.0 sigma` or rain-confirmed `RWL >= +2.5 sigma` with `7d rain >= 50 mm`) at `+24h` (`y_surge_24h`) and `+72h` (`y_surge_72h`). *(Note: `y_hazard_72h` also trained on `2018–2022` `CWC + KSDMA + IFI v3.0`, whereas the Streamlit app scores `y_surge_24h` and `y_surge_72h` consistently through `2025`.)*
   - **Features (`31` total in `outputs/models/phase2_1_calibration.json`):**
     - **Open-Meteo Rain & Seasonality (`11`) + Static Topography (`4`):** `rain_1d..30d_sum`, `rain_burst_ratio`, `rain_zscore`, `water_balance_1d`, `sin_doy`, `cos_doy`, `elevation`, `slope`, `hand`, `twi`.
     - **Extended KSEB Dam Features (`8`):** `dam_storage_pct_max`, `dam_headroom_min_m`, `dam_alert_tier_max`, `dam_spillway_sum`, `dam_rule_headroom_min_m`, `dam_inflow_max`, `dam_outflow_sum`, `dam_net_inflow_max` (from `Data/dams_cache/kseb`, `2020–2025`, after repairing decimal-shift typos and malformed dates).
     - **CWC River Telemetry (`8`):** `river_rwl_z_max`, `river_rwl_z_mean`, `river_q_z_max`, `river_q_z_mean`, `river_rwl_rise_1d`, `river_rwl_rise_3d`, `river_q_rise_1d`, `river_q_rise_3d` (combining Basin `031` and Basin `009` Cauvery, using `station_datum_shifts.csv`).
   - **River-Dropout & Split Discipline:**
     - **Train (`2018–2021`):** `2x` River-Dropout copies (one with `river_*` intact, one with all `8` `river_*` columns set to `NaN`). All rainfall/river normalization bounds fit strictly on `<= 2021-12-31`.
     - **Validation & Calibration (`2022` only):** Feature selection (`2022` ablation) and **separate Platt scaling** for `River-Present` vs `River-Missing` inputs.
     - **Once-Only Holdout Test (`2025`, `5,110` rows):**
       - *Next-24h River Surge:* `PR-AUC = 0.6120` (`ROC-AUC = 0.9539`) with rivers present; **`0.2988`** (`ROC-AUC = 0.8935`, up from `0.1653` without dropout) when river gauges are missing.
       - *Next-72h River Surge:* `PR-AUC = 0.5765` (`ROC-AUC = 0.9196`) with rivers present; **`0.3872`** (`ROC-AUC = 0.8760`, up from `0.2975` without dropout) when river gauges are missing.
       - *Tier Event Rates on 2025 (`72h`, River Present):* Normal (`<15%`) `2.95%` -> Watch (`15–34%`) `23.79%` -> Alert (`35–59%`) `41.78%` -> Critical (`>=60%`) `72.36%`.
       - *Ablation Insight:* River gauges provide most of the predictive skill; KSEB dams and antecedent rain add value mainly when river gauges are absent.

3. **Phase 2.2 — Causal 14-Day Adaptive Rainfall Calibration (`src/16`, `src/18`):**
   - Raw Open-Meteo NWP forecasts under-predicted `2025` Pre-Monsoon (`-40.4%`) and SW Monsoon (`-52.1%`) rainfall while shifting near-neutral in late `2025` NE Monsoon (`+6.6%`).
   - Applying a causal 14-day rolling realized-vs-forecast adjustment (`[t-14..t-1]`, blended 50/50 district + statewide) in `2025` out-of-time evaluation reduced Next-72h expected rainfall bias from `-39.5%` (`16.79 vs 27.74 mm`) to **`-0.4%`** (`27.62 vs 27.74 mm`) and raised `>=50 mm / 72h` hit rate from `35.7%` to **`59.8%` (`CSI = 0.479`)**.

---

## Streamlit Console (`app_thesis_demo.py`)

Run locally (`streamlit run app_thesis_demo.py`):

1. **Tab 1 — `Map & District Focus`:**
   - **Replay (`2018–2025`):** Interactive 14-district Kerala choropleth map -> click/select any district for a zoomed district view with pinned CWC gauges & KSEB dams, calibrated readiness tier, live `shap.TreeExplainer` bar chart, and 21-day rainfall/risk timeline.
   - **Live Operations (`Open-Meteo + KSEB`):** Uses live Open-Meteo `1:1` rainfall + KSEB dam data under **River-Missing** calibration, displays 14-day bias-adjusted Next-72h expected rain, flags stale KSEB feeds (`>24 hours old`), reports missing dam levels/spillways explicitly as `"unavailable"`, names KSEB dams at Blue/Orange/Red stage or open spillway with downstream basin notes, links directly to official **IMD Kerala Warnings**, **KSDMA**, and **CWC Flood Portal**, and shows a **display-only GDACS North Indian Ocean cyclone panel** (`none` / `data unavailable` / official GDACS track).
2. **Tab 2 — `Visual Patterns & SHAP`:** Global SHAP drivers (`River Gauges Online` vs `River Gauges Missing`), feature correlations, district surge rainfall profiles, 2025 seasonal expected-rain calibration, and physical KSEB catchment rain-gauge checks.
3. **Tab 3 — `Audit & Sealed 2025 Test`:** Complete `2025` holdout metrics, River-Dropout ablation & calibration reliability figures, `2022` validation tables, and `station_datum_shifts.csv`.

---

## Key Limitations & Operational Scope
- **Decision-Support Only:** Outputs are research decision-support signals for gauge-defined river surges (`CWC Q/RWL`), **not** official disaster warnings. Always follow **IMD**, **KSDMA**, and **CWC** bulletins.
- **Same-Day Evaluation Latency:** Historical `2018–2025` benchmarks assume same-day observed weather, river, and dam values. In live operations, CWC river telemetry is unavailable online (requiring River-Missing calibration), and external KSEB dam feeds may be stale (`>24h`) or incomplete.
- **Unmodeled Hazards:** The model does **not** forecast hillslope landslides, localized urban drainage blockages, cloudbursts smaller than district/station scale, or unlogged spillway gate-opening schedules.
- **Partial Dam Coverage:** Live dam features and alerts cover tracked **KSEB hydel dams** only (17–18 structures); Kerala Irrigation Department dams and interstate reservoirs are not covered in the historical/live ML feed.
- **IFI Overlay Cutoff:** `India Flood Inventory v3.0` (`y_hazard_72h` overlay) ends on `2023-09-12`; `2024` and `2025` target evaluation uses continuous CWC river-surge labels only.
- **Display-Only Cyclone Panel:** The GDACS North Indian Ocean cyclone box is purely informational awareness and does not alter model features, probabilities, or alert tiers.

---

## Repository Guide & Legacy / Superseded Files

- **Current Operational Files:**
  - `app_thesis_demo.py`, `requirements.txt`
  - `src/12_fetch_2025_open_meteo.py`, `src/13_build_unified_2018_2025.py`, `src/14_select_features_2022_only.py`, `src/15_train_freeze_and_eval_2025.py`, `src/16_fetch_previous_runs_rain.py`, `src/18_eval_adaptive_rain_2025.py`
  - `Data/phase2_1_*`, `Data/kerala_districts_wgs84.geojson`, `Data/kerala_sensors_map.json`, `Data/dams_cache/live.json`
  - `outputs/models/phase2_1_*`, `outputs/tables/phase2_1_*`, `outputs/tables/phase2_2_*`, `outputs/tables/station_datum_shifts.csv`, `outputs/figures/phase2_1_*`, `outputs/figures/phase2_2_*`
- **Thesis Phase 1 Baseline (Kept for `2018–2021` Chapter Reference):**
  - `src/01_clean_chirps.py` – `src/07_train_xgboost_horizon_eval.py`, `outputs/models/lstm_stage1.pt`, `xgb_stage2_*.json`, `outputs/tables/stage1_*`, `stage2_*`, `outputs/RESULTS_SUMMARY.md`
- **Old / Superseded / Scratch Files (Unused by the Current Live App):**
  - `app_v3.py` — early hardcoded UI mockup (not connected to trained models).
  - `docs/index.html`, `docs/data/models.json`, `docs/data/replay_2021.json` — legacy static JS viewer for the `2018–2021` Phase 1 baseline only.
  - `src/08`–`src/11`, `Data/phase2_scored_2018_2024.parquet`, `Data/phase2_norm_stats.json`, `outputs/models/phase2_*.json`, `outputs/tables/phase2_*.csv`, `outputs/figures/phase2_*.png`, `outputs/DDMA_PRESENTATION_GUIDE.md` — earlier `2018–2024` Phase 2.0 intermediate snapshot superseded by `phase2_1_*`.
  - `src/17_train_and_eval_rainfall_calibrator.py` — static `2024` rainfall calibrator experiment superseded by `src/18_eval_adaptive_rain_2025.py`.
  - Root utility scripts/notes (`audit_fetch.py`, `check_events.py`, `check_reports.py`, `cmd code.txt`, `cwc_table.md`, `kerala_sw_table.md`, `fetch_ksdma.py`, `generate_agency_tables.py`, `generate_final_report.py`, `match_stations.py`, `parse_html_links.py`, `src/diagnostic_check.py`, `verification_report.md`).
