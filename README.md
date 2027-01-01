# Kerala River-Surge & DDMA Decision Console (`6h / 24h / 48h`)

M.Sc. Data Science Thesis Project and Operational Decision-Support Prototype across Kerala's **14 districts** and **9 CWC Periyar & Pamba river gauges**.

**Live Streamlit App:** https://janissijo-flood-prediction-xai-app-thesis-demo-mzrkfa.streamlit.app/

---

## System Evolution (`Phase 1` -> `Phase 2.1` -> `Stage 4`)

1. **Phase 1 — `2018–2021` Thesis Feasibility Baseline (`src/01`–`src/07`):**
   - **Architecture:** Stage 1 PyTorch LSTM rainfall forecaster (`30d` CHIRPS sequences) feeding Stage 2 XGBoost (`25` features combining CHIRPS burst metrics, API `r = 0.94`, CWC z-scores, and static topography) against KSDMA severity labels (`0–3`).
   - **Finding:** Same-day test `PR-AUC` on `2021` was `0.0471` (`0/4` Class 3 recall), dropping to `0.0191` at `t+3` due to CHIRPS processing lag, API collinearity, and mixed landslide/advisory labels.
   - **Note on LSTM:** The Stage 1 PyTorch LSTM belongs strictly to this `2018–2021` feasibility baseline and is **not** used in the deployed XGBoost models (`Phase 2.1` or `Stage 4`).

2. **Phase 2.1 & 2.2 — Unified Daily District System & Rainfall Audit (`src/12`–`src/18`):**
   - Shifted targets from noisy impact reports to gauge-defined CWC river surges (`Q >= +2.0σ` or rain-confirmed `RWL >= +2.5σ`), adding **2x River-Dropout** (`with_river` vs `no_river` calibration on `2022`) and **14-day causal adaptive forecast calibration** (`Phase 2.2`, reducing `2025` Next-72h expected rainfall bias from `-39.5%` to `-0.4%`).

3. **Stage 4 (Current Operational Console) — Rolling `6h / 24h / 48h` Alerts (`src/22`–`src/25`):**
   - Replaced `72h` alerts with shorter **`24h` / `48h`** models across all 14 districts ([src/22_build_14dist_48h_models.py](src/22_build_14dist_48h_models.py)), trained on `2018–2023`, Platt-calibrated on `2024`, checked on `2025` Dev and `2026` Test:
     - **14-District `2026` (`stage4_dist_eval_2025_2026.csv`):**
       - *24h `With-River` (`No-Dams`):* `AP = 0.7550`, `F1 = 0.6802`, `Event Recall = 56.1%` (vs `Rule: Today River Z` `AP = 0.6393`).
       - *48h `With-River` (`No-Dams`):* `AP = 0.7110`, `F1 = 0.6327`, `Event Recall = 60.0%` (vs `Rule: Today River Z` `AP = 0.5852`).
       - *Live Fallback (`No-River (Dams)`):* `24h AP = 0.4105` / `48h AP = 0.4762` (vs `Rule: Rain 3d` `0.2675 / 0.2942`).
   - Added **Hourly `6h / 24h / 48h` Gauge Models across 9 CWC Periyar & Pamba Stations** (`NEELEESWARAM`, `VANDIPERIYAR`, `ARANGALI`, `MALAKKARA`, `MADAMON`, `MANIKAL`, `KALLOOPPARA`, `THUMPAMON`, `PULLAKKAYAR` — [src/23](src/23_fetch_build_hourly_periyar_pamba.py), [src/24](src/24_train_eval_hourly_periyar_pamba.py)):
     - Combines live CWC Flood Forecasting (`ffs.india-water.gov.in`) hourly `HHS` water height, upstream gauge readings, KSEB dam storage/inflow/outflow/spillway, and hourly Open-Meteo precipitation (zero discharge `HQ0` dependency).
     - **`2026` (`hourly_pp_eval_2025_2026.csv`):** `With-River` achieves `AP = 0.9737 (6h) / 0.8715 (24h) / 0.7901 (48h)`, catching `9/9 (100%)` events (`F1 = 0.9333 / 0.8249 / 0.6360`, beating continuous `Rule: Current RWL_Z` AP `0.9435 / 0.8088 / 0.6875`). If a gauge is `>14h` old/offline, it falls back automatically to `No-River` (`AP = 0.316 / 0.3036 / 0.3373`).

---

## Running the Console (`Local Run` vs `Streamlit Cloud`)

### 1. Local Run (Recommended for Live Viva / Full `8/9` CWC River Sensors)
Running locally on an Indian network connects directly to CWC's Flood Forecasting endpoint (`ffs.india-water.gov.in`) alongside Open-Meteo, KSEB dams, and GDACS:

```bash
git clone https://github.com/Janissijo/Flood_Prediction_XAI.git
cd Flood_Prediction_XAI
pip install -r requirements.txt
streamlit run app_thesis_demo.py
```

- Opens at `http://localhost:8501` with zero cold-start delay.
- Live CWC Periyar/Pamba hourly `HHS` telemetry enables the full **`With-River` (`6h / 24h / 48h`)** models whenever station readings are `<=14h` old.

### 2. Streamlit Community Cloud (Public Reviewer URL)
- **Live URL:** https://janissijo-flood-prediction-xai-app-thesis-demo-mzrkfa.streamlit.app/
- Convenient 1-click link for examiners and reports (may take ~20 seconds to wake after inactivity).
- **Cloud IP Behavior:** Because Streamlit Community Cloud runs from US servers, `ffs.india-water.gov.in` often times out or blocks connections from cloud IPs. When that occurs, the app explicitly flags CWC FFS offline in the `Sensors` popover and falls back safely to **`No-River (Rain + Dams)`** live scoring plus full **`Replay 2018-2026 Events`** and **`Thesis Audit`**.

---

## Streamlit Console (`app_thesis_demo.py`)

1. **Top Moving Headline Ticker & Sensor Health Popover:** Compact single-line scrolling status bar (`st.iframe`) plus a 1-click `Sensors` popover surfacing CWC FFS gauge lags (`<=14h` fresh vs fallback), KSEB stale/missing dam flags, Banasura Sagar unverified-headroom notes, Open-Meteo missing-rain guards (`Risk unavailable`), and official **IMD**, **KSDMA**, and **CWC FFS** links.
2. **Tab 1 — `Operations Monitor (6h / 24h / 48h)`:**
   - **Zoomable Bounded Map (`Kerala + North Indian Ocean Approach`):** Esri `World_Topo_Map` + Esri `Satellite` toggle with 1-click **`Focus District`**, **`Kerala + Seas`**, and **`Cyclone View`** buttons (`maxBounds` locked around Kerala & the Arabian Sea / Bay of Bengal). Overlays **ODbL 1.0** boundaries (`76` Taluks, `1,034` Panchayats/LSGDs, `141` river channels), Copernicus 90m DEM `<=15m` lowland exposure shading (`CC BY 4.0`), CWC river gauges, KSEB hydel dams, plus **display-only** **animated 2-hour RainViewer radar loop** (Play/Pause + time scrubber + dBZ legend), **NASA VIIRS cloud satellite** & **NASA GPM IMERG rain-rate** layers, **GDACS cyclone tracks**, and live `10m` wind/cloud/MSLP context.
   - **Decision Card & Plain-English SHAP:** Calibrated `24h / 48h` district tiers, `6h / 24h / 48h` Periyar/Pamba live gauge cards, top directional `shap.TreeExplainer` drivers (*"Why this alert?"*), KSEB dam stage/gate callouts (`Blue / Orange / Red` / open spillway vs `"status unknown or stale"`), pre-2025 `70 mm` complete-3-day rain second check, historical district/gauge surge rainfall profiles, and an expandable **Live Cloud, Rain Intensity (`mm/h`) & Cyclone Awareness** chart (`-24h .. +48h` IMD hourly intensity tiers + cloud cover % + CAPE, strictly display-only).
   - **Replay (`2018–2026`):** Inspect historical events at any date and `02/08/14/20 IST` synoptic slot.
3. **Tab 2 — `Thesis Audit & Historical Thresholds`:** Side-by-side `2025` Dev and `2026` Test scoreboards for both `14-District` (`24h/48h`) and `Periyar/Pamba Hourly` (`6h/24h/48h`) models, historical district & gauge surge rainfall tables, and documented datum shift rules.

---

## Automated 2027 Prospective Data Collection (`.github/workflows/`)

- [src/collect_daily_2027.py](src/collect_daily_2027.py): Immutable snapshot collector writing to the private `kerala-flood-data-2027` repository (`DATA_REPO` / `DATA_REPO_TOKEN`):
  - **Daily (`daily_collect_2027.yml`):** Open-Meteo Forecast & Archive, KSEB live dam snapshots, and NWDP CWC 14-day river deltas (strictly avoiding GitHub timeouts on full CSV syncs).
  - **4x-Daily Intraday (`collect_warnings_intraday.yml`):** Official **IMD district warnings** (WFS raw color codes + issue time), **NDMA SACHET** Kerala RSS/CAP alerts, and near-live **CWC FFS Periyar & Pamba** `HHS` / reservoir readings at `~09:10, 14:10, 18:40, 22:40 IST`.

---

## Key Limitations & Honest Scope
- **Research Prototype Only:** Outputs indicate gauge-defined river surges, **not** official government warnings. Always verify with **IMD**, **KSDMA**, and **CWC**.
- **Unmodeled Hazards:** Excludes hillslope landslides, urban drainage blockages, cloudbursts below gauge/district resolution, and unlogged dam gate schedules.
- **No Unvalidated Sub-District Forecasts:** Taluk and Panchayat/LSGD layers + `<=15m DEM` shading show **exposure context only**; alerts and probabilities are validated strictly at District and CWC Gauge scale.
- **Statewide Live River Gap:** Outside the 9 CWC FFS Periyar/Pamba stations, live 14-district predictions run under `No-River (Rain + Dams)` mode, which has substantially lower precision than `With-River` mode.
- **Sealed Prospective Verification:** True real-time operational evaluation (against frozen daily NWP forecasts and archived IMD warnings) is scheduled prospectively across the **2027 monsoon** via the automated collector.

---

## Repository Structure

```text
FLOOD/
├── app_thesis_demo.py                 # Streamlit Decision Console (6h / 24h / 48h)
├── live_helpers.py                    # Validation guards, ticker/Leaflet builders, FFS & audit logging
├── requirements.txt                   # App & ML dependencies
├── .github/workflows/                 # Daily & 4x-daily 2027 automated data collectors
├── Data/
│   ├── boundaries/                    # ODbL 1.0 Taluk/LSGD/River GeoJSONs & surge profiles + ATTRIBUTION_ODbL.md
│   ├── hourly_periyar_pamba/          # Scored 2018-2026 hourly archive & gauge norm/surge stats
│   ├── stage4_dist_48h_scored_2018_2026.parquet
│   ├── phase2_1_*                     # Phase 2.1 verification assets & static GeoJSON/sensor coords
│   └── dams_cache/live.json           # Fallback KSEB snapshot
├── outputs/
│   ├── models/                        # Stage 4 (stage4_dist_*), Hourly (hourly_pp_*), Phase 2.1 & Stage 1 models
│   ├── tables/                        # Evaluation CSVs (stage4_dist_eval_2025_2026.csv, hourly_pp_eval_2025_2026.csv, etc.)
│   └── *.md                           # Evaluation & verification audit reports
├── src/
│   ├── 01..07*.py                     # Phase 1 baseline (2018-2021 LSTM + XGBoost)
│   ├── 12..18*.py                     # Phase 2.1/2.2 unified dataset, 2022 selection, 2025 eval & rain calibration
│   ├── 22_build_14dist_48h_models.py  # Stage 4 14-district 24h/48h training & evaluation
│   ├── 23_fetch_build_hourly_periyar_pamba.py
│   ├── 24_train_eval_hourly_periyar_pamba.py
│   ├── 25_fetch_odbl_boundaries.py    # ODbL Taluk/LSGD/Rivers + Copernicus 90m DEM loader
│   └── collect_daily_2027.py          # 2027 daily & intraday collector (Forecast, NWDP, KSEB, IMD/SACHET, CWC FFS)
└── tests/
    ├── test_stage1_app.py             # Stage 1 safety/logging/KPI regression tests
    ├── test_collect_daily_2027.py     # Collector & IMD/SACHET/CWC FFS snapshot tests
    └── test_stage4_ui_and_hourly.py   # Hourly causality, ticker/Leaflet, missing-rain guard & AppTest
```
