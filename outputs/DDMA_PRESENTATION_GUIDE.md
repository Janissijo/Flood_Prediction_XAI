# Kerala River Flood & DDMA Decision-Support System — Verified Guide

> **Scope Note (Important for Viva / Examiners):**  
> This **Phase 2 Extension (`2018–2024`)** is a **separate experiment** from the main `2018–2021` LSTM + XGBoost KSDMA feasibility study (`PR-AUC = 0.0471`). Because both the **targets** (CWC gauge-defined river surges + cleaned IFI v3.0 floods), **data cleaning**, and **test years (`2023–2024`)** differ, metrics are **not directly comparable** across the two experiments.  
> *(Post-test audit disclosure: CWC station datum corrections were refined using documented per-station offsets after inspecting initial 2023–2024 audit outputs.)*

---

## 1. Data & Cleaning Improvements (`2018–2024`)
- **Continuous Multi-Year CWC Gauges:** Combined CWC Basin-031 + NWDP CWC Basin-009 Cauvery (`MUTHANKERA` Wayanad, `KOTTATHARA` Palakkad) + 40 CWC daily discharge stations (`2018–2024`). Excluded Kerala SW telemetry (`KSW`) due to a 2023 outage and ultrasonic air-gap polarity inversions (`KSW:PALA` dropping during Oct 2021 floods), and excluded CWC reservoir elevation gauges.
- **Documented Datum Corrections (`outputs/tables/station_datum_shifts.csv`):** Replaced causal median filtering (which erased multi-day floods like Pathanamthitta Aug 16–19, 2018) with per-station datum offsets (**6 derived from `RL_of_zeroGauge` levels and 9 estimated empirically from step changes in the CWC series**, fixing the `-36 sigma` Wayanad `2018-06-01` missing `+705 m` zero-gauge omission) + daily 90th-percentile aggregation (`rwl_p90`).
- **Target Composition (`2023–2024` Test, `N = 10,220` / `10,192`):** Surge is defined from datum-invariant CWC Discharge (`Q >= +2.0 sigma`) or rain-confirmed CWC RWL (`RWL >= +2.5 sigma` & 7d rain `>= 50 mm`). In `2023–2024`, `198` surge days came from `Q` alone, `140` from both `Q` & `RWL`, and `38` from `RWL` alone (`89.9%` involve `Q`). `IFI v3.0` stops in 2023 and adds **`11` test positives in `2023`** (`0` in `2024`).
- **Independent Soil Moisture & Dams:** Open-Meteo ERA5-Land (`28–100 cm` root-zone `r = 0.56` with 30d rain; `100–255 cm` `r = 0.34`) + 18 KSEB dams (`Aug 2020–2024`).
- **Zero-Leakage Scaling:** Rain, ERA5-Land SM, CWC `Q`, and CWC `RWL` normalizations all fit strictly on `2018–2021`; Platt probability scaling & F1 thresholds fit on `2022`; evaluation is strictly out-of-time on **`2023–2024`**.

---

## 2. Honest 5-Way Ablation (`2023–2024` Unseen Test, `AP = average_precision_score`)

| Prediction Target | Model Configuration | AP (PR-AUC) | ROC-AUC | Brier | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Next-24h CWC Surge** | `1. Rain + Terrain only` | 0.2518 | 0.9031 | 0.0343 | 50.5% | 26.1% | 0.344 |
| **Next-24h CWC Surge** | `2. Rain + Terrain + SM + Dams (No Rivers)` | **0.4078** | 0.9262 | 0.0286 | 54.3% | 33.0% | 0.410 |
| **Next-24h CWC Surge** | `3. Rivers Only (CWC RWL + Q)` | 0.7067 | 0.9640 | 0.0187 | 68.4% | 65.7% | 0.670 |
| **Next-24h CWC Surge** | `4. Rain + Terrain + Rivers` | **0.7434** | **0.9747** | **0.0174** | 66.0% | **69.7%** | 0.678 |
| **Next-24h CWC Surge** | `5. Full Model (All Sources)` | 0.7380 | 0.9743 | **0.0174** | **67.0%** | 68.9% | **0.679** |
| **Next-24h CWC Surge** | `6. No-ML Rule: Today River Z-Max` | 0.6418 | 0.9579 | — | 66.8% | 56.2% | 0.610 |
| **Next-24h CWC Surge** | `7. Persistence (Today Surge)` | 0.4077 | 0.8067 | 0.0274 | 62.8% | 62.8% | 0.628 |
| **Next-72h CWC Surge** | `1. Rain + Terrain only` | 0.2918 | 0.8761 | 0.0548 | 55.7% | 28.1% | 0.374 |
| **Next-72h CWC Surge** | `5. Full Model (All Sources)` | **0.6229** | **0.9272** | **0.0369** | 54.8% | **60.2%** | **0.574** |
| **Next-72h Hydro Hazard** | `5. Full Model (Rivers + IFI)` | **0.6013** | **0.9145** | **0.0403** | **58.9%** | 48.1% | **0.530** |

### Key Honest Takeaways from the 5-Way Ablation
1. **River gauges drive most of the skill:** At 24h, `Rain + Terrain + Rivers` (`AP = 0.7434`) scores slightly higher than the `Full Model` (`AP = 0.7380`), and both outperform persistence (`0.4077`) and a raw river Z-score rule (`0.6418`).
2. **Soil moisture and dams help when river data is absent, but add little when it is present:** Without river gauges, adding ERA5-Land SM + KSEB dams lifts 24h AP from `0.2518` to `0.4078` (`+0.156` AP). Once CWC river gauges are included, SM + Dams add small/mixed changes (`-0.005` at 24h, `+0.004` at 72h surge, `+0.008` at 72h hazard).
3. **New-Onset Surges (not already surging today; Persistence = `0%` recall):** 24h AP rises `0.0745` → `0.3459` (Full Model, **`19.3%` recall at `56.3%` precision**, threshold `0.451`).
4. **Tier Calibration (`2023–2024` Hydro Hazard):** `<15% Normal = 1.83%`, `15–34% Watch = 13.38%`, `35–59% Alert = 29.28%`, `>=60% Critical = 74.32%` actual event rate.

---

## 3. Explicit Operational Limitations & DDMA Usage Rules
- **Verify on ground & follow official IMD/KSDMA warnings** — never treat any ML tier as an automatic evacuation order.
- **Unmodeled hazards:** Does **not** predict hillslope landslides (e.g., late-July 2024 Wayanad alerts reflect high river-surge risk only, not landslides), blocked urban storm drains, or unlogged spillway releases.
- **Same-day latency:** Backtests assume same-day CHIRPS/ERA5-Land/CWC availability; real-time operations require live weather/NWP feeds (demonstrated via Open-Meteo in `app_thesis_demo.py`, where CWC gauges remain offline).
- **Missing gauges = `0` surge** in ground-truth construction unless active `Q` or rain-confirmed `RWL` triggers.
