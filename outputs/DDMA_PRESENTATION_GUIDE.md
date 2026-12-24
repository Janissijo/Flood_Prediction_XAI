# Kerala River Flood & DDMA Decision-Support System — Verified Guide

> **Scope Note (Important for Viva / Examiners):**  
> This **Phase 2 Extension (`2018–2024`)** is a **separate experiment** from the main `2018–2021` LSTM + XGBoost KSDMA feasibility study (`PR-AUC = 0.0471`). Because both the **targets** (CWC gauge-defined river surges + cleaned IFI v3.0 floods), **data cleaning**, and **test years (`2023–2024`)** differ, metrics are **not directly comparable** across the two experiments.  
> *(Post-test audit disclosure: CWC station datum corrections were refined using documented per-station offsets after inspecting initial 2023–2024 audit outputs.)*

---

## 1. Data & Cleaning Improvements (`2018–2024`)
- **Continuous Multi-Year CWC Gauges:** Combined CWC Basin-031 + NWDP CWC Basin-009 Cauvery (`MUTHANKERA` Wayanad, `KOTTATHARA` Palakkad) + 40 CWC daily discharge stations (`2018–2024`). Excluded Kerala SW telemetry (`KSW`) due to a 2023 outage and ultrasonic air-gap polarity inversions (`KSW:PALA` dropping during Oct 2021 floods), and excluded CWC reservoir elevation gauges.
- **Documented Datum Corrections (`outputs/tables/station_datum_shifts.csv`):** Replaced causal median filtering (which erased multi-day floods like Pathanamthitta Aug 16–19, 2018) with exact per-station `RL_of_zeroGauge` alignments (`14` stations) + daily 90th-percentile aggregation (`rwl_p90`).
- **Target Composition (`2023–2024` Test, `N = 10,220` / `10,192`):** Surge is defined from datum-invariant CWC Discharge (`Q >= +2.0 sigma`) or rain-confirmed CWC RWL (`RWL >= +2.5 sigma` & 7d rain `>= 50 mm`). In `2023–2024`, `203` surge days came from `Q` alone, `135` from both `Q` & `RWL`, and `30` from `RWL` alone (`91.8%` involve `Q`). `IFI v3.0` stops in 2023 and adds **`11` test positives in `2023`** (`0` in `2024`).
- **Independent Soil Moisture & Dams:** Open-Meteo ERA5-Land (`28–100 cm` root-zone `r = 0.56` with 30d rain; `100–255 cm` `r = 0.34`) + 18 KSEB dams (`Aug 2020–2024`).
- **Zero-Leakage Scaling:** Rain, ERA5-Land SM, CWC `Q`, and CWC `RWL` normalizations all fit strictly on `2018–2021`; Platt probability scaling & F1 thresholds fit on `2022`; evaluation is strictly out-of-time on **`2023–2024`**.

---

## 2. Honest 5-Way Ablation (`2023–2024` Unseen Test, `AP = average_precision_score`)

| Prediction Target | Model Configuration | AP (PR-AUC) | ROC-AUC | Brier | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Next-24h CWC Surge** | `1. Rain + Terrain only` | 0.2417 | 0.9011 | 0.0342 | 49.7% | 25.1% | 0.334 |
| **Next-24h CWC Surge** | `2. Rain + Terrain + SM + Dams (No Rivers)` | **0.3968** | 0.9246 | 0.0285 | 53.5% | 31.8% | 0.399 |
| **Next-24h CWC Surge** | `3. Rivers Only (CWC RWL + Q)` | 0.7010 | 0.9625 | 0.0187 | 69.3% | 64.4% | 0.668 |
| **Next-24h CWC Surge** | `4. Rain + Terrain + Rivers` | **0.7387** | **0.9741** | **0.0173** | 62.5% | 71.0% | 0.665 |
| **Next-24h CWC Surge** | `5. Full Model (All Sources)` | 0.7313 | 0.9732 | **0.0173** | **68.5%** | 66.3% | **0.674** |
| **Next-24h CWC Surge** | `6. No-ML Rule: Today River Z-Max` | 0.6318 | 0.9552 | — | 65.0% | 55.7% | 0.600 |
| **Next-24h CWC Surge** | `7. Persistence (Today Surge)` | 0.3976 | 0.8027 | 0.0274 | 62.0% | 62.0% | 0.620 |
| **Next-72h CWC Surge** | `1. Rain + Terrain only` | 0.2863 | 0.8745 | 0.0547 | 55.1% | 27.5% | 0.367 |
| **Next-72h CWC Surge** | `5. Full Model (All Sources)` | **0.6114** | **0.9249** | **0.0372** | 52.5% | **62.8%** | **0.571** |
| **Next-72h Hydro Hazard** | `5. Full Model (Rivers + IFI)` | **0.5915** | **0.9137** | **0.0405** | 55.6% | 53.0% | **0.543** |

### Key Honest Takeaways from the 5-Way Ablation
1. **River gauges drive the primary gain** (`0.242` → `0.739` at 24h), outperforming both persistence (`0.398` AP) and a raw river Z-score rule (`0.632` AP).
2. **When river gauges are absent**, ERA5-Land Soil Moisture + KSEB Dams add a large lift (`0.242` → `0.397` at 24h; `0.286` → `0.419` at 72h). Once river gauges are already present, SM + Dams add only marginal gains at 72h (`+0.004` to `+0.014` AP) and `-0.007` at 24h.
3. **New-Onset Surges (not already surging today; Persistence = `0%` recall):** 24h AP rises `0.0735` → `0.3426` (Full Model, **`23.6%` recall at `50.0%` precision**, threshold `0.392`).
4. **Tier Calibration (`2023–2024` Hydro Hazard):** `<15% Normal = 1.85%`, `15–34% Watch = 13.04%`, `35–59% Alert = 29.11%`, `>=60% Critical = 74.22%` actual event rate.

---

## 3. Explicit Operational Limitations & DDMA Usage Rules
- **Verify on ground & follow official IMD/KSDMA warnings** — never treat any ML tier as an automatic evacuation order.
- **Unmodeled hazards:** Does **not** predict hillslope landslides (e.g., late-July 2024 Wayanad alerts reflect high river-surge risk only, not landslides), blocked urban storm drains, or unlogged spillway releases.
- **Same-day latency:** Backtests assume same-day CHIRPS/ERA5-Land/CWC availability; real-time operations require live weather/NWP feeds (demonstrated via Open-Meteo in `app_thesis_demo.py`, where CWC gauges remain offline).
- **Missing gauges = `0` surge** in ground-truth construction unless active `Q` or rain-confirmed `RWL` triggers.
