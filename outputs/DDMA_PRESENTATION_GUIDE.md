# Kerala Flood DDMA Decision-Support System — Simple Presentation & Viva Guide

> **One-Sentence Summary:**  
> We upgraded a constrained 2018–2021 feasibility baseline (`PR-AUC = 0.047`) into a calibrated, 7-year (`2018–2024`) **Kerala DDMA Flood Decision-Support System** by fixing missing river stations, removing sensor datum jumps, adding independent ERA5-Land root-zone soil moisture and 18 KSEB dams, and validating honestly on two unseen monsoon years (`2023–2024`, achieving **`PR-AUC = 0.831`** and **`ROC-AUC = 0.980`** at 24h).

---

## 1. What Problem Did We Solve? (Before vs. After)

| Problem in Early Baseline (2018–2021) | How We Fixed It (2018–2024 System) | Verified Result |
| :--- | :--- | :--- |
| **Missing river sensors:** Wayanad & Kottayam had `0%` water-level (`RWL`) records (`7/29` CWC gauges lacked RWL). | Recovered **CWC Basin-009 (Cauvery)** (`MUTHANKERA` Wayanad, `KOTTATHARA` Palakkad) + **Kerala SW telemetry** (`Pala`, `Kidangara`, `Alappuzha`). | River coverage jumped to **93.6% Wayanad**, **96.6% Alappuzha**, **77.0% Kottayam** (`89%–99%` across all 14 districts). |
| **Hidden sensor datum jumps:** Raw gauges shifted +10–30 m between years (`-176` to `+26 sigma` spikes). | Added causal spike rejection + regime-shift detrending and anchored targets to **datum-invariant river discharge (`Q`)**. | Clean `RWL` Z-score range (`-3.0` to `+8.0`); RWL correlation with 72h surges jumped from **`0.092` → `0.557`**. |
| **Redundant wetness feature:** CHIRPS-derived `API` correlated at **`r = 0.94`** with 30-day rain. | Fetched **Open-Meteo ERA5-Land** 4-layer volumetric soil moisture (`0–7`, `7–28`, `28–100`, `100–255 cm`). | Root-zone (`r = 0.56`) & deep soil (`r = 0.34`) give genuinely independent watershed memory. |
| **No dam context:** 61 large dams unrepresented. | Integrated **18 major KSEB dams** (storage %, headroom to FRL, Blue/Orange/Red levels, spillway release, `2020–2024`). | Direct dam-cushion awareness for regulated basins (Idukki, Periyar, Pamba, Chalakudy, Kabini). |
| **Fragile 1-week test & low score:** Tested on 5 days of Oct 2021 (`PR-AUC = 0.0471`, `0/4` Class 3 recall). | Trained `2018–2021`, probability-calibrated on `2022`, tested strictly **out-of-time on `2023–2024`** (`10,234` rows) + **New-Onset** test. | **24h Surge PR-AUC = `0.831` (`ROC 0.980`)**; **72h Hazard PR-AUC = `0.736` (`ROC 0.940`)**; **4.7× PR-AUC lift** on New Onsets. |

---

## 2. Out-of-Time Test Results (Unseen Years `2023–2024`, N = 10,234)

| Prediction Target | Model | PR-AUC | ROC-AUC | Brier Score | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Next-24h River Surge (`>= +2 sigma`)** | Rain + Terrain Baseline | 0.343 | 0.904 | 0.051 | 52.3% | 33.3% | 0.407 |
| **Next-24h River Surge (`>= +2 sigma`)** | **Phase 2 Full Model** | **0.831** | **0.980** | **0.022** | **78.7%** | **75.5%** | **0.770** |
| **Next-72h River Surge (`>= +2 sigma`)** | Rain + Terrain Baseline | 0.403 | 0.886 | 0.070 | 53.6% | 40.3% | 0.460 |
| **Next-72h River Surge (`>= +2 sigma`)** | **Phase 2 Full Model** | **0.756** | **0.946** | **0.043** | **69.8%** | **65.6%** | **0.676** |
| **Next-72h Hydro Hazard (`IFI + Rivers`)** | Rain + Terrain Baseline | 0.363 | 0.874 | 0.074 | 57.4% | 35.8% | 0.441 |
| **Next-72h Hydro Hazard (`IFI + Rivers`)** | **Phase 2 Full Model** | **0.736** | **0.940** | **0.046** | **70.0%** | **62.0%** | **0.658** |
| **New-Onset 24h (`River NOT Surging Yet`)** | Rain + Terrain Baseline | 0.080 | 0.872 | — | 37.1% | 9.1% | 0.146 |
| **New-Onset 24h (`River NOT Surging Yet`)** | **Phase 2 Full Model** | **0.381** | **0.948** | — | **27.6%** | **48.0%** | **0.351** |

*(Persistence gets `0.0%` recall on New-Onset surges by definition, whereas Phase 2 catches `27.6%` at 24h and `36.2%–37.6%` within 72h.)*

---

## 3. How the DDMA Decision System Works (Simple & Practical)

Each district receives a calibrated **72h Flood Risk Probability (`0%–100%`)** translated into **4 simple action tiers**:
- **CRITICAL (`>= 60%`)**: Evacuate flood-prone zones, open relief camps, halt hill/night travel.
- **ALERT (`35%–59%`)**: Deploy rescue & dewatering pump teams; coordinate upstream KSEB dam releases.
- **WATCH (`15%–34%`)**: Clear blocked storm drains/culverts; place field crews on standby.
- **NORMAL (`< 15%`)**: Routine monitoring.

Plus **3 Trustworthiness Safeguards** built into the console (`app_thesis_demo.py`):
1. **Plain-English Reasons (`TreeExplainer` SHAP):** Explains *why* (e.g., *"30-day monsoon buildup + root-zone soil saturation + peak river flow"*).
2. **Sensor Confidence Badge:** Flags whenever river gauges are missing so officers never blindly trust a blind-spot district.
3. **Unexpected Local Factors:** Explicitly reminds officers in unregulated/urban basins (e.g., Meenachil/Kottayam) to check storm drainage and upstream cloudbursts directly.

---

## 4. Short Viva Questions & Answers

- **Q: Can this replace field officers or issue automatic sirens?**  
  **A:** *No — it is a calibrated **Human-in-the-Loop Decision-Support System**. Macro gauges cannot detect blocked urban drains or sudden unlogged dam gate releases, so it ranks districts, explains drivers via SHAP, and flags missing sensors so DDMA deploys field checks smarter.*
- **Q: Why did your 24h PR-AUC jump from `0.047` to `0.831`?**  
  **A:** *Three fixes: (1) recovering missing Wayanad/Kottayam/Alappuzha river gauges and cleaning 37 datum jumps; (2) replacing collinear rainfall API (`r=0.94`) with real ERA5-Land soil moisture (`r=0.34–0.56`); and (3) targeting objective physical river/flood hazards across 7 years instead of 5 noisy days in Oct 2021.*
- **Q: Did it catch the July 2024 monsoon surge unseen during training?**  
  **A:** *Yes — trained strictly on `2018–2021`, on **July 29, 2024** it predicted **`64.8%` CRITICAL (72h)** and **`49.0%` ALERT (24h)** for Wayanad, driven by `702.6 mm` 30-day rain, near-saturated root-zone soil (`0.485 m³/m³`), and `+2.19 sigma` river stage.*
