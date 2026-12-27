# Stage 3 Retraining, Calibration & Held-Out Evaluation Protocol

- **Branch:** `stage3-retrain` (branched from `main` at `de0d5afed21b7a7d04204f597e08a3427540330c`)
- **Audit Reference:** `outputs/VERIFICATION_REPORT.md` (`V-05`, `V-06`, `V-08`, `V-13`)
- **Execution Rule:** Commit `PROTOCOL.md` **before** running any Stage 3 dataset build, training, `2024` calibration, or `2025` dev check. Freeze code, models, and thresholds on `stage3-retrain`, then **STOP before scoring `2026`** pending explicit user approval. Do **not** modify `app_thesis_demo.py`, `live_helpers.py`, or `main`, and do **not** merge or push.

---

## 1. Data Sources, Exclusions, and Reuse Terms

| Source | Temporal Scope | Usage & Terms of Use |
|---|---|---|
| **Open-Meteo Archive (`archive-api.open-meteo.com`)** | `2018-01-01 .. 2026-12-26` (14 Kerala district centroids, `Asia/Kolkata`) | Daily `precipitation_sum` and `et0_fao_evapotranspiration`. Open access under **CC BY 4.0** (non-commercial API tier, <=10,000 req/day). |
| **NWDP / CWC River Water Level (`031`, `009`, AND recovered `015`)** | `2018-01-01 .. 2026-12-26` (hourly manual RWL) | Official Govt. of India NWDP CKAN CSV exports (`nwdp.nwic.gov.in`, Government Open Data License - India / GODL-India). Recovered Basin `015` adds 9 Kerala gauges (`KALAMPUR`, `RAMAMANGALAM`, `KALATHUKADAVU`, `KIDANGOOR`, `PULLAKKAYAR`, `KUNIYIL`, `PERUVAMPADAM`, `MADAMON`, `MALAKKARA`) identically across **all** years `2018–2026`. |
| **NWDP / CWC Daily River Discharge (`kl`)** | `2018-01-01 .. 2026-12-21` (daily manual `m3/s`) | Official Govt. of India NWDP CKAN CSV exports (`nwdp.nwic.gov.in`, GODL-India). |
| **KSEB Hydel Dams (18 dams via `amith-vp/Kerala-Dam-Water-Levels`)** | `2020-08 .. 2026-12-27` (`historic_data/*.json`, KSEB only) | Community GitHub mirror of `dams.kseb.in`. **Reuse Terms Note:** The GitHub mirror declares **no repository license (`license: None`)**; upstream `https://kseb.in/articledetail/terms_and_conditions` Clause 5 specifies **Attribution-ShareAlike 2.5 India (CC BY-SA 2.5) or later** for `kseb.in` content. Tested both **With-Dams** and **No-Dams** in Stage 3; because `2018–2019` has `100%` missing KSEB rows, keeping KSEB dams requires demonstrable `2024` gain under this protocol. |
| **District Terrain (`kerala_districts_fixed_topographic_features.csv`)** | Static (`14` districts) | Elevation, slope, HAND, TWI. |
| **Explicit Exclusions** | — | 1) **Irrigation dams (`sdma.kerala.gov.in`):** excluded (`All rights reserved` copyright, history starts Jan `2026` with `0%` inflow/spillway).<br>2) **Kerala Surface Water (`Kerala_SW`):** excluded (`0` rows in `2026`, fragmented pre-`2026` history).<br>3) **Open-Meteo Forecast Rain (`previous-runs-api`):** excluded from main model (history begins Mar `2024`, absent in `2018–2023` training). |

---

## 2. Target Label Definition & `<= 2021` Baselines

1. **Preserved `<= 2021-12-31` Station Baselines:** All rainfall (`mean`, `std`), hourly RWL reference medians (`tr_med`), station RWL (`mu_r`, `sd_r`, floor `0.15 m`), station Discharge (`mu_q`, `sd_q`, floor `0.5 m3/s`, `q_p99_train`), and `>= 90` valid-day eligibility are fit **strictly on `2018-01-01 .. 2021-12-31`**. Adding Basin `015` across all years alters both features and daily surge targets, so Phase 2.1 and rule baselines are recomputed on the exact Stage 3 `2025` split.
2. **District Mapping:** CWC stations map to their host district, except `ptm_up = {"CWC:MALAKKARA", "CWC:KALLOOPPARA", "CWC:THUMPAMON"}` which serves downstream flood-prone **Alappuzha** identically to `src/13`. Reservoir stations `CWC:IDAMALAYAR RESERVOIR` and `CWC:IDUKKI (EB)/IDUKKI ARCH RESERVOIR` are excluded.
3. **Daily Surge Label (`is_river_surge_today`):**
   - `(river_q_z_max >= 2.0)` **OR** `(river_rwl_z_max >= 2.5 AND rain_7d_sum >= 50.0)`.
   - Missing gauge days yield `0` (cannot verify exceedance without telemetry; flagged cleanly via `has_river_sensor`).
4. **Multi-Day Targets & `V-13` Split-Boundary Masking:**
   - `y_surge_24h(t) = is_river_surge_today(t + 1)`
   - `y_surge_72h(t) = max(is_river_surge_today(t + 1), is_river_surge_today(t + 2), is_river_surge_today(t + 3))`
   - **Boundary Mask (`V-13`):** Any row where `t + 1` (for `24h`) or `t + 1 .. t + 3` (for `72h`) crosses a split year boundary (`2023-12-31 -> 2024-01-01`, `2024-12-31 -> 2025-01-01`, `2025-12-31 -> 2026-01-01`) or falls outside the dataset end date is set to `NaN` so zero future-split leakage occurs.

---

## 3. Pre-2026 Datum, Spike & Missingness Rules (`V-05`, `V-06`, `V-08`)

All thresholds below are fixed using strictly `<= 2023-12-31` telemetry inspection and `<= 2021-12-31` statistics, then applied **unchanged** to `2018–2026`:

1. **Explicit Station RWL Datum & `RL_of_zeroGauge` Corrections (`V-06`):**
   - Preserve the `15` chronological/threshold rules from `src/13` (`PALAKADAVU date >= 2022-06-01 +4.10 m` is pre-`2024` and retained; `ADKASTHALA <65 +53.6`, `ARKKANNUR <50 +58.6`, `ARUVIPURAM <45 +86.2`, `CHAKKALAKUTH <7 +10.0`, `KONDAZHY <12 +29.6`, `KOTTAPURAM <8 +14.3`, `KOTTATHARA <100 +288.0`, `MANAKKAD <15 +32.0`, `MANIKAL <30 +75.0`, `MUTHANKERA <100 +705.0`, `PALLIPPADY <10 +19.0`, `POOKKAYAM <15 +29.0`, `THOTTATHINKADAVU <13 +16.7`, `VELLAIKADAVU <45 +82.8`).
   - Add `RL_of_zeroGauge` / double-offset corrections identified in `<= 2023-12-31` raw audit:
     * `CWC:ERINJIPUZHA`: `val < 7.0` -> `+9.10 m` (`RL_of_zeroGauge`)
     * `CWC:NELLIPPALLI`: `val < 9.0` -> `+12.00 m` (align `-12 m` zero-datum drops)
     * `CWC:PULAMANTHOLE`: `val < 6.0` -> `+10.40 m` (`RL_of_zeroGauge`)
     * `CWC:PUDUR`: `val < 15.0` -> `+58.00 m` (`RL_of_zeroGauge`)
     * `CWC:MANKARA`: `val < 15.0` -> `+45.00 m` (`RL_of_zeroGauge`)
     * `CWC:KALATHUKADAVU`: `val < 12.0` -> `+22.00 m` (`RL_of_zeroGauge`); `30.0 <= val <= 33.0` -> `-8.00 m` (`Jun–Aug 2020 +30m` offset alignment)
     * `CWC:PERUVAMPADAM`: `val < 10.0` -> `+18.00 m` (`RL_of_zeroGauge`); `34.0 <= val <= 55.0` -> `-18.00 m` (`Jul–Aug 2019` double-offset removal)
     * `CWC:PULLAKKAYAR`: `val < 20.0` -> `+93.465 m` (`RL_of_zeroGauge`)
     * `CWC:MADAMON`: `val < 25.0` -> `+90.00 m` (`RL_of_zeroGauge`)
     * `CWC:PALLIPPADY` additional check: `[10.0 .. 12.0]` low drop handled cleanly alongside existing `<10.0 -> +19.0` (wait: `<7.0 -> +15.0` for `rl0=15.0` is `19.8` vs `<10.0 -> +19.0`; keep `<7.0` explicit? Keep `<10.0 -> +19.0` matching `src/13`).
2. **Hourly RWL Range Guard & Daily Median Aggregation (`V-06`):**
   - Reject hourly RWL values outside `[tr_med - 5.0, tr_med + 13.0]` (drops decimal-shift glitches such as `9433 m`, `9652 m`, `430 m` while preserving extreme Kerala flood rises up to `+11.4 m` seen in `Aug 2018`).
   - Aggregate each station-day by **daily `median`** (instead of `p90`) so isolated intra-day `1–3` hour `+5 m` / `+10 m` zero-datum glitches (observed at `KALAMPUR`, `PALLIPPADY`, etc. in `<=2023`) do not corrupt daily peaks.
   - **Dry-Season Isolated RWL Jump Guard:** Drop any station-day where `|rwl_day[t] - rolling_7d_med[t-1]| > 6.0 m` AND district `rain_7d_sum < 20.0 mm` (removes isolated dry-season jumps such as `PALLIPPADY` `2020-02-12..13` `+10.44 m` without affecting wet monsoon flood waves).
3. **Daily Discharge (`Q`) Physical Spike Guard (`V-06`):**
   - Using `q_p99_train` fit strictly on `<= 2021-12-31`: reject any daily `q[t]` where `q[t] > max(1.1 * q_p99_train, 200.0)` AND either (a) `(prev_q and next_q finite AND q[t] > 5.0 * max(prev_q, next_q, 10.0))` OR (b) `(rain_7d_sum < 20.0 mm AND q[t] > 3.5 * max(prev_q_or_0, next_q_or_0, 10.0))`.
   - Anchored strictly to `<= 2023` audit spikes (`KALLOOPPARA 2018-10-20`, `KIDANGOOR 2018-11-05`, `PERUMANNU 2019-10-01`/`2021-11-04`, `AYILAM 2021-10-12`).
   - *Protocol Audit Note:* During the prior Stage 2 `2026` data audit, a dry-season `1,869 m3/s` discharge spike at `CWC:MANKARA` (`2026-01-12`) was observed; Rule 3 uses general pre-`2026` statistical/meteorological conditions (`<=2021` percentiles and dry-season neighbor ratio) rather than a `2026`-tuned date/value override.
4. **KSEB Dam Cleaning & Missingness Fixes (`V-05`, `V-08`):**
   - **`V-08` (`Banasura_Sagar`):** Set `FRL = 775.60 m` (verified against official KSEB bulletin `FRL = 775.600 m`, `ruleLevel = 775.60 m`, correcting the broken `770.0 m` JSON metadata).
   - **`V-05`:** If `waterLevel` is missing or invalid (`<=10`, `> FRL+25`, `< FRL-95`), set `dam_alert_tier = NaN` (never `0`). If `spillwayRelease` is missing or out of `[0, 15000]`, set `dam_spillway = NaN` (never `0.0`). Preserve `NaN` at district level when all mapped dams lack valid readings on a day.

---

## 4. Feature Sets, Candidate Models, Splits & Calibration

### Splits
- **Train:** `2018-01-01 .. 2023-12-31` (6 years)
- **Select & Calibrate:** `2024-01-01 .. 2024-12-31` (1 year; **only** split used to choose dam inclusion, fit Platt scaling, and choose F1 thresholds)
- **Development Sanity Check:** `2025-01-01 .. 2025-12-31` (read-only dev check; zero tuning, refitting, or feature changes permitted after viewing `2025`)
- **Sealed Final Evaluation:** `2026-01-01 .. 2026-12-26` (**LOCKED** — not evaluated until frozen commit & explicit user approval)

### Feature Groups
- **Rain + Terrain + Calendar (`15`):** `rain_1d, rain_2d_sum, rain_3d_sum, rain_7d_sum, rain_14d_sum, rain_30d_sum, rain_burst_ratio, rain_zscore, water_balance_1d, elevation, slope, hand, twi, sin_doy, cos_doy`
- **KSEB Dams (`8`):** `dam_storage_pct_max, dam_headroom_min_m, dam_rule_headroom_min_m, dam_alert_tier_max, dam_spillway_sum, dam_inflow_max, dam_outflow_sum, dam_net_inflow_max`
- **CWC Rivers (`8`):** `river_rwl_z_max, river_rwl_z_mean, river_q_z_max, river_q_z_mean, river_rwl_rise_1d, river_rwl_rise_3d, river_q_rise_1d, river_q_rise_3d`

### Candidate Models (Trained Separately for `y_surge_24h` and `y_surge_72h`)
All candidates use fixed XGBoost regularization (`n_estimators=220, max_depth=4, min_child_weight=15, learning_rate=0.04, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, reg_alpha=1.0, scale_pos_weight=sqrt(neg/pos), random_state=42`):
1. `With-River + No-Dams` (`23` features)
2. `With-River + With-Dams` (`31` features)
3. `No-River + No-Dams` (`15` features)
4. `No-River + With-Dams` (`23` features)

### `2024` Calibration, Dam Selection & Reliability Stop Gate
1. **Sample-Size Stop Gate:** On `2024` (`y_surge_24h` and `y_surge_72h`), require **`>= 25` positive district-days AND `>= 5` separate district surge events across `>= 2` distinct calendar months**. If `2024` falls below either floor, **STOP** training/calibration and report that `2024` is insufficient for reliable calibration.
2. **Dam Inclusion Rule:** Keep KSEB Dam features in a branch (`With-River` or `No-River`) **ONLY IF** `AP_2024(With-Dams) >= AP_2024(No-Dams) + 0.005`; otherwise select the simpler `No-Dams` candidate.
3. **Platt Scaling & Alert Thresholds:** Fit 2-parameter Logistic Regression Platt scaling (`logits -> calibrated probability`) strictly on `2024` outputs for each selected model. Set:
   - `Alert`: probability maximizing `F1` on `2024` (`p in [0.10, 0.80]`)
   - `Watch`: `max(0.10, round(0.5 * Alert, 2))`
   - `Critical`: `min(0.85, max(0.55, round(Alert + 0.25, 2)))`

---

## 5. Evaluation Metrics, Separate Events & Pre-Committed "Better" Rule

### Separate Event Counting Definition
- A **separate district surge event** is a maximal sequence of `is_river_surge_today == 1` (or target positive) days in a single district separated from the previous surge in that same district by **`>= 2` consecutive `0` days** (`1`-day dips inside a multi-day hydrograph merge into one event).
- A **statewide episode** is a cluster of dates where `>= 1` district is positive, separated by **`>= 2` zero-district dates**.
- **Event Recall:** Fraction of separate target spells during which the model triggers `>= Alert` on at least one day of the spell (or inside `[t_start - 1, t_end]` for lead predictions).

### Comparators (All Recomputed on Stage 3 `031 + 009 + 015` Targets)
> **Post-2025-Dev Amendment (without touching any model, feature, `2024` threshold, or sealed `2026`):** After inspecting the `2025` dev check, it was found that Section 5 originally specified `Today River Rule` only as the binary `is_river_surge_today == 1` flag (`AP = 0.4283` / `0.3728`), whereas Phase 2.1 (`src/15#L206`) scored the continuous max river z-score (`max(river_q_z_max, river_rwl_z_max)`). Both versions are now reported side-by-side (`2024`, `2025`, and one-shot `2026`), and the `With-River` superiority bar explicitly requires beating the **continuous** river z-score comparator.

1. **Recomputed `Phase 2.1` frozen model** (scored on the updated features/targets in both River-Present and River-Missing routing).
2. **`Today River Rule` (both versions reported):**
   - **Continuous River Z-Score (`src/15#L206` comparator):** `max(river_q_z_max.fillna(-5), river_rwl_z_max.fillna(-5))` for ranking (`AP` / `ROC_AUC`), paired with threshold `>= 2.0` (`Rule: Today River Z>=2 (cont AP, Z>=2 bin)`).
   - **Binary Persistence Flag:** `is_river_surge_today == 1` used as both score and trigger (`Rule: Persistence (Today Surge bin)`), plus continuous score paired with the exact surge trigger (`Rule: Today River Z (cont AP, surge bin)`).
3. **`Rain 3d Rule`:** Pre-2025 `rain_3d_sum >= 80 mm` (`24h`) / `>= 70 mm` (`72h`) threshold rule, plus continuous `rain_3d_sum` AP.

### Pre-Committed Definition of "Better" (Evaluated on Sealed `2026` Only Once Approved)
For each horizon (`24h` and `72h`), a frozen Stage 3 model is declared **better** than its comparators **ONLY IF all criteria hold simultaneously**:

- **With-River Model vs Continuous & Binary `Today River Rule` and Recomputed `Phase 2.1 (With-River)`:**
  1. `AP >= max(AP(Today River Continuous Z), AP(Persistence bin), AP(Recomputed Phase 2.1 With-River)) + 0.020`, AND
  2. At its frozen `2024` Alert threshold, achieves **strictly higher F1** than ALL three river comparators (`Rule: Today River Z>=2`, `Rule: Persistence bin`, and `Recomputed Phase 2.1 With-River`), AND achieves **`>= +5.0` percentage points higher New-Onset Recall** (`is_river_surge_today == 0` days) than `Persistence (bin)` (`0%` by definition), while maintaining `Precision >= 0.25` and `FPR <= 5.0%`.

- **No-River Model vs `Rain 3d Rule` and Recomputed `Phase 2.1 (No-River)`:**
  1. `AP >= max(AP(Rain 3d continuous & binary), AP(Recomputed Phase 2.1 No-River)) + 0.020`, AND
  2. At its frozen `2024` Alert threshold, achieves **strictly higher F1** than the binary `Rain 3d Rule` (`>= 80 mm` for `24h`; `>= 70 mm` for `72h`) without producing more false-positive district-days than that binary rule.

- **Overall System Claim:** Both branches are judged separately; the live-capable `No-River` branch must not be described as "better overall" unless it independently satisfies its `No-River` F1 and AP criteria against the simple rain rule.

If any criterion is not met on `2026`, Stage 3 must candidly report the failure and retain/recommend the simpler baseline.
