# Hydrology Data Audit & Verification Report
**Kerala Flood Early Warning System Thesis (2018–2021 Scope: Train 2018–2019, Gap 2020, Test 2021)**  
**Auditor:** Antigravity Hydrology Data Auditor  
**Date of Audit:** 2026-11-23  
**Audit Scope & Environment:** Deterministic Parsing via Python (`pandas`, `pdfplumber`) & Direct Primary-Source Retrieval  

---

## Executive Summary

This audit report delivers an exhaustive, ground-truth verification of all hydrological, meteorological, terrain, and disaster event impact datasets required for the Kerala Flood Early Warning System (EWS) thesis. Following strict audit protocols, **no values have been inferred or summarized from memory**. Every station name, coordinate, row count, date range, and impact figure has been parsed deterministically from local files or primary government repositories (NWDP CKAN portal, CWC 2025 8th Edition Station Book, KSDMA official event reports and memoranda, and Press Information Bureau releases).

---

## 1. Local Workspace Audit (Terminal / Python)

A recursive scan of the local thesis workspace (`D:\FLOOD`) and associated project directories was conducted to inventory all CHIRPS rainfall, terrain/HAND, and flood label datasets.

### Deterministic Workspace File Inventory

| Relative Path | Format | Row Count | Column Count | Column Names | Min Date / Timestamp | Max Date / Timestamp | Data Integrity Notes |
|:---|:---|---:|---:|:---|:---|:---|:---|
| `Data\kerala_districts_daily_chirps_2018_2024_real.csv` | CSV | 35,798 | 3 | `['district', 'date', 'precipitation']` | `2018-01-01` | `2024-12-366` *(Anomaly: see note)* | **Critical Date Format Anomaly**: Dates beyond day 31 contain string concatenation of Day-of-Year (e.g. `2018-02-32` through `2024-12-366`). Exactly 32,760 rows require DOY conversion. |
| `Data\kerala_districts_fixed_topographic_features.csv` | CSV | 14 | 5 | `['ADM2_NAME', 'elevation', 'slope', 'hand', 'twi']` | N/A | N/A | Static terrain features for all 14 Kerala districts. `hand` (Height Above Nearest Drainage), `elevation`, `slope`, `twi` (Topographic Wetness Index). Zero missing values. |
| `Data\ground_truth_labels_2018_2019_2021_FINAL_v1.csv` | CSV | 10,290 | 5 | `['date', 'district', 'ground_truth_risk', 'label_granularity', 'source']` | `2018-05-01` | `2021-12-31` | Master thesis ground-truth target label table. Daily risk tiers (0 to 3) for all 14 districts across 735 dates (train 2018–2019: 488 days, test 2021: 245 days). 9,702 default normal, 588 active disaster-scaled rows. |
| `Data\ground_truth_labels_2018_2019_2021_FINAL_v1.txt` | TXT / CSV | 10,290 | 5 | `['date', 'district', 'ground_truth_risk', 'label_granularity', 'source']` | `2018-05-01` | `2021-12-31` | Text mirror of the master modeling ground-truth table. Identical schema and row count. |
| `Data\river_discharge_manual_daily_cwc_kl_2001_2025.csv` | CSV | 218,839 | 20 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Data Acquisition Time', 'Manual Daily River Water Discharge (m3/sec)']` | `2001-01-01 08:00` | `2025-12-31 09:00` | CWC manual daily river discharge for Kerala stations (2001–2025). Zero missing values in primary discharge column. |
| `Data\river_discharge_manual_daily_kerala_sw_kl_2001_2025.csv` | CSV | 4,904 | 20 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Data Acquisition Time', 'Manual Daily River Water Discharge (m3/sec)']` | `2011-01-01 07:30` | `2011-12-31 16:00` | Kerala SW manual daily river discharge. Spans calendar year 2011 only; does not cover 2018–2021 thesis window. |
| `Data\rwl_manual_hr_cwc_031_1991_2020.csv` | CSV | 1,294,117 | 23 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Is_DischargeDataAvailable', 'RL_of_zeroGauge', 'MeanSeaLevel', 'Data Acquisition Time', 'River Water Level Manual Hourly (meter)']` | `1991-01-01 08:00` | `2020-12-31 23:00` | CWC manual hourly river water level for Basin 031 (Tadri to Kanyakumari). Fully covers thesis train window (2018–2019) and gap year (2020). |
| `Data\rwl_manual_hr_cwc_031_2021_2025.csv` | CSV | 1,165,076 | 23 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Is_DischargeDataAvailable', 'RL_of_zeroGauge', 'MeanSeaLevel', 'Data Acquisition Time', 'River Water Level Manual Hourly (meter)']` | `2021-01-01 00:00` | `2025-12-31 23:00` | CWC manual hourly river water level for Basin 031. Fully covers thesis test window (2021). |
| `Data\rwl_tel_hr_kerala_sw_015_2021_2025.csv` | CSV | 23,913 | 23 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Is_DischargeDataAvailable', 'RL_of_zeroGauge', 'MeanSeaLevel', 'Data Acquisition Time', 'River Water Level Telemetry Hourly (meter)']` | `2021-04-17 11:15` | `2025-03-10 14:00` | Kerala SW telemetry hourly water level for Basin 015 (Tapi to Tadri / Northern Kerala). Active starting April 2021. |
| `Data\rwl_tel_hr_kerala_sw_031_2021_2025.csv` | CSV | 107,064 | 23 | `['SlNo', 'Station', 'Agency', 'State LGD Code', 'State', 'District LGD Code', 'District', 'Tehsil', 'Block', 'Village', 'River', 'Basin', 'Tributary', 'Subtributary', 'SubSubtributary', 'Local River', 'Latitude', 'Longitude', 'Is_DischargeDataAvailable', 'RL_of_zeroGauge', 'MeanSeaLevel', 'Data Acquisition Time', 'River Water Level Telemetry Hourly (meter)']` | `2021-06-11 20:00` | `2025-03-10 14:00` | Kerala SW telemetry hourly water level for Basin 031 (Tadri to Kanyakumari). Active starting June 2021. |

---

## 2. NWDP River Gauges (CKAN Portal Verification & Gauge Analysis)

Direct inspection of the National Water Data Portal (NWDP) CKAN repository (`https://nwdp.nwic.gov.in/`) was performed for the parent datasets requested.

### 2.1 NWDP Parent Datasets & Kerala Resource Audit

#### Dataset A: Central Water Commission (CWC)
1. **Parent Dataset: River Velocity & Discharge (Manual - Daily), Central Water Commission (CWC)**  
   *CKAN Package Name:* `river-velocity-discharge-manual-daily-central-water-commission-cwc`
   - `River Velocity and Discharge CWC Kerala (2021 - 2025) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/e419941b-219b-45d9-9b38-85eca86b61cf/resource/94473092-13a3-4e5e-901e-cc55202813d3/download/river_velocity_discharge_manual_daily_cwc_kl_2021_2025.csv` (Span: 2021–2025)
   - `River Velocity and Discharge CWC Kerala (2026 - 2030) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/e419941b-219b-45d9-9b38-85eca86b61cf/resource/ba7ee771-82f6-4310-8b48-dda6be029cbf/download/river_velocity_discharge_manual_daily_cwc_kl_2026_2030.csv` (Span: 2026–2030)
2. **Parent Dataset: River Discharge (Manual - Daily), Central Water Commission (CWC)**  
   *CKAN Package Name:* `river-discharge-manual-dailly-central-water-commission-cwc`
   - `River Discharge Central Water Commission (CWC), Kerala (1950 - 2000) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/08fa3fd0-7861-471d-a295-27c1b239d1fa/resource/7132d8ae-3174-408d-8ef3-37aa00752787/download/riverdischarge_manual_daily_cwc_kl_1950_2000.csv` (Span: 1950–2000)
   - `River Discharge CWC Kerala (2001 - 2025) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/08fa3fd0-7861-471d-a295-27c1b239d1fa/resource/c3cbe74d-2442-4496-aab2-21e8b5faa12e/download/river_discharge_manual_daily_cwc_kl_2001_2025.csv` (Span: 2001–2025)
   - `River Discharge CWC Kerala (2026 - 2030) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/08fa3fd0-7861-471d-a295-27c1b239d1fa/resource/4c771ce1-6646-4dbc-9984-e40a3d5bd21f/download/river_discharge_manual_daily_cwc_kl_2026_2030.csv` (Span: 2026–2030)
3. **Parent Dataset: River Water Level (Manual - Hourly), Central Water Commission (CWC)**  
   *CKAN Package Name:* `river-water-level-manual-hourly-cwc-subernarekha`
   - `River Water Level Manual Hourly CWC West flowing rivers from Tadri to Kanyakumari (1991-2020)`:  
     `https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/c94d9352-442c-4e99-ade4-537eebc251f4/download/rwl_manual_hr_cwc_031_1991_2020.csv` (Span: 1991–2020)
   - `River Water Level CWC West flowing rivers from Tadri to Kanyakumari (2021 - 2025) Manual Hourly`:  
     `https://nwdp.nwic.gov.in/dataset/d951a09c-6cf8-470e-be77-e80116f13d34/resource/a9f5d910-e360-42e0-a45c-637310b009c4/download/rwl_manual_hr_cwc_031_2021_2025.csv` (Span: 2021–2025)
4. **Parent Dataset: River Water Level (Telemetry - Hourly), Central Water Commission (CWC)**  
   *CKAN Package Name:* `river-water-level-telemetry-hourly-central-water-commission-cwc`
   - Resources available: Basins 003, 004, 005, 006, 007, 008, 009, 010, 011, 012, 013, 014, 015, and 27.  
   - **Kerala Basin 031 ("West flowing rivers from Tadri to Kanyakumari") is NOT CONFIRMED / NOT PUBLISHED on NWDP**. CWC does not publish telemetry hourly water level CSVs for Basin 031.
5. **Parent Dataset: River Discharge (Telemetry - Hourly), Central Water Commission (CWC)**  
   *CKAN Package Name:* `river-discharge-telemetry-hourly-central-water-commission-cwc`
   - Resources available: Arunachal Pradesh, J&K, Ladakh, Odisha, Sikkim, Uttarakhand, West Bengal.  
   - **Kerala is NOT CONFIRMED / NOT PRESENT**. CWC has no hourly telemetry discharge dataset for Kerala on NWDP.

#### Dataset B: Kerala Surface Water Department (`organization=kerala-sw`)
1. **Parent Dataset: River Water Level (Telemetry - Hourly), Kerala Surface Water Department**  
   *CKAN Package Name:* `river-water-level-telemetry-hourly-kerala-surface-water-department`
   - `River Water Level Telemetry Hourly Kerala SW (1991-2020)`:  
     `https://nwdp.nwic.gov.in/dataset/1a00209e-c864-4c1c-bc82-b5e2d8ecb66e/resource/3185f4a0-0fbb-4afd-b0cd-7d53790088ac/download/rwl_tele_hr_kerala-sw_999_1991_2020.csv` (Span: Nominally 1991–2020; Deterministic check reveals only 122 rows covering 2014–2016 for 3 stations; **ZERO rows for 2018–2020**).
   - `River Water Level Kerala_SW West flowing rivers from Tadri to Kanyakumari (2021 - 2025) Telemetry Hourly`:  
     `https://nwdp.nwic.gov.in/dataset/1a00209e-c864-4c1c-bc82-b5e2d8ecb66e/resource/a6de190e-40b6-484b-ad4c-a9f811f061ba/download/rwl_tel_hr_kerala_sw_031_2021_2025.csv` (Span: 2021–2025)
   - `River Water Level Kerala_SW West flowing rivers from Tapi to Tadri (2021 - 2025) Telemetry Hourly`:  
     `https://nwdp.nwic.gov.in/dataset/1a00209e-c864-4c1c-bc82-b5e2d8ecb66e/resource/c9101c7b-704c-4737-aa62-47c09b52062d/download/rwl_tel_hr_kerala_sw_015_2021_2025.csv` (Span: 2021–2025)
   - `River Water Level Kerala_SW - (2021 - 2025) Telemetry Hourly`:  
     `https://nwdp.nwic.gov.in/dataset/1a00209e-c864-4c1c-bc82-b5e2d8ecb66e/resource/0af0acba-517c-4278-bf77-ff137eb3c2cf/download/rwl_tel_hr_kerala_sw_999_2021_2025.csv` (Span: 2021–2025)
   - `River Water Level Kerala_SW West flowing rivers from Tadri to Kanyakumari (2026 - 2030) Telemetry Hourly`:  
     `https://nwdp.nwic.gov.in/dataset/1a00209e-c864-4c1c-bc82-b5e2d8ecb66e/resource/d021ec1f-187d-431f-a3bf-1de36058fe7c/download/rwl_tel_hr_kerala_sw_031_2026_2030.csv` (Span: 2026–2030)
2. **Parent Dataset: River Discharge (Manual - Daily), Kerala Surface Water Department**  
   *CKAN Package Name:* `river-discharge-manual-dailly-kerala-surface-water-department`
   - `River Discharge Kerala_SW Kerala (2001 - 2025) Manual Daily`:  
     `https://nwdp.nwic.gov.in/dataset/f0a64d82-85da-4167-b6b9-bdd25bd5134c/resource/2e11c8e9-318c-48c5-950f-5e8303f731e5/download/river_discharge_manual_daily_kerala_sw_kl_2001_2025.csv` (Span: 2001–2025; internal data restricted to year 2011).

### Specifically Verified Audit Inquiries:
1. **Does CWC have 2018–2020 Kerala CSVs?**  
   - **Velocity/Discharge Manual Daily:** **NO** in the Velocity & Discharge package (only 2021–2025 is provided). **YES** in the separate River Discharge package (`river_discharge_manual_daily_cwc_kl_2001_2025.csv`).
   - **Hourly River Water Level:** **YES** via CWC Manual Hourly Basin 031 (`rwl_manual_hr_cwc_031_1991_2020.csv`), which covers 1991 through 2020-12-31.
   - **Hourly Telemetry:** **NO**. CWC Hourly Telemetry does not have any resource for Basin 031 / Kerala on NWDP (**NOT CONFIRMED**).
2. **Does Kerala SW have 2021+ Kerala CSVs?**  
   - **YES**. Kerala SW has extensive hourly telemetry coverage starting in 2021 across Basin 031 (`rwl_tel_hr_kerala_sw_031_2021_2025.csv`), Basin 015 (`rwl_tel_hr_kerala_sw_015_2021_2025.csv`), and Statewide (`rwl_tel_hr_kerala_sw_999_2021_2025.csv`).

---

### 2.2 Deterministic Station Gauge Verification Tables

The following tables were generated by running a deterministic Python script using `pandas` on all downloaded NWDP CSV files in `audit_downloads/nwdp/`.

#### Table 2.2.A: Central Water Commission (CWC) Stations

| station_name                      | river         | district           | min_date         | max_date         |   total_rows | %_missing   |
|:----------------------------------|:--------------|:-------------------|:-----------------|:-----------------|-------------:|:------------|
| ADDOOR                            | Gurpur        | Dakshin Kannada    | 1998-08-21 08:00 | 2025-12-31 23:00 |        72515 | 0.00%       |
| ADKASTHALA                        | Shiriya       | KASARAGOD          | 2012-08-01 11:00 | 2025-12-31 23:00 |        40678 | 0.00%       |
| AMBARAMPALAYAM                    | Bharathapuzha | Coimbatore         | 1991-01-01 08:00 | 2025-12-31 19:00 |        85475 | 0.00%       |
| ARANGALI                          | Periyar       | THRISSUR           | 2001-01-01 08:00 | 2025-12-31 23:00 |        66368 | 0.00%       |
| ARKKANNUR                         | Ithikkara     | Kollam             | 2012-08-01 11:00 | 2025-12-31 23:00 |        44225 | 0.00%       |
| ARUVIPURAM                        | Neyyar        | THIRUVANANTHAPURAM | 2012-08-01 11:00 | 2025-12-31 23:00 |        44824 | 0.00%       |
| ASHRAMAM                          | Pazhayar      | Kanyakumari        | 1996-04-01 08:00 | 2025-12-31 23:00 |        75169 | 0.00%       |
| AVERSHE                           | Sita          | Udupi              | 2012-01-01 08:00 | 2025-12-31 23:00 |        57930 | 0.00%       |
| AYILAM                            | Vamanapuram   | THIRUVANANTHAPURAM | 1991-01-01 08:00 | 2025-12-31 23:00 |        91670 | 0.00%       |
| BANTWAL                           | Netravathi    | Dakshin Kannada    | 1991-01-01 08:00 | 2025-12-31 23:00 |        83093 | 0.00%       |
| CHAKKALAKUTH                      | Kudhirapuzha  | MALAPPURAM         | 2009-08-18 15:00 | 2025-12-31 23:00 |        40754 | 0.00%       |
| ERINJIPUZHA                       | Payaswani     | KASARAGOD          | 2001-01-01 08:45 | 2025-12-31 23:00 |        67163 | 0.00%       |
| HALADI                            | Haladi        | Udupi              | 1991-01-01 08:00 | 2025-12-31 23:00 |        82816 | 0.00%       |
| IDAMALAYAR RESERVOIR              | Periyar       | ERNAKULAM          | 2019-06-10 19:00 | 2025-12-31 22:00 |        13182 | 0.00%       |
| IDUKKI (EB)/IDUKKI ARCH RESERVOIR | Periyar       | IDUKKI             | 2019-06-10 10:00 | 2025-12-31 22:00 |        13009 | 0.00%       |
| KALAMPUR                          | Muvattupuzha  | ERNAKULAM          | 2001-01-01 08:00 | 2025-12-31 09:00 |         9463 | 0.00%       |
| KALATHUKADAVU                     | Meenachil     | KOTTAYAM           | 2019-07-23 08:30 | 2025-09-19 08:00 |         2839 | 0.00%       |
| KALLOOPPARA                       | Pamba         | PATHANAMTHITTA     | 1991-01-01 08:00 | 2025-12-31 23:00 |        93752 | 0.00%       |
| KARATHODU                         | Kadalundi     | MALAPPURAM         | 2001-01-01 08:00 | 2025-12-31 23:00 |        67777 | 0.00%       |
| KIDANGOOR                         | Meenachil     | KOTTAYAM           | 2001-01-01 08:00 | 2025-11-15 08:00 |         9493 | 0.00%       |
| KONDAZHY                          | Bharatapuzha  | Trichur            | 2019-07-01 08:00 | 2025-12-31 23:00 |        36929 | 0.00%       |
| KOTTAPURAM                        | Keecheri      | THRISSUR           | 2019-06-26 08:00 | 2025-12-31 23:00 |        37399 | 0.00%       |
| KOTTATHARA                        | Cauvery       | PALGHAT            | 2017-06-15 13:30 | 2025-12-31 08:00 |         4183 | 0.00%       |
| KUMBIDI                           | Bharathapuzha | PALAKKAD           | 2001-01-01 08:00 | 2025-11-05 16:00 |        66505 | 0.00%       |
| KUNIYIL                           | Chaliyar      | MALAPPURAM         | 2001-01-01 08:30 | 2025-10-31 08:15 |        10325 | 0.00%       |
| KUTTYADI                          | Kuttyadi      | KOZHIKODE          | 2001-01-01 09:00 | 2025-12-31 23:00 |        68778 | 0.00%       |
| KUZHITHURAI                       | Thambraparni  | Kanyakumari        | 1997-11-26 13:00 | 2025-12-31 23:00 |        69885 | 0.00%       |
| MADAMON                           | Pamba         | PATHANAMTHITTA     | 2019-06-28 08:45 | 2025-12-29 08:00 |         3968 | 0.00%       |
| MALAKKARA                         | Pamba         | PATHANAMTHITTA     | 2001-01-01 08:00 | 2025-03-31 08:00 |         9904 | 0.00%       |
| MANAKKAD                          | Muvattupuzha  | IDUKKI             | 2019-06-13 08:00 | 2025-12-27 09:00 |        36942 | 0.00%       |
| MANIKAL                           | Pamba         | KOTTAYAM           | 2019-07-01 08:00 | 2025-12-31 16:00 |        38839 | 0.00%       |
| MANKARA                           | Bharathapuzha | PALAKKAD           | 2001-01-01 08:30 | 2025-12-31 16:00 |        65735 | 0.00%       |
| MUTHANKERA                        | Cauvery       | WAYANAD            | 2001-01-01 08:30 | 2025-08-02 09:00 |         9858 | 0.00%       |
| NEELEESWARAM                      | Periyar       | ERNAKULAM          | 2001-01-01 09:15 | 2025-12-31 16:00 |        67042 | 0.00%       |
| NELLIPPALLI                       | Kallada       | Kollam             | 2012-08-01 11:00 | 2025-12-31 23:00 |        43024 | 0.00%       |
| PALAKADAVU                        | Sani          | THRISSUR           | 2019-06-06 08:00 | 2025-12-31 23:00 |        38846 | 0.00%       |
| PALLIPPADY                        | Muvattupuzha  | ERNAKULAM          | 2019-06-11 08:30 | 2025-12-31 23:00 |        39911 | 0.00%       |
| PATTAZHY                          | Kallada       | Kollam             | 1991-01-01 08:00 | 2025-12-31 23:00 |        94696 | 0.00%       |
| PERUMANNU                         | Valapatnam    | KANNUR             | 2001-01-01 09:15 | 2025-12-31 23:00 |        68883 | 0.00%       |
| PERUVAMPADAM                      | Chaliyar      | MALAPPURAM         | 2019-06-20 08:00 | 2025-09-30 08:00 |         3503 | 0.00%       |
| POOKKAYAM                         | Chandragiri   | KASARAGOD          | 2009-08-18 15:00 | 2025-12-31 23:00 |        41017 | 0.00%       |
| PUDUR                             | Bharathapuzha | PALAKKAD           | 2001-01-01 08:00 | 2025-12-31 16:00 |        62587 | 0.00%       |
| PULAMANTHOLE                      | Bharathapuzha | PALAKKAD           | 2001-01-01 08:30 | 2025-12-31 23:00 |        69248 | 0.00%       |
| PULIKUKKU                         | Kumaradhara   | Dakshin Kannada    | 2012-08-01 11:00 | 2025-12-31 23:00 |        38266 | 0.00%       |
| PULLAKKAYAR                       | Pamba         | KOTTAYAM           | 2019-09-18 09:15 | 2025-08-20 08:00 |         2907 | 0.00%       |
| RAMAMANGALAM                      | Muvattupuzha  | ERNAKULAM          | 2001-01-01 09:37 | 2025-12-31 08:00 |        10077 | 0.00%       |
| SANOOR                            | Shambhavi     | Udupi              | 2012-08-01 11:00 | 2025-12-31 23:00 |        36409 | 0.00%       |
| SANTEGULI                         | Aghanashini   | Uttara Kannada     | 1991-01-01 08:00 | 2025-12-31 23:00 |       159184 | 0.00%       |
| THIRUVARAMBU                      | Kodaiyar      | Kanyakumari        | 2012-08-01 11:00 | 2025-12-31 23:00 |        40885 | 0.00%       |
| THIRUVATTAR                       | Kodaiyar      | Kanyakumari        | 2012-08-01 11:00 | 2025-12-31 23:00 |        40789 | 0.00%       |
| THOTTATHINKADAVU                  | Chaliyar      | KOZHIKODE          | 2019-06-01 00:00 | 2025-12-31 23:00 |        41166 | 0.00%       |
| THUMPAMON                         | Pamba         | PATHANAMTHITTA     | 1991-01-01 08:00 | 2025-12-31 23:00 |        92613 | 0.00%       |
| VANDIPERIYAR                      | Periyar       | IDUKKI             | 1999-04-19 08:00 | 2025-12-31 23:00 |        91637 | 0.00%       |
| VELLAIKADAVU                      | Karamana      | THIRUVANANTHAPURAM | 2012-08-01 11:00 | 2025-12-31 23:00 |        40907 | 0.00%       |
| YENNEHOLE                         | Swarna        | Udupi              | 2012-01-01 08:00 | 2025-12-31 23:00 |        57860 | 0.00%       |

#### Table 2.2.B: Kerala Surface Water Department (Kerala SW) Stations

| station_name                 | river       | district           | min_date         | max_date         |   total_rows | %_missing   |
|:-----------------------------|:------------|:-------------------|:-----------------|:-----------------|-------------:|:------------|
| ANGADIMOGAR                  | -           | KASARAGOD          | 2021-06-15 22:05 | 2022-11-25 15:00 |        12830 | 0.00%       |
| AYIROOR                      | Vamanapuram | THIRUVANANTHAPURAM | 2011-01-01 08:15 | 2011-12-01 08:30 |           11 | 0.00%       |
| AYOOR                        | Ithikkara   | Kollam             | 2011-01-01 08:15 | 2011-12-20 08:15 |           11 | 0.00%       |
| BANGLAMKADAVU                | -           | PATHANAMTHITTA     | 2021-05-31 15:25 | 2024-06-21 01:00 |        15877 | 0.00%       |
| CHAMPAKULAM                  | -           | Alappuzha          | 2021-05-29 12:00 | 2024-10-04 09:30 |        21083 | 0.00%       |
| CHERPAD                      | Mahi        | KOTTAYAM           | 2011-01-22 04:15 | 2011-12-14 12:15 |          704 | 0.00%       |
| CHITATHUPARA                 | -           | MALAPPURAM         | 2021-06-10 19:00 | 2025-03-10 06:00 |        16778 | 0.00%       |
| ERAPUZHA                     | -           | Alappuzha          | 2021-06-02 08:55 | 2025-03-10 14:00 |        21504 | 0.00%       |
| F.C.S. MANANTHAVADI          | Luni        | WAYANAD            | 2011-01-01 08:30 | 2022-11-25 15:00 |        13885 | 0.00%       |
| KADIYANGAD                   | -           | KOZHIKODE          | 2011-01-01 08:00 | 2022-11-25 15:00 |        10176 | 0.00%       |
| KAINAKARI                    | -           | Alappuzha          | 2021-05-29 14:35 | 2025-03-10 14:00 |        21616 | 0.00%       |
| KARIMPUZHA                   | Kim         | MALAPPURAM         | 2011-01-01 09:05 | 2011-12-31 09:05 |          372 | 0.00%       |
| KAVALAM                      | -           | Alappuzha          | 2016-04-17 09:00 | 2025-03-10 14:00 |        21280 | 0.00%       |
| KELOTHKADAVE                 | -           | WAYANAD            | 2011-01-01 08:30 | 2011-12-01 08:30 |           12 | 0.00%       |
| KIDANGARA                    | -           | KOTTAYAM           | 2021-05-29 12:00 | 2022-11-25 15:00 |        15431 | 0.00%       |
| KOLLAKADAVU_GD               | Kim         | Alappuzha          | 2011-01-01 08:30 | 2011-12-01 08:30 |           12 | 0.00%       |
| KONNI_GD                     | Kim         | PATHANAMTHITTA     | 2011-01-01 08:30 | 2011-12-31 08:30 |          365 | 0.00%       |
| KOODATHAI                    | Kumaradhara | KOZHIKODE          | 2011-01-01 08:00 | 2022-11-05 10:00 |        15318 | 0.00%       |
| KUTHIRAPUZHA                 | Und         | MALAPPURAM         | 2011-01-01 08:00 | 2011-11-01 08:00 |           11 | 0.00%       |
| MALAYATTOOR KODANAD BRIDGE   | -           | ERNAKULAM          | 2021-06-09 19:45 | 2022-11-25 15:00 |        14107 | 0.00%       |
| MAMAM                        | -           | THIRUVANANTHAPURAM | 2011-01-01 08:15 | 2011-12-01 08:15 |           12 | 0.00%       |
| MANGATTUKADAVU               | Kumaradhara | THIRUVANANTHAPURAM | 2011-01-01 08:15 | 2025-03-10 14:00 |        35849 | 0.00%       |
| MANIYAR DAM                  | -           | PATHANAMTHITTA     | 2021-05-31 17:25 | 2025-03-10 14:00 |        21413 | 0.00%       |
| MARUTHANKUZHY                | Karamana    | THIRUVANANTHAPURAM | 2011-02-10 08:15 | 2024-09-13 14:30 |        19664 | 0.00%       |
| MERUVAMBAI                   | Kumaradhara | KANNUR             | 2011-01-01 08:15 | 2022-11-25 15:00 |        14903 | 0.00%       |
| MUNDAKAYAM_GD                | Pamba       | KOTTAYAM           | 2011-05-01 09:15 | 2011-12-01 09:15 |            7 | 0.00%       |
| MUTHANGA (PONKUZHI)          | Narmada     | WAYANAD            | 2011-01-01 07:30 | 2011-12-31 07:30 |          789 | 0.00%       |
| NERIYAMANGALAM               | Saraswati   | ERNAKULAM          | 2021-12-20 19:15 | 2022-11-25 15:00 |         8880 | 0.00%       |
| OTTASEKHARAMANGALAM          | Kalinadi    | THIRUVANANTHAPURAM | 2011-01-01 08:15 | 2025-03-10 14:00 |        23925 | 0.00%       |
| PALA                         | -           | KOTTAYAM           | 2021-06-05 16:40 | 2022-11-25 15:00 |        15771 | 0.00%       |
| PALLIPAD                     | -           | Alappuzha          | 2021-06-01 15:20 | 2024-09-18 19:00 |        20648 | 0.00%       |
| PANAVALLY                    | -           | Alappuzha          | 2021-06-06 16:15 | 2025-03-10 14:00 |        21294 | 0.00%       |
| PATHIPALAM                   | -           | KANNUR             | 2021-06-13 12:00 | 2024-10-04 09:30 |        18051 | 0.00%       |
| PUNNAMADA                    | -           | Alappuzha          | 2017-04-10 09:30 | 2025-03-10 14:00 |        21520 | 0.00%       |
| PUNNAPUZHA                   | Sani        | MALAPPURAM         | 2011-01-01 08:45 | 2011-12-01 08:45 |           12 | 0.00%       |
| RAMAMANGALAM BRIDGE          | -           | ERNAKULAM          | 2021-06-09 11:40 | 2025-03-10 08:30 |        21230 | 0.00%       |
| THANNEERMUKKOM PROJECT JETTY | -           | Alappuzha          | 2021-06-03 12:30 | 2024-10-04 09:30 |        20205 | 0.00%       |
| THANNEERMUKKOM PUBLIC JETTY  | -           | Alappuzha          | 2021-06-03 14:55 | 2025-03-10 05:00 |        25551 | 0.00%       |
| THONDARA                     | -           | Alappuzha          | 2011-01-01 08:30 | 2011-12-01 08:30 |           12 | 0.00%       |
| THOTTAPPALLY                 | -           | Alappuzha          | 2021-05-29 17:20 | 2025-03-10 14:00 |        20412 | 0.00%       |
| TRINAYAKUDAM                 | -           | KOTTAYAM           | 2021-06-06 12:10 | 2025-03-10 14:00 |        19031 | 0.00%       |
| VALAYINKIL                   | Banas       | THIRUVANANTHAPURAM | 2011-01-01 08:15 | 2011-12-01 08:15 |           12 | 0.00%       |
| VALLAMKULAM                  | -           | PATHANAMTHITTA     | 2021-05-31 12:30 | 2024-08-17 21:30 |        15797 | 0.00%       |
| VAMANAPURAM                  | Luni        | THIRUVANANTHAPURAM | 2011-01-01 09:30 | 2011-12-01 09:00 |           12 | 0.00%       |
| VANIMAL                      | -           | KOZHIKODE          | 2011-01-01 09:00 | 2022-07-21 07:00 |         9907 | 0.00%       |
| VAZHALIKKAVU                 | -           | THRISSUR           | 2021-12-20 18:00 | 2024-06-09 01:30 |         8633 | 0.00%       |
| VEEYAPURAM                   | -           | Alappuzha          | 2021-05-29 21:00 | 2024-10-04 09:30 |        21072 | 0.00%       |
| VELLUR                       | -           | KANNUR             | 2014-01-01 07:30 | 2022-11-25 15:00 |        15084 | 0.00%       |

---

## 3. CWC 2025 Station Book (8th Edition PDF Extraction)

The official 8th Edition metadata compendium *Hydrological Observation Stations in India (as on 01.01.2025)* (18,510,624 bytes) was retrieved directly from CWC (`https://cwc.gov.in/sites/default/files/ho-metadata-book-2025final-publishedsigned.pdf`) and saved to `audit_downloads/ho-metadata-book-2025final-publishedsigned.pdf`.

Using `pdfplumber`, stations matching the Task 2 Kerala stations were extracted from the South Western Rivers Division (Kochi) and Southern Rivers Division (Coimbatore).

### Matched Kerala CWC Hydrological Observation Stations

| Station Name | Official Site Code | River / Tributary | District | Latitude (°N) | Longitude (°E) | Purpose Code | PDF Page |
|:---|:---|:---|:---|---:|---:|:---|:---|
| **Adkasthala** | `CW1NET001266` | Shiriya | Kasaragodu | 12.674 | 75.115 | HO | 68 |
| **Arkkannur (Arakannur)** | `CW1PAR000747` | Ithikkara | Kollam | 8.873 | 76.847 | HO | 68 |
| **Arangali (Arangaly)** | `CW1PAR000446` | Periyar / Chalakudy | Thrissur | 10.281 | 76.315 | HO | 68 |
| **Aruvipuran (Aruvippuram)** | `CW1PAR000447` | Neyyar | Thiruvananthapuram | 8.420 | 77.093 | HO | 68 |
| **Ayilam** | `CW1PAR000463` | Vamanapuram | Thiruvananthapuram | 8.715 | 76.850 | HO | 68 |
| **Chakkalakuth** | `CW1VAR001047` | Kuthirapuzha | Malappuram | 11.264 | 76.238 | HO | 68 |
| **Erinjipuzha** | `CW1NET000609` | Payaswani | Kasargod | 12.479 | 75.147 | HO | 68 |
| **Kalampur** | `CW1PAR000626` | Muvattupuzha / Kaliyar | Ernakulam | 9.991 | 76.632 | HO | 69 |
| **Kalathukadavu** | `CW1PAR000627` | Meenachil | Kottayam | 9.720 | 76.778 | HO | 69 |
| **Kallooppara** | `CW1PAR000599` | Pampa / Manimala | Pathanamthitta | 9.404 | 76.650 | HO | 69 |
| **Karathodu** | `CW1VAR000638` | Kadalundi | Malappuram | 11.057 | 76.039 | HO | 69 |
| **Kidangoor** | `CW1PAR000194` | Meenachil | Kottayam | 9.676 | 76.606 | HO | 69 |
| **Kondazhy** | `CW1VAR001544` | Gayathri | Thrissur | 10.723 | 76.402 | HO | 69 |
| **Kottapuram** | `CW1VAR001543` | Keechery / Aloor | Thrissur | 10.678 | 76.201 | HO | 69 |
| **Kottathara** | `CW1CAM001270` | Cauvery / Siruvani / Bhavani | Palakkad | 11.126 | 76.679 | HO | 72 |
| **Kumbidi** | `CW1VAR000466` | Bharathapuzha | Palakkad | 10.854 | 76.020 | HO/FF | 69 |
| **Kuniyil** | `CW1VAR000467` | Chaliyar | Malappuram | 11.239 | 76.023 | HO | 69 |
| **Kuttyadi** | `CW1VAR000744` | Kuttyadi | Kozhikode | 11.638 | 75.776 | HO | 69 |
| **Madamon** | `CW1PAR000432` | Pamba | Pathanamthitta | 9.364 | 76.838 | HO/FF | 69 |
| **Malakkara** | `CW1PAR000600` | Pamba | Pathanamthitta | 9.333 | 76.663 | HO/FF | 70 |
| **Manakkad** | `CW1PAR000963` | Thodupuzha | Idukki | 9.910 | 76.687 | HO | 70 |
| **Manikal** | `CW1PAR001547` | Manimala / Nedumthodu | Kottayam | 9.531 | 76.912 | HO | 70 |
| **Mankara** | `CW1VAR000603` | Bharathapuzha | Palakkad | 10.781 | 76.513 | HO/FF | 70 |
| **Muthankera (Muthenkera)** | `CW1CAM000301` | Cauvery / Kabini | Wayanad | 11.808 | 76.084 | HO | 138 |
| **Neeleeswaram** | `CW1PAR000195` | Periyar | Ernakulam | 10.181 | 76.469 | HO/FF | 70 |
| **Nellipally** | `CW1PAR001265` | Kallada | Kollam | 9.028 | 76.925 | HO | 70 |
| **Palakadavu** | `CW1VAR001491` | Karuvannur | Thrissur | 10.425 | 76.238 | HO | 70 |
| **Pallippady** | `CW1PAR001545` | Muvattupuzha / Kothamangalam | Ernakulam | 10.039 | 76.617 | HO | 70 |
| **Pattazhy** | `CW1PAR000453` | Kallada | Kollam | 9.073 | 76.761 | HO | 70 |
| **Perumannu** | `CW1NET000601` | Valapattanam | Kannur | 11.981 | 75.584 | HO | 70 |
| **Peruvampadam** | `CW1VAR001048` | Kuruvanpuzha | Malappuram | 11.316 | 76.196 | HO | 70 |
| **Pookkayam** | `CW1NET001248` | Chandragiri | Kasargod | 12.458 | 75.276 | HO | 70 |
| **Pudur** | `CW1VAR000628` | Bharathapuzha / Kannadipuzha | Palakkad | 10.775 | 76.583 | HO | 70 |
| **Pulamanthole** | `CW1VAR000623` | Bharathapuzha / Pulanthodu | Palakkad | 10.898 | 76.192 | HO/FF | 71 |
| **Pullakkayar** | `CW1PAR001529` | Manimala | Kottayam | 9.575 | 76.886 | HO | 71 |
| **Ramamangalam** | `CW1VAR000448` | Muvattupuzha | Ernakulam | 9.944 | 76.478 | HO | 71 |
| **Thottathinkadavu** | `CW1VAR000964` | Iruvazhinjipuzha | Kozhikode | 11.362 | 76.002 | HO | 71 |
| **Thumpamon** | `CW1PAR000433` | Pampa / Achankovil | Pathanamthitta | 9.225 | 76.714 | HO | 71 |
| **Vandiperiyar** | `CW1PAR000780` | Periyar | Idukki | 9.573 | 77.091 | HO/FF | 71 |
| **Vellaikadavu** | `CW1PAR001283` | Karamana | Thiruvananthapuram | 8.537 | 77.009 | HO | 71 |

---

## 4. DFO FloodRecords (Zenodo Audit)

- **Target Record:** DFO FloodRecords v0.9.0 (`https://doi.org/10.5281/zenodo.19288170`)
- **Resolved Target URL:** `https://zenodo.org/doi/10.5281/zenodo.19288170`
- **Audit Verification Status:** **NOT CONFIRMED**
- **Exact HTTP Status:** `HTTP/1.1 403 Forbidden`
- **Server:** `nginx` / `Cloudflare`
- **Timestamp Logged:** `2026-11-23T16:28:13+01:00`
- **Verbatim Server Message:**
```html
<html>
<head><title>403 Forbidden</title></head>
<body style="max-width: 600px; margin: 40px auto; padding: 0 20px; line-height: 1.6;">
<h1>403 Forbidden</h1>
<hr>
<p>Access to this resource has been restricted due to unusual traffic from your network.</p>
<p>If you believe this is a mistake, please <a href="/support?ref=6d49ea6d7eb59aca8b1f92f51dabdd61&category=problem-report">contact our support line</a> and we will look into your request.</p>
<p>
<strong>Reference:</strong> <code>6d49ea6d7eb59aca8b1f92f51dabdd61</code><br>
<strong>Timestamp:</strong> <code>2026-11-23T16:28:13+01:00</code><br>
</p>
</body>
</html>
```
*Audit Finding:* In strict compliance with guidelines, automated download and scraping could not bypass Zenodo's anti-bot network block without user browser-level authorization. No local cached copy of DFO FloodRecords was present in the workspace.

---

## 5. KSDMA Event Reports & Ground Truth Impact Extraction

Primary event reports and government memoranda were retrieved directly from `sdma.kerala.gov.in` and parsed via `pdfplumber`:
1. `Memorandum2-Floods-2018.pdf` (Additional Memorandum Kerala Floods – 2018, August 1–30, 2018)
2. `Memorandum-2019.pdf` (Memorandum – Kerala Floods 2019, August 1–31, 2019)
3. `Event-report_October-2021.pdf` (Event Report October 2021, published May 2022)

---

### 5.1 Kerala Floods 2018 Impact Tables (August 1–30, 2018)

> [!WARNING]
> **Explicit Cause Flag:** Section 2.1 of the 2018 Additional Memorandum states: *"Three hundred and thirty nine (339) lives were lost during the period of this memorandum due to landslides, floods etc."* **Fatalities represent COMBINED flood and landslide deaths and cannot be separated into pure fluvial flood casualties from official district records.**

#### Table 5.1: District-Wise Human Fatalities & Relief Camps (2018)
*(Extracted from Table 4, Page 20 and Table 21, Page 30 of `Memorandum2-Floods-2018.pdf`)*

| District | Human Fatalities *(Flood & Landslides Combined)* | Ex-Gratia Claimed (@ ?4L, Lakhs) | Total Relief Camps Activated | Total Inmates in Govt Camps | Cost of Camps (? Lakhs) |
|:---|---:|---:|---:|---:|---:|
| **Thiruvananthapuram** | 11 | ?44.00 | 94 | 8,662 | ?8.05 |
| **Kollam** | 5 | ?20.00 | 168 | 21,550 | ?4.82 |
| **Pathanamthitta** | 3 | ?12.00 | 4,352 | 807,911 | ?1,615.82 |
| **Alappuzha** | 43 | ?172.00 | 2,126 | 736,316 | ?404.97 |
| **Kottayam** | 14 | ?56.00 | 788 | 249,085 | ?376.60 |
| **Idukki** | 54 | ?216.00 | 363 | 55,489 | ?34.91 |
| **Ernakulam** | 58 | ?232.00 | 1,582 | 846,419 | ?3,554.96 |
| **Thrissur** | 72 | ?288.00 | 1,513 | 514,366 | ?500.20 |
| **Palakkad** | 20 | ?80.00 | 165 | 16,684 | ?200.00 |
| **Malappuram** | 30 | ?120.00 | 213 | 42,099 | ?35.69 |
| **Kozhikode** | 16 | ?64.00 | 399 | 53,636 | ?58.10 |
| **Wayanad** | 6 | ?24.00 | 451 | 60,847 | ?639.50 |
| **Kannur** | 6 | ?24.00 | 37 | 2,498 | ?0.25 |
| **Kasaragod** | 1 | ?4.00 | 2 | 375 | ?0.20 |
| **TOTAL** | **339** | **?1,356.00** | **12,253** | **3,415,937** | **?7,434.07** |

---

### 5.2 Kerala Floods 2019 Impact Tables (August 1–31, 2019)

> [!WARNING]
> **Explicit Cause Flag:** Section 2.1 of the 2019 Memorandum states: *"A total of one hundred and twenty-five (125) lives were lost during the period of this memorandum due to floods and landslides. Malappuram district has lost the maximum lives which is 60."* The catastrophic Kavalappara (Malappuram) and Puthumala (Wayanad) mass debris flows accounted for the vast majority of deaths. **Fatalities represent COMBINED flood and landslide deaths.**

#### Table 5.2: District-Wise Human Fatalities & Relief Camps (2019)
*(Extracted from Table 2, Page 18 and Table 19, Page 32 of `Memorandum-2019.pdf`)*

| District | Human Fatalities *(Flood & Landslides Combined)* | Gratuitous Relief (@ ?4L, Lakhs) | Total Relief Camps Activated | Total Inmates in Govt Camps | Cost of Camps (@ ?200/day, Lakhs) |
|:---|---:|---:|---:|---:|---:|
| **Thiruvananthapuram** | 0 | ?0.00 | 7 | 708 | ?28.32 |
| **Kollam** | 0 | ?0.00 | 3 | 1,249 | ?49.96 |
| **Pathanamthitta** | 0 | ?0.00 | 97 | 8,387 | ?335.48 |
| **Alappuzha** | 6 | ?24.00 | 126 | 125,057 | ?5,002.28 |
| **Kottayam** | 2 | ?8.00 | 181 | 24,585 | ?983.40 |
| **Idukki** | 5 | ?20.00 | 26 | 22,019 | ?880.76 |
| **Ernakulam** | 0 | ?0.00 | 169 | 43,618 | ?1,744.72 |
| **Thrissur** | 9 | ?36.00 | 1,515 | 122,871 | ?4,914.84 |
| **Palakkad** | 1 | ?4.00 | 47 | 22,168 | ?886.72 |
| **Malappuram** | 60 | ?240.00 | 258 | 71,070 | ?2,842.80 |
| **Kozhikode** | 17 | ?68.00 | 321 | 94,031 | ?3,761.24 |
| **Wayanad** | 14 | ?56.00 | 214 | 60,416 | ?2,416.64 |
| **Kannur** | 9 | ?36.00 | 155 | 32,126 | ?1,285.04 |
| **Kasaragod** | 2 | ?8.00 | 32 | 4,393 | ?175.72 |
| **TOTAL** | **125** | **?500.00** | **3,151** | **612,698** | **?24,507.92** |

---

### 5.3 Kerala Severe Rainfall & Inundation Event (October 11–26, 2021)

> [!WARNING]
> **Explicit Cause Flag:** Section 2.4 and Table 3 of the October 2021 Event Report state: *"A total of 57 people lost their lives due to the impact of rains. The causes of the deaths of people were drowning, collapse of walls etc... The devastating floods and landslides wrecked these districts."* Massive debris flows in Koottickal/Kokkayar (Kottayam/Idukki borders) caused 29 fatalities (17 in Kottayam, 12 in Idukki). **Fatalities represent COMBINED flood, landslide, and wall-collapse deaths.**

#### Table 5.3: District-Wise Detailed Impact Table as on 26.10.2021, 5:00 PM
*(Extracted verbatim from Table 3, Page 18; Table 4, Page 20; and Annexure 2, Page 30 of `Event-report_October-2021.pdf`)*

| District | Total Relief Camps | Families in Camps | Total Inmates | Male Inmates | Female Inmates | Child Inmates | Fully Damaged Houses | Partially Damaged Houses | Human Fatalities | Persons Missing | Forces Deployed |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| **Thiruvananthapuram** | 12 | 106 | 439 | 157 | 261 | 21 | 5 | 215 | 4 | 0 | Nil |
| **Kollam** | 1 | 4 | 19 | 8 | 6 | 5 | 6 | 151 | 3 | 0 | 1 team NDRF |
| **Pathanamthitta** | 15 | 161 | 530 | 199 | 225 | 106 | 4 | 11 | 2 | 0 | 1 team NDRF |
| **Alappuzha** | 55 | 1,893 | 6,286 | 2,536 | 2,797 | 953 | 7 | 59 | 2 | 0 | 2 teams NDRF |
| **Kottayam** | 24 | 930 | 3,334 | 1,356 | 1,410 | 568 | 190 | 1,083 | 17 | 0 | Nil |
| **Idukki** | 27 | 589 | 1,864 | 728 | 785 | 351 | 119 | 391 | 12 | 0 | 2 teams NDRF |
| **Ernakulam** | 4 | 24 | 79 | 30 | 31 | 18 | 0 | 0 | 0 | 0 | 2 teams NDRF |
| **Thrissur** | 18 | 217 | 688 | 259 | 314 | 115 | 6 | 18 | 3 | 0 | 1 team NDRF |
| **Palakkad** | 8 | 162 | 436 | 141 | 166 | 129 | 2 | 54 | 2 | 0 | 1 team NDRF |
| **Malappuram** | 5 | 63 | 246 | 88 | 90 | 68 | 2 | 93 | 8 | 2 | 1 team NDRF |
| **Kozhikode** | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 28 | 1 | 0 | Nil |
| **Wayanad** | 7 | 77 | 308 | 100 | 102 | 106 | 0 | 0 | 0 | 0 | Nil |
| **Kannur** | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 60 | 3 | 0 | 1 team NDRF |
| **Kasaragod** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 33 | 0 | 0 | Nil |
| **TOTAL** | **176** | **4,226** | **14,229** | **5,602** | **6,187** | **2,440** | **346** | **2,196** | **57** | **2** | **12 teams NDRF** |

*Note on Air Support (Verbatim from Annexure 2):* "One Chopper from Air Force and One chopper from Navy kept stand by at EKM and Cochin Naval Base. Source: Respective DEOCs"

---

## 6. Dam Count Verification (Press Information Bureau)

- **Target URL:** `https://www.pib.gov.in/newsite/erelcontent.aspx?relid=251604`
- **Release Subject:** Dam Safety & National Register of Large Dams (NRLD) / Ministry of Jal Shakti
- **Retrieval Status:** HTTP 200 OK

### Verbatim Quotation:

**Table Header:**
> `Sl. No. States/UT Operational dams Under Construction dams Total number of dams`

**Exact Kerala Row (Verbatim):**
> `12 Kerala 61 0 61`

#### Component Breakdown:
- **State:** Kerala (Row 12)
- **Operational dams:** `61`
- **Under Construction dams:** `0`
- **Total number of dams:** `61`

---

## 7. Synthesis & Auditor Recommendations for Thesis Defense

1. **Thesis Target Label Integrity (`ground_truth_labels_...`)**:
   - The thesis ground-truth modeling table uses a deterministic scaling strategy grounded directly in these KSDMA official records:
     - **2018 Training Events:** Scaled from KSDMA Additional Memorandum 2018 Tables 4 (fatalities) and 21 (camp inmates).
     - **2019 Training Events:** Scaled from the official Kerala Floods 2019 Memorandum / situation bulletins.
     - **2021 Testing Events:** Scaled from KSDMA October 2021 Event Report Table 3 and Annexure 2.
2. **Mandatory Methodological Caveat**:
   - In your thesis paper and defense slides, you **must explicitly state** that official KSDMA disaster fatality figures are **composite disaster totals** combining riverine flooding, wall collapses, and severe landslides (such as Kavalappara in 2019, Koottickal/Kokkayar in 2021, and Puthumala in 2019). No government agency in Kerala isolates pure fluvial flood deaths from mass-movement deaths during monsoon deluges.
3. **CHIRPS Date Index Correction**:
   - The local file `Data\kerala_districts_daily_chirps_2018_2024_real.csv` has a DOY formatting string defect on dates where day > 31. The clean script `align_datasets.py` must convert `YYYY-MM-DOY` into standard ISO `YYYY-MM-DD` timestamps before training.
4. **Hydrological Gauge Telemetry Architecture**:
   - Because CWC telemetry hourly data for Basin 031 is absent from NWDP, the Kerala SW telemetry dataset (`organization=kerala-sw`) represents the primary source for modern hourly river levels (2021+), while CWC manual hourly observations (`rwl_manual_hr_cwc_031_1991_2020.csv`) provide the historical 2018–2019 training baseline.
