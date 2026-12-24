"""
14_select_features_2022_only.py
------------------------------
Strict 2022-only model & feature selection (zero peeking at 2023-2025).
Trains strictly on 2018-2021, evaluates on 2022 across:
  A) No-Dropout (Baseline) vs River-Dropout (2x training copies: normal + river_*=NaN)
  B) Basic Dams vs Extended KSEB Dams (+ inflow, outflow, net_inflow, rule_headroom)
Reports 2022 River-Present AP, River-Missing AP, and New-Onset Recall & Precision.
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score

SEED = 42
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")

FEAT_RAIN_TERRAIN = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "water_balance_1d",
    "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy",
]
FEAT_DAMS_BASIC = ["dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum"]
FEAT_DAMS_EXT = FEAT_DAMS_BASIC + ["dam_rule_headroom_min_m", "dam_inflow_max", "dam_outflow_sum", "dam_net_inflow_max"]
FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]

df = pd.read_parquet(os.path.join(DATA, "phase2_1_unified_2018_2025.parquet"))
df_tr = df[df["year"].isin([2018, 2019, 2020, 2021])].copy()
df_val = df[df["year"] == 2022].copy()

def eval_config(feats, target_col, use_dropout=True):
    tr = df_tr.dropna(subset=[target_col]).copy()
    va = df_val.dropna(subset=[target_col]).copy()
    if use_dropout:
        tr_noriv = tr.copy()
        for rc in FEAT_RIVERS:
            tr_noriv[rc] = np.nan
        tr_fit = pd.concat([tr, tr_noriv], ignore_index=True)
    else:
        tr_fit = tr

    y_tr = tr_fit[target_col].astype(int).values
    y_va = va[target_col].astype(int).values
    pos = max(int((y_tr == 1).sum()), 1)
    spw = float(np.sqrt(int((y_tr == 0).sum()) / pos))

    clf = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, min_child_weight=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=SEED, tree_method="hist", eval_metric="logloss",
    )
    clf.fit(tr_fit[feats], y_tr)

    p_pres = clf.predict_proba(va[feats])[:, 1]
    va_noriv = va.copy()
    for rc in FEAT_RIVERS:
        va_noriv[rc] = np.nan
    p_miss = clf.predict_proba(va_noriv[feats])[:, 1]

    onset_m = va["is_river_surge_today"].values == 0
    # Best F1 threshold on 2022 river-present new onsets for comparison
    pr, rc, th = precision_recall_curve(y_va[onset_m], p_pres[onset_m])
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    bidx = int(np.argmax(f1[:-1])) if len(th) else 0
    bth = float(th[bidx]) if len(th) else 0.5
    on_rec = recall_score(y_va[onset_m], (p_pres[onset_m] >= bth).astype(int), zero_division=0)
    on_prec = precision_score(y_va[onset_m], (p_pres[onset_m] >= bth).astype(int), zero_division=0)

    pr_m, rc_m, th_m = precision_recall_curve(y_va[onset_m], p_miss[onset_m])
    f1_m = 2 * pr_m * rc_m / (pr_m + rc_m + 1e-9)
    bidx_m = int(np.argmax(f1_m[:-1])) if len(th_m) else 0
    bth_m = float(th_m[bidx_m]) if len(th_m) else 0.5
    on_rec_m = recall_score(y_va[onset_m], (p_miss[onset_m] >= bth_m).astype(int), zero_division=0)
    on_prec_m = precision_score(y_va[onset_m], (p_miss[onset_m] >= bth_m).astype(int), zero_division=0)

    return {
        "ap_present": round(float(average_precision_score(y_va, p_pres)), 4),
        "ap_missing": round(float(average_precision_score(y_va, p_miss)), 4),
        "onset_ap_present": round(float(average_precision_score(y_va[onset_m], p_pres[onset_m])), 4),
        "onset_rec_prec_pres": f"{on_rec:.3f}/{on_prec:.3f}",
        "onset_ap_missing": round(float(average_precision_score(y_va[onset_m], p_miss[onset_m])), 4),
        "onset_rec_prec_miss": f"{on_rec_m:.3f}/{on_prec_m:.3f}",
    }

print("=== STRICT 2022 VALIDATION COMPARISON (ZERO 2023-2025 PEEKING) ===")
for tcol in ["y_surge_24h", "y_surge_72h", "y_hazard_72h"]:
    print(f"\n--- Target: {tcol} ---")
    for label, feats, drop in [
        ("A. No-Dropout + Basic Dams", FEAT_RAIN_TERRAIN + FEAT_DAMS_BASIC + FEAT_RIVERS, False),
        ("B. River-Dropout + Rain/Terrain/Rivers (No Dams)", FEAT_RAIN_TERRAIN + FEAT_RIVERS, True),
        ("C. River-Dropout + Basic Dams", FEAT_RAIN_TERRAIN + FEAT_DAMS_BASIC + FEAT_RIVERS, True),
        ("D. River-Dropout + Extended Dams (+Inflow/Outflow/Rule)", FEAT_RAIN_TERRAIN + FEAT_DAMS_EXT + FEAT_RIVERS, True),
    ]:
        res = eval_config(feats, tcol, use_dropout=drop)
        print(f"  {label:56s} -> {res}")
