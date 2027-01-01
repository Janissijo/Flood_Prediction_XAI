"""
24_train_eval_hourly_periyar_pamba.py
--------------------------------------
Trains and evaluates intraday (4x-daily 6h grid) Periyar & Pamba gauge-level XGBoost models
for 6h, 24h, and 48h surge horizons using ONLY causal HHS/rain/dam inputs (zero HQ0 required).
- Train: 2018-2023
- Calibrate & dam-inclusion selection (Delta AP >= +0.005): 2024
- Dev check: 2025
- Holdout test: 2026 (against Continuity/Persistence, Continuous RWL_Z, and Rain-48h rules)
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
HR_DIR = os.path.join(DATA, "hourly_periyar_pamba")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
OUT_MOD = os.path.join(BASE, "outputs", "models")
os.makedirs(OUT_TBL, exist_ok=True)
os.makedirs(OUT_MOD, exist_ok=True)

FEAT_BASE = [
    "rain_1h", "rain_3h", "rain_6h", "rain_12h", "rain_24h", "rain_48h",
    "rain_7d", "rain_14d", "rain_30d", "rain_burst_6h_48h",
    "elevation_m", "sin_doy", "cos_doy", "hour_ist",
]
FEAT_DAMS = [
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_spillway_sum",
    "dam_inflow_max", "dam_outflow_sum",
]
FEAT_RIVERS = [
    "rwl_z_latest", "obs_age_h", "dh_6h", "dh_12h", "dh_24h", "dh_48h",
    "rwl_z_max_24h", "up_rwl_z", "up_dh_6h",
]


def count_events_hourly(df_sub: pd.DataFrame, target_col: str, pred_bin: np.ndarray, gap_slots: int = 8):
    work = df_sub[["station", "dt", target_col]].copy()
    work["_p"] = pred_bin
    work = work.sort_values(["station", "dt"]).reset_index(drop=True)
    n_ev = 0
    n_caught = 0
    for _, sg in work.groupby("station", sort=False):
        yt = sg[target_col].astype(int).to_numpy()
        yp = sg["_p"].astype(int).to_numpy()
        spans = []
        cur = None
        last_i = None
        for i, v in enumerate(yt):
            if v == 1:
                if cur is None:
                    cur = [i, i]
                elif (i - last_i) <= (gap_slots - 1):
                    cur[1] = i
                else:
                    spans.append(tuple(cur))
                    cur = [i, i]
                last_i = i
        if cur is not None:
            spans.append(tuple(cur))
        n_ev += len(spans)
        for s_i, e_i in spans:
            if yp[s_i : e_i + 1].any():
                n_caught += 1
    return n_ev, n_caught, (n_caught / n_ev if n_ev else np.nan)


def fit_xgb(df_tr: pd.DataFrame, feats: list[str], target_col: str) -> xgb.XGBClassifier:
    tr = df_tr.dropna(subset=[target_col]).copy()
    y = tr[target_col].astype(int).to_numpy()
    pos = max(int((y == 1).sum()), 1)
    neg = int((y == 0).sum())
    spw = float(np.sqrt(neg / pos))
    clf = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, min_child_weight=20, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=SEED, tree_method="hist", eval_metric="logloss",
    )
    clf.fit(tr[feats], y)
    return clf


def fit_platt(raw_p: np.ndarray, y_cal: np.ndarray):
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0)
    lr.fit(logit, y_cal)
    cal_p = lr.predict_proba(logit)[:, 1]
    pr, rc, th = precision_recall_curve(y_cal, cal_p)
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    bth = 0.25
    if len(th) > 0:
        valid = np.where((th >= 0.10) & (th <= 0.80))[0]
        if len(valid) > 0:
            bth = float(th[valid[int(np.argmax(f1[valid]))]])
    th_watch = max(0.10, round(0.5 * bth, 4))
    th_crit = min(0.85, max(0.55, round(bth + 0.25, 4)))
    return float(lr.coef_[0][0]), float(lr.intercept_[0]), round(bth, 4), th_watch, th_crit


def apply_platt(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def eval_split(df_sub: pd.DataFrame, target_col: str, score: np.ndarray, th_alert: float, label: str, sname: str, binary_pred=None):
    y = df_sub[target_col].astype(int).to_numpy()
    yp = binary_pred if binary_pred is not None else (score >= th_alert).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    ap = float(average_precision_score(y, score))
    roc = float(roc_auc_score(y, score))
    brier = float(brier_score_loss(y, np.clip(score, 0.0, 1.0))) if np.nanmax(score) <= 1.0 and np.nanmin(score) >= 0.0 else np.nan
    n_ev, n_caught, ev_rec = count_events_hourly(df_sub, target_col, yp, gap_slots=8)
    onset_m = df_sub["is_surge_now"].to_numpy() == 0
    yo, ypo = y[onset_m], yp[onset_m]
    return {
        "split": sname,
        "target": target_col,
        "model": label,
        "n_rows": len(y),
        "n_pos": int(y.sum()),
        "n_events": n_ev,
        "th_alert": round(float(th_alert), 4),
        "AP": round(ap, 4),
        "ROC_AUC": round(roc, 4),
        "Brier": round(brier, 4) if not np.isnan(brier) else np.nan,
        "Precision": round(float(precision_score(y, yp, zero_division=0)), 4),
        "Recall": round(float(recall_score(y, yp, zero_division=0)), 4),
        "F1": round(float(f1_score(y, yp, zero_division=0)), 4),
        "FPR": round(fp / max(fp + tn, 1), 4),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "events_caught": n_caught,
        "Event_Recall": round(float(ev_rec), 4),
        "onset_pos": int(yo.sum()),
        "onset_tp": int(((ypo == 1) & (yo == 1)).sum()),
        "Onset_Recall": round(float(recall_score(yo, ypo, zero_division=0)), 4),
        "Onset_Prec": round(float(precision_score(yo, ypo, zero_division=0)), 4),
    }


def main():
    p_in = os.path.join(HR_DIR, "hourly_periyar_pamba_2018_2026.parquet")
    df = pd.read_parquet(p_in)
    df_tr = df[df["split"] == "train"].copy()
    df_cal = df[df["split"] == "cal"].copy()
    df_dev = df[df["split"] == "dev"].copy()
    df_test = df[df["split"] == "test"].copy()

    bundle = {
        "protocol_version": "hourly_pp_v1",
        "scope": "9 Periyar & Pamba CWC gauges at 4x-daily 6h grid (02/08/14/20 IST), HHS-only + upstream + KSEB + hourly rain",
        "models": {},
    }
    cal_rows = []
    eval_rows = []

    for target, short_h in [("y_6h", "6h"), ("y_24h", "24h"), ("y_48h", "48h")]:
        cal_t = df_cal.dropna(subset=[target]).copy()
        y_cal = cal_t[target].astype(int).to_numpy()
        dev_t = df_dev.dropna(subset=[target]).copy()
        test_t = df_test.dropna(subset=[target]).copy()

        for branch, base_feats in [("with_river", FEAT_BASE + FEAT_RIVERS), ("no_river", FEAT_BASE)]:
            clf_nd = fit_xgb(df_tr, base_feats, target)
            clf_wd = fit_xgb(df_tr, base_feats + FEAT_DAMS, target)
            raw_nd = clf_nd.predict_proba(cal_t[base_feats])[:, 1]
            raw_wd = clf_wd.predict_proba(cal_t[base_feats + FEAT_DAMS])[:, 1]
            ap_nd = float(average_precision_score(y_cal, raw_nd))
            ap_wd = float(average_precision_score(y_cal, raw_wd))
            keep_dams = (ap_wd - ap_nd) >= 0.005

            cal_rows.append({
                "target": target, "branch": branch,
                "AP_2024_no_dams": round(ap_nd, 4),
                "AP_2024_with_dams": round(ap_wd, 4),
                "keep_dams": bool(keep_dams),
            })

            chosen_clf = clf_wd if keep_dams else clf_nd
            chosen_feats = (base_feats + FEAT_DAMS) if keep_dams else base_feats
            chosen_raw = raw_wd if keep_dams else raw_nd

            coef, intercept, th_alert, th_watch, th_crit = fit_platt(chosen_raw, y_cal)
            fname = f"hourly_pp_{branch}_{short_h}.json"
            chosen_clf.save_model(os.path.join(OUT_MOD, fname))

            bundle["models"][f"{branch}_{short_h}"] = {
                "target": target, "branch": branch, "model_file": fname,
                "dams_included": bool(keep_dams), "n_features": len(chosen_feats),
                "features": chosen_feats, "platt_coef": coef, "platt_intercept": intercept,
                "th_watch": th_watch, "th_alert": th_alert, "th_critical": th_crit,
            }

            df[f"prob_{branch}_{short_h}"] = apply_platt(chosen_clf.predict_proba(df[chosen_feats])[:, 1], coef, intercept)
            for sname, sdf in [("dev_2025", dev_t), ("test_2026", test_t)]:
                sp = apply_platt(chosen_clf.predict_proba(sdf[chosen_feats])[:, 1], coef, intercept)
                eval_rows.append(eval_split(
                    sdf, target, sp, th_alert,
                    f"Hourly_PP {branch} ({'Dams' if keep_dams else 'No-Dams'})", sname,
                ))

        # Comparators on 2025 & 2026
        for sname, sdf in [("dev_2025", dev_t), ("test_2026", test_t)]:
            rz = sdf["rwl_z_latest"].fillna(-9.0).to_numpy()
            sg_now = sdf["is_surge_now"].to_numpy()
            eval_rows.append(eval_split(sdf, target, np.where(rz > -5.0, rz, 0.0), 2.5, "Rule: Current RWL_Z (cont)", sname, binary_pred=sg_now))
            r48 = sdf["rain_48h"].to_numpy()
            eval_rows.append(eval_split(sdf, target, r48, 60.0, "Rule: Rain 48h >= 60mm (cont)", sname, binary_pred=(r48 >= 60.0).astype(int)))

    with open(os.path.join(OUT_MOD, "hourly_pp_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    ev_df = pd.DataFrame(eval_rows)
    ev_df.to_csv(os.path.join(OUT_TBL, "hourly_pp_eval_2025_2026.csv"), index=False)
    df.to_parquet(os.path.join(HR_DIR, "hourly_pp_scored_2018_2026.parquet"), index=False)

    print("=== 2024 HOURLY PERIYAR/PAMBA DAM GATE ===")
    print(pd.DataFrame(cal_rows).to_string(index=False))
    print("\n=== HOURLY PERIYAR/PAMBA 6h / 24h / 48h EVAL ===")
    cols = ["split", "target", "model", "n_pos", "n_events", "th_alert", "AP", "ROC_AUC", "F1", "Precision", "Recall", "Event_Recall", "Onset_Recall", "FP"]
    print(ev_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
