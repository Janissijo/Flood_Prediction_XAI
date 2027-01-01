"""
22_build_14dist_48h_models.py
-----------------------------
Upgrades the 14-district Stage 3 pipeline to 24h and 48h horizons (replacing 72h):
- Reuses verified Data/stage3_2026/stage3_unified_2018_2026.parquet (2018-01-01 .. 2026-12-26).
- Constructs y_surge_48h (surge tomorrow t+1 OR day t+2) with strict split-boundary masking.
- Trains With-River and No-River XGBoost classifiers on 2018-2023, tests dam inclusion
  & fits Platt calibration + Val-F1 thresholds on 2024, checks 2025, and evaluates 2026
  (note: 2026 was previously evaluated once under 24h/72h; 2027 via collector is prospective).
- Also exports historical pre-2027 district rainfall thresholds (Data/boundaries/district_surge_profiles.json).
"""

from __future__ import annotations

import json
import os
import sys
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
STAGE3_DIR = os.path.join(DATA, "stage3_2026")
BOUND_DIR = os.path.join(DATA, "boundaries")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
OUT_MOD = os.path.join(BASE, "outputs", "models")
os.makedirs(BOUND_DIR, exist_ok=True)
os.makedirs(OUT_TBL, exist_ok=True)
os.makedirs(OUT_MOD, exist_ok=True)

FEAT_BASE = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "water_balance_1d",
    "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy",
]
FEAT_DAMS = [
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_rule_headroom_min_m", "dam_alert_tier_max",
    "dam_spillway_sum", "dam_inflow_max", "dam_outflow_sum", "dam_net_inflow_max",
]
FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]


def count_events_and_recall(df_sub: pd.DataFrame, y_true_col: str, y_pred_bin: np.ndarray, gap_days: int = 2):
    work = df_sub[["district", "date", y_true_col]].copy()
    work["_pred"] = y_pred_bin
    work = work.sort_values(["district", "date"]).reset_index(drop=True)
    n_events = 0
    n_caught = 0
    for _, dg in work.groupby("district", sort=False):
        yt = dg[y_true_col].astype(int).to_numpy()
        yp = dg["_pred"].astype(int).to_numpy()
        cur = None
        last_i = None
        spans = []
        for i, v in enumerate(yt):
            if v == 1:
                if cur is None:
                    cur = [i, i]
                elif (i - last_i) <= (gap_days - 1):
                    cur[1] = i
                else:
                    spans.append(tuple(cur))
                    cur = [i, i]
                last_i = i
        if cur is not None:
            spans.append(tuple(cur))
        n_events += len(spans)
        for s_i, e_i in spans:
            if yp[s_i : e_i + 1].any():
                n_caught += 1
    ev_rec = (n_caught / n_events) if n_events > 0 else np.nan
    return n_events, n_caught, ev_rec


def fit_xgb_candidate(df_tr: pd.DataFrame, feats: list[str], target_col: str) -> xgb.XGBClassifier:
    tr = df_tr.dropna(subset=[target_col]).copy()
    y_tr = tr[target_col].astype(int).to_numpy()
    pos = max(int((y_tr == 1).sum()), 1)
    neg = int((y_tr == 0).sum())
    spw = float(np.sqrt(neg / pos))
    clf = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, min_child_weight=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=SEED, tree_method="hist", eval_metric="logloss",
    )
    clf.fit(tr[feats], y_tr)
    return clf


def fit_platt_2024(raw_p: np.ndarray, y_cal: np.ndarray):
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
    return lr, round(bth, 4), th_watch, th_crit


def apply_platt_params(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def evaluate_split(df_sub: pd.DataFrame, target_col: str, score: np.ndarray, th_alert: float, label: str, split_name: str, binary_pred=None):
    y = df_sub[target_col].astype(int).to_numpy()
    yp = binary_pred if binary_pred is not None else (score >= th_alert).astype(int)
    n_pos = int(y.sum())
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    ap = float(average_precision_score(y, score))
    roc = float(roc_auc_score(y, score))
    brier = float(brier_score_loss(y, np.clip(score, 0.0, 1.0))) if np.nanmax(score) <= 1.0 and np.nanmin(score) >= 0.0 else np.nan
    prec = float(precision_score(y, yp, zero_division=0))
    rec = float(recall_score(y, yp, zero_division=0))
    f1 = float(f1_score(y, yp, zero_division=0))
    fpr = fp / max(fp + tn, 1)
    n_ev, n_caught, ev_rec = count_events_and_recall(df_sub, target_col, yp, gap_days=2)

    onset_m = df_sub["is_river_surge_today"].to_numpy() == 0
    yo = y[onset_m]
    ypo = yp[onset_m]
    return {
        "split": split_name,
        "target": target_col,
        "model": label,
        "n_rows": len(y),
        "n_pos": n_pos,
        "n_events": n_ev,
        "th_alert": round(float(th_alert), 4),
        "AP": round(ap, 4),
        "ROC_AUC": round(roc, 4),
        "Brier": round(brier, 4) if not np.isnan(brier) else np.nan,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "FPR": round(fpr, 4),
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


def add_y_surge_48h(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["district", "date"]).reset_index(drop=True)
    y48_list = []
    for _, dg in df.groupby("district", sort=False):
        s_arr = dg["is_river_surge_today"].to_numpy()
        sp_arr = dg["split"].to_numpy()
        n = len(dg)
        out = np.full(n, np.nan, dtype=float)
        for i in range(n - 2):
            if sp_arr[i] == sp_arr[i + 1] == sp_arr[i + 2]:
                out[i] = float(max(s_arr[i + 1], s_arr[i + 2]))
        y48_list.append(pd.Series(out, index=dg.index))
    df["y_surge_48h"] = pd.concat(y48_list).sort_index()
    return df


def main():
    p_src = os.path.join(STAGE3_DIR, "stage3_unified_2018_2026.parquet")
    if not os.path.exists(p_src):
        raise FileNotFoundError(f"Missing {p_src}")

    df = pd.read_parquet(p_src)
    df = add_y_surge_48h(df)

    # Historical surge rain profiles per district (2018-2025 reference)
    prof = {}
    ref = df[df["year"] <= 2025].copy()
    for d, dg in ref.groupby("district"):
        sg = dg[dg["y_surge_48h"] == 1]
        nm = dg[dg["y_surge_48h"] == 0]
        prof[d] = {
            "n_surge_days_18_25": int((dg["is_river_surge_today"] == 1).sum()),
            "surge_48h_rate_pct": round(float(dg["y_surge_48h"].mean() * 100), 2),
            "median_24h_rain_surge_mm": round(float(sg["rain_1d"].median()), 1) if len(sg) else None,
            "p25_24h_rain_surge_mm": round(float(sg["rain_1d"].quantile(0.25)), 1) if len(sg) else None,
            "median_48h_rain_surge_mm": round(float(sg["rain_2d_sum"].median()), 1) if len(sg) else None,
            "p25_48h_rain_surge_mm": round(float(sg["rain_2d_sum"].quantile(0.25)), 1) if len(sg) else None,
            "median_48h_rain_normal_mm": round(float(nm["rain_2d_sum"].median()), 1) if len(nm) else None,
            "elevation_m": round(float(dg["elevation"].iloc[0]), 1),
            "hand_m": round(float(dg["hand"].iloc[0]), 2),
            "twi": round(float(dg["twi"].iloc[0]), 2),
        }
    with open(os.path.join(BOUND_DIR, "district_surge_profiles.json"), "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)

    df_tr = df[df["split"] == "train"].copy()
    df_cal = df[df["split"] == "cal"].copy()
    df_dev = df[df["split"] == "dev"].copy()
    df_test = df[df["split"] == "test"].copy()

    bundle = {
        "protocol_version": "stage4_dist_48h_v1",
        "note": "Replaces 72h with 24h & 48h across 14 districts. Trains 2018-2023, calibrates 2024; 2027 collector is sealed prospective evaluation.",
        "models": {},
    }
    eval_rows = []
    cal_rows = []

    for target, short_h in [("y_surge_24h", "24h"), ("y_surge_48h", "48h")]:
        cal_t = df_cal.dropna(subset=[target]).copy()
        y_cal = cal_t[target].astype(int).to_numpy()
        dev_t = df_dev.dropna(subset=[target]).copy()
        test_t = df_test.dropna(subset=[target]).copy()

        for branch, base_feats in [("with_river", FEAT_BASE + FEAT_RIVERS), ("no_river", FEAT_BASE)]:
            clf_nd = fit_xgb_candidate(df_tr, base_feats, target)
            clf_wd = fit_xgb_candidate(df_tr, base_feats + FEAT_DAMS, target)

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

            lr, th_alert, th_watch, th_crit = fit_platt_2024(chosen_raw, y_cal)
            coef, intercept = float(lr.coef_[0][0]), float(lr.intercept_[0])
            model_fname = f"stage4_dist_{branch}_{short_h}.json"
            chosen_clf.save_model(os.path.join(OUT_MOD, model_fname))

            bkey = f"{branch}_{short_h}"
            bundle["models"][bkey] = {
                "target": target,
                "branch": branch,
                "model_file": model_fname,
                "dams_included": bool(keep_dams),
                "n_features": len(chosen_feats),
                "features": chosen_feats,
                "platt_coef": coef,
                "platt_intercept": intercept,
                "th_watch": th_watch,
                "th_alert": th_alert,
                "th_critical": th_crit,
            }

            # Score all rows (strictly using features & no_river / with_river branch)
            all_raw = chosen_clf.predict_proba(df[chosen_feats])[:, 1]
            df[f"prob_{branch}_{short_h}"] = apply_platt_params(all_raw, coef, intercept)

            for sname, sdf in [("dev_2025", dev_t), ("test_2026", test_t)]:
                sp = apply_platt_params(chosen_clf.predict_proba(sdf[chosen_feats])[:, 1], coef, intercept)
                eval_rows.append(evaluate_split(
                    sdf, target, sp, th_alert,
                    f"Stage4_Dist {branch} ({'Dams' if keep_dams else 'No-Dams'})", sname,
                ))

        # Comparators on 2025 & 2026
        for sname, sdf in [("dev_2025", dev_t), ("test_2026", test_t)]:
            riv_z = np.nanmax(
                np.column_stack([
                    sdf["river_rwl_z_max"].fillna(-9.0).to_numpy(),
                    sdf["river_q_z_max"].fillna(-9.0).to_numpy(),
                ]),
                axis=1,
            )
            riv_bin = (sdf["is_river_surge_today"].to_numpy() == 1).astype(int)
            eval_rows.append(evaluate_split(sdf, target, np.where(riv_z > -5.0, riv_z, 0.0), 2.0, "Rule: Today River Z (cont)", sname, binary_pred=riv_bin))
            rcut = 80.0 if short_h == "24h" else 70.0
            r3 = sdf["rain_3d_sum"].to_numpy()
            eval_rows.append(evaluate_split(sdf, target, r3, rcut, f"Rule: Rain 3d >= {int(rcut)}mm (cont)", sname, binary_pred=(r3 >= rcut).astype(int)))

    with open(os.path.join(OUT_MOD, "stage4_dist_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    ev_df = pd.DataFrame(eval_rows)
    ev_df.to_csv(os.path.join(OUT_TBL, "stage4_dist_eval_2025_2026.csv"), index=False)
    df.to_parquet(os.path.join(DATA, "stage4_dist_48h_scored_2018_2026.parquet"), index=False)

    print("=== 2024 CAL DAM SELECTION ===")
    print(pd.DataFrame(cal_rows).to_string(index=False))
    print("\n=== STAGE 4 (14-DISTRICT 24h / 48h) EVAL SUMMARY ===")
    cols = ["split", "target", "model", "n_pos", "n_events", "th_alert", "AP", "ROC_AUC", "F1", "Precision", "Recall", "Event_Recall", "Onset_Recall", "FP"]
    print(ev_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
