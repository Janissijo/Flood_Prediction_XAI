"""
20_train_calibrate_dev2025.py
-----------------------------
Stage 3 training (2018-2023), dam-inclusion selection & Platt calibration (2024),
and dev sanity check (2025) strictly following PROTOCOL.md.
- Trains separate With-River and No-River XGBoost classifiers for y_surge_24h and y_surge_72h.
- Tests With-Dams vs No-Dams strictly on 2024 (keeps dams only if AP_2024 gain >= +0.005).
- Fits Platt scaling & F1 Alert thresholds strictly on 2024.
- Evaluates 2025 (dev check ONLY) alongside Recomputed Phase 2.1, Today River Rule, and Rain 3d Rule.
- Freezes Stage 3 models & stage3_calibration.json. NEVER reads or scores 2026 rows.
"""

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
STAGE3_DIR = os.path.join(DATA, "stage3_2026")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
OUT_MOD = os.path.join(BASE, "outputs", "models")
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


def count_events_and_recall(df_sub, y_true_col, y_pred_bin, gap_days=2):
    """Count target positive spells (gap>=2) and fraction caught by y_pred_bin."""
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


def fit_xgb_candidate(df_tr, feats, target_col):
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


def fit_platt_2024(raw_p, y_cal):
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


def apply_platt_params(raw_p, coef, intercept):
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    z = coef * logit + intercept
    return 1.0 / (1.0 + np.exp(-z))


def evaluate_predictions(df_sub, target_col, prob_score, th_alert, label, binary_pred=None):
    y = df_sub[target_col].astype(int).to_numpy()
    yp = binary_pred if binary_pred is not None else (prob_score >= th_alert).astype(int)
    n_pos = int(y.sum())
    n_tot = len(y)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    ap = float(average_precision_score(y, prob_score))
    roc = float(roc_auc_score(y, prob_score))
    brier = float(brier_score_loss(y, np.clip(prob_score, 0.0, 1.0)))
    prec = float(precision_score(y, yp, zero_division=0))
    rec = float(recall_score(y, yp, zero_division=0))
    f1 = float(f1_score(y, yp, zero_division=0))
    fpr = fp / max(fp + tn, 1)

    n_ev, n_ev_caught, ev_rec = count_events_and_recall(df_sub, target_col, yp, gap_days=2)

    # New-onset subset: is_river_surge_today == 0
    onset_m = (df_sub["is_river_surge_today"].to_numpy() == 0)
    yo = y[onset_m]
    ypo = yp[onset_m]
    onset_pos = int(yo.sum())
    onset_tp = int(((ypo == 1) & (yo == 1)).sum())
    onset_rec = float(recall_score(yo, ypo, zero_division=0))
    onset_prec = float(precision_score(yo, ypo, zero_division=0))

    return {
        "model": label,
        "target": target_col,
        "n_rows": n_tot,
        "n_pos": n_pos,
        "n_events": n_ev,
        "th_alert": round(float(th_alert), 4) if th_alert is not None else np.nan,
        "AP": round(ap, 4),
        "ROC_AUC": round(roc, 4),
        "Brier": round(brier, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "FPR": round(fpr, 4),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "events_caught": n_ev_caught,
        "Event_Recall": round(float(ev_rec), 4),
        "onset_pos": onset_pos,
        "onset_tp": onset_tp,
        "Onset_Recall": round(onset_rec, 4),
        "Onset_Prec": round(onset_prec, 4),
    }


def main():
    df_all = pd.read_parquet(os.path.join(STAGE3_DIR, "stage3_unified_2018_2026.parquet"))
    # Strictly filter <=2025 so 2026 stays untouched/sealed
    df = df_all[df_all["year"] <= 2025].copy()
    df_tr = df[df["split"] == "train"].copy()
    df_cal = df[df["split"] == "cal"].copy()
    df_dev = df[df["split"] == "dev"].copy()

    # Load frozen Phase 2.1 models & calibration for updated-target 2025 comparison
    with open(os.path.join(OUT_MOD, "phase2_1_calibration.json"), encoding="utf-8") as f:
        p21_meta = json.load(f)

    cal_rows = []
    dev_rows = []
    stage3_bundle = {
        "protocol_version": "stage3_v1",
        "train_years": "2018-2023",
        "calibration_year": 2024,
        "dev_check_year": 2025,
        "models": {},
    }

    for target in ["y_surge_24h", "y_surge_72h"]:
        cal_t = df_cal.dropna(subset=[target]).copy()
        dev_t = df_dev.dropna(subset=[target]).copy()
        y_cal = cal_t[target].astype(int).to_numpy()

        # Reliability stop-gate verification on 2024
        n_ev_cal, _, _ = count_events_and_recall(cal_t, target, np.zeros(len(cal_t)), gap_days=2)
        n_mo_cal = int(cal_t.loc[cal_t[target] == 1, "month"].nunique())
        if int(y_cal.sum()) < 25 or n_ev_cal < 5 or n_mo_cal < 2:
            raise RuntimeError(f"STOP GATE TRIGGERED on 2024 {target}: pos={y_cal.sum()}, ev={n_ev_cal}, months={n_mo_cal}")

        # ------------------------------------------------------------------
        # A. Test With-Dams vs No-Dams strictly on 2024, fit Platt & freeze
        # ------------------------------------------------------------------
        selected = {}
        for branch, base_feats in [("with_river", FEAT_BASE + FEAT_RIVERS), ("no_river", FEAT_BASE)]:
            feats_nodam = base_feats
            feats_dam = base_feats + FEAT_DAMS

            clf_nd = fit_xgb_candidate(df_tr, feats_nodam, target)
            clf_wd = fit_xgb_candidate(df_tr, feats_dam, target)

            raw_nd = clf_nd.predict_proba(cal_t[feats_nodam])[:, 1]
            raw_wd = clf_wd.predict_proba(cal_t[feats_dam])[:, 1]
            ap_nd = float(average_precision_score(y_cal, raw_nd))
            ap_wd = float(average_precision_score(y_cal, raw_wd))
            delta = ap_wd - ap_nd
            keep_dams = delta >= 0.005

            cal_rows.append({
                "target": target, "branch": branch,
                "cal_pos": int(y_cal.sum()), "cal_events": n_ev_cal,
                "AP_2024_no_dams": round(ap_nd, 4),
                "AP_2024_with_dams": round(ap_wd, 4),
                "delta_with_dams": round(delta, 4),
                "keep_dams": bool(keep_dams),
            })

            chosen_clf = clf_wd if keep_dams else clf_nd
            chosen_feats = feats_dam if keep_dams else feats_nodam
            chosen_raw = raw_wd if keep_dams else raw_nd

            lr, th_alert, th_watch, th_crit = fit_platt_2024(chosen_raw, y_cal)
            coef = float(lr.coef_[0][0])
            intercept = float(lr.intercept_[0])
            cal_p_24 = apply_platt_params(chosen_raw, coef, intercept)

            model_fname = f"stage3_{branch}_{'24h' if '24' in target else '72h'}.json"
            chosen_clf.save_model(os.path.join(OUT_MOD, model_fname))

            bundle_key = f"{branch}_{'24h' if '24' in target else '72h'}"
            stage3_bundle["models"][bundle_key] = {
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
                "cal_2024_ap_raw": round(float(average_precision_score(y_cal, chosen_raw)), 4),
                "cal_2024_brier": round(float(brier_score_loss(y_cal, cal_p_24)), 4),
            }
            selected[branch] = (chosen_clf, chosen_feats, coef, intercept, th_alert, keep_dams)

        # ------------------------------------------------------------------
        # B. Read-only 2025 Dev Check vs Recomputed Phase 2.1 & Rules
        # ------------------------------------------------------------------
        # 1) Frozen Stage 3 With-River
        clf_wr, feats_wr, c_wr, i_wr, th_wr, dam_wr = selected["with_river"]
        p_wr_25 = apply_platt_params(clf_wr.predict_proba(dev_t[feats_wr])[:, 1], c_wr, i_wr)
        dev_rows.append(evaluate_predictions(
            dev_t, target, p_wr_25, th_wr,
            f"Stage3 With-River ({'Dams' if dam_wr else 'No-Dams'})"
        ))

        # 2) Frozen Stage 3 No-River
        clf_nr, feats_nr, c_nr, i_nr, th_nr, dam_nr = selected["no_river"]
        p_nr_25 = apply_platt_params(clf_nr.predict_proba(dev_t[feats_nr])[:, 1], c_nr, i_nr)
        dev_rows.append(evaluate_predictions(
            dev_t, target, p_nr_25, th_nr,
            f"Stage3 No-River ({'Dams' if dam_nr else 'No-Dams'})"
        ))

        # 3) Recomputed Frozen Phase 2.1 (River-Present & River-Missing)
        pm = p21_meta[target]
        p21_clf = xgb.XGBClassifier()
        p21_clf.load_model(os.path.join(OUT_MOD, pm["model_file"]))
        p21_feats = pm["features"]

        p21_pres_raw = p21_clf.predict_proba(dev_t[p21_feats])[:, 1]
        p21_pres_p = apply_platt_params(p21_pres_raw, pm["platt_present"]["coef"], pm["platt_present"]["intercept"])
        dev_rows.append(evaluate_predictions(dev_t, target, p21_pres_p, pm["platt_present"]["th"], "Recomputed Phase 2.1 (With-River)"))

        dev_miss = dev_t.copy()
        for c in FEAT_RIVERS:
            dev_miss[c] = np.nan
        p21_miss_raw = p21_clf.predict_proba(dev_miss[p21_feats])[:, 1]
        p21_miss_p = apply_platt_params(p21_miss_raw, pm["platt_missing"]["coef"], pm["platt_missing"]["intercept"])
        dev_rows.append(evaluate_predictions(dev_t, target, p21_miss_p, pm["platt_missing"]["th"], "Recomputed Phase 2.1 (River-Missing)"))

        # 4) Today River Persistence Rule (is_river_surge_today == 1)
        riv_bin = dev_t["is_river_surge_today"].astype(int).to_numpy()
        dev_rows.append(evaluate_predictions(dev_t, target, riv_bin.astype(float), 0.5, "Rule: Today River Z>=2", binary_pred=riv_bin))

        # 5) Rain 3d Rule (>=80mm for 24h, >=70mm for 72h; + continuous rain_3d_sum AP reference)
        rcut = 80.0 if "24" in target else 70.0
        rain_val = dev_t["rain_3d_sum"].to_numpy()
        rain_bin = (rain_val >= rcut).astype(int)
        r_res_bin = evaluate_predictions(dev_t, target, rain_bin.astype(float), 0.5, f"Rule: Rain 3d >= {int(rcut)}mm (bin)", binary_pred=rain_bin)
        r_res_cont = evaluate_predictions(dev_t, target, rain_val, rcut, f"Rule: Rain 3d >= {int(rcut)}mm (cont AP)", binary_pred=rain_bin)
        dev_rows.extend([r_res_bin, r_res_cont])

    cal_df = pd.DataFrame(cal_rows)
    dev_df = pd.DataFrame(dev_rows)
    cal_df.to_csv(os.path.join(OUT_TBL, "stage3_cal_2024_selection.csv"), index=False)
    dev_df.to_csv(os.path.join(OUT_TBL, "stage3_dev_2025.csv"), index=False)

    with open(os.path.join(OUT_MOD, "stage3_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(stage3_bundle, f, indent=2)

    print("=== 2024 DAM INCLUSION SELECTION (Keep Dams iff Delta AP >= +0.005) ===")
    print(cal_df.to_string(index=False))

    print("\n=== FROZEN STAGE 3 THRESHOLDS (FIT ON 2024 ONLY) ===")
    for k, m in stage3_bundle["models"].items():
        print(f"  {k}: dams={m['dams_included']} ({m['n_features']}f) | Watch={m['th_watch']:.4f}, Alert={m['th_alert']:.4f}, Crit={m['th_critical']:.4f} | 2024 Brier={m['cal_2024_brier']:.4f}")

    print("\n=== 2025 DEV SANITY CHECK (RECOMPUTED ON 031+009+015 TARGETS; ZERO 2025 TUNING) ===")
    cols_show = ["target", "model", "n_pos", "n_events", "th_alert", "AP", "ROC_AUC", "F1", "Precision", "Recall", "Event_Recall", "Onset_Recall", "Onset_Prec", "TP", "FP", "FN"]
    print(dev_df[cols_show].to_string(index=False))

    # Protocol "Better" dry-run diagnostic on 2025 Dev
    print("\n=== PROTOCOL 'BETTER' DRY-RUN CHECK ON 2025 DEV (FINAL VERDICT ONLY ON SEALED 2026) ===")
    for target in ["y_surge_24h", "y_surge_72h"]:
        sub = dev_df[dev_df["target"] == target].set_index("model")
        wr_name = [n for n in sub.index if n.startswith("Stage3 With-River")][0]
        nr_name = [n for n in sub.index if n.startswith("Stage3 No-River")][0]
        p21_wr = "Recomputed Phase 2.1 (With-River)"
        p21_nr = "Recomputed Phase 2.1 (River-Missing)"
        riv_rule = "Rule: Today River Z>=2"
        rcut = 80 if "24" in target else 70
        rain_bin_m = f"Rule: Rain 3d >= {rcut}mm (bin)"
        rain_cont_m = f"Rule: Rain 3d >= {rcut}mm (cont AP)"

        wr_ap_ok = sub.loc[wr_name, "AP"] >= max(sub.loc[riv_rule, "AP"], sub.loc[p21_wr, "AP"]) + 0.020
        wr_f1_ok = sub.loc[wr_name, "F1"] > sub.loc[p21_wr, "F1"]
        wr_on_ok = (sub.loc[wr_name, "Onset_Recall"] >= 0.05) and (sub.loc[wr_name, "Precision"] >= 0.25) and (sub.loc[wr_name, "FPR"] <= 0.05)
        nr_ap_ok = sub.loc[nr_name, "AP"] >= max(sub.loc[rain_cont_m, "AP"], sub.loc[rain_bin_m, "AP"], sub.loc[p21_nr, "AP"]) + 0.020
        nr_f1_ok = (sub.loc[nr_name, "F1"] > sub.loc[rain_bin_m, "F1"]) and (sub.loc[nr_name, "FP"] <= sub.loc[rain_bin_m, "FP"])
        print(f"  {target} With-River: AP_ok={wr_ap_ok} ({sub.loc[wr_name,'AP']} vs max({sub.loc[riv_rule,'AP']},{sub.loc[p21_wr,'AP']})), F1_ok={wr_f1_ok} ({sub.loc[wr_name,'F1']} vs {sub.loc[p21_wr,'F1']}), Onset/Prec/FPR_ok={wr_on_ok} (OnRec={sub.loc[wr_name,'Onset_Recall']}, P={sub.loc[wr_name,'Precision']}, FPR={sub.loc[wr_name,'FPR']})")
        print(f"  {target} No-River:   AP_ok={nr_ap_ok} ({sub.loc[nr_name,'AP']} vs max(rain={sub.loc[rain_cont_m,'AP']}, p21={sub.loc[p21_nr,'AP']})), F1<=FP_ok={nr_f1_ok} (F1={sub.loc[nr_name,'F1']} vs {sub.loc[rain_bin_m,'F1']}, FP={int(sub.loc[nr_name,'FP'])} vs {int(sub.loc[rain_bin_m,'FP'])})")


if __name__ == "__main__":
    main()
