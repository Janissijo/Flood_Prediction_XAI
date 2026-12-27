"""
21_eval_sealed_2026_once.py
---------------------------
Frozen ONE-SHOT evaluation script for sealed 2026-01-01 .. 2026-12-26.
DO NOT RUN until PROTOCOL.md, frozen models, and stage3_calibration.json are committed
and explicit user approval is granted.
Implements the exact pre-committed evaluation & 'Better' rule from PROTOCOL.md.
"""

import json
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE3_DIR = os.path.join(BASE, "Data", "stage3_2026")
OUT_MOD = os.path.join(BASE, "outputs", "models")
OUT_TBL = os.path.join(BASE, "outputs", "tables")

FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]


def count_events_and_recall(df_sub, y_true_col, y_pred_bin, gap_days=2):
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


def apply_platt_params(raw_p, coef, intercept):
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def evaluate_predictions(df_sub, target_col, prob_score, th_alert, label, binary_pred=None):
    y = df_sub[target_col].astype(int).to_numpy()
    yp = binary_pred if binary_pred is not None else (prob_score >= th_alert).astype(int)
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

    onset_m = df_sub["is_river_surge_today"].to_numpy() == 0
    yo = y[onset_m]
    ypo = yp[onset_m]
    return {
        "target": target_col,
        "model": label,
        "n_rows": len(y),
        "n_pos": int(y.sum()),
        "n_events": n_ev,
        "th_alert": round(float(th_alert), 4),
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
        "onset_pos": int(yo.sum()),
        "onset_tp": int(((ypo == 1) & (yo == 1)).sum()),
        "Onset_Recall": round(float(recall_score(yo, ypo, zero_division=0)), 4),
        "Onset_Prec": round(float(precision_score(yo, ypo, zero_division=0)), 4),
    }


def main():
    out_csv = os.path.join(OUT_TBL, "stage3_sealed_2026.csv")
    if os.path.exists(out_csv):
        raise FileExistsError(f"Refusing to overwrite existing sealed 2026 results file: {out_csv}")

    df_all = pd.read_parquet(os.path.join(STAGE3_DIR, "stage3_unified_2018_2026.parquet"))
    df_26 = df_all[df_all["year"] == 2026].copy()

    # Report 2026 positives & separate events
    n_pos_today = int(df_26["is_river_surge_today"].sum())
    n_ev_today, _, _ = count_events_and_recall(df_26, "is_river_surge_today", np.zeros(len(df_26)), gap_days=2)
    st_day = df_26.groupby("date")["is_river_surge_today"].max().sort_index().to_frame("flag")
    st_day["district"] = "STATE"
    st_day["date"] = st_day.index
    n_st_ep, _, _ = count_events_and_recall(st_day.reset_index(drop=True), "flag", np.zeros(len(st_day)), gap_days=2)
    print(f"=== SEALED 2026 DATA SUMMARY (2026-01-01 .. {df_26['date'].max()}) ===")
    print(f"  Today surges: pos={n_pos_today}, dist_events={n_ev_today}, statewide_episodes={n_st_ep}")
    mb = df_26.groupby("month")[["is_river_surge_today", "y_surge_24h", "y_surge_72h"]].sum().astype(int)
    print("  Monthly 2026 positives:\n" + mb[mb.sum(axis=1) > 0].to_string())

    with open(os.path.join(OUT_MOD, "stage3_calibration.json"), encoding="utf-8") as f:
        s3_meta = json.load(f)
    with open(os.path.join(OUT_MOD, "phase2_1_calibration.json"), encoding="utf-8") as f:
        p21_meta = json.load(f)

    rows = []
    for target in ["y_surge_24h", "y_surge_72h"]:
        ev_df = df_26.dropna(subset=[target]).copy()
        hz = "24h" if "24" in target else "72h"

        for branch in ["with_river", "no_river"]:
            info = s3_meta["models"][f"{branch}_{hz}"]
            clf = xgb.XGBClassifier()
            clf.load_model(os.path.join(OUT_MOD, info["model_file"]))
            prob = apply_platt_params(clf.predict_proba(ev_df[info["features"]])[:, 1], info["platt_coef"], info["platt_intercept"])
            tag = f"Stage3 {'With-River' if branch=='with_river' else 'No-River'} ({'Dams' if info['dams_included'] else 'No-Dams'})"
            rows.append(evaluate_predictions(ev_df, target, prob, info["th_alert"], tag))

        pm = p21_meta[target]
        p21_clf = xgb.XGBClassifier()
        p21_clf.load_model(os.path.join(OUT_MOD, pm["model_file"]))
        p21_feats = pm["features"]
        p21_pres = apply_platt_params(p21_clf.predict_proba(ev_df[p21_feats])[:, 1], pm["platt_present"]["coef"], pm["platt_present"]["intercept"])
        rows.append(evaluate_predictions(ev_df, target, p21_pres, pm["platt_present"]["th"], "Recomputed Phase 2.1 (With-River)"))

        ev_miss = ev_df.copy()
        for c in FEAT_RIVERS:
            ev_miss[c] = np.nan
        p21_miss = apply_platt_params(p21_clf.predict_proba(ev_miss[p21_feats])[:, 1], pm["platt_missing"]["coef"], pm["platt_missing"]["intercept"])
        rows.append(evaluate_predictions(ev_df, target, p21_miss, pm["platt_missing"]["th"], "Recomputed Phase 2.1 (River-Missing)"))

        riv_bin = ev_df["is_river_surge_today"].astype(int).to_numpy()
        rows.append(evaluate_predictions(ev_df, target, riv_bin.astype(float), 0.5, "Rule: Persistence (Today Surge bin)", binary_pred=riv_bin))

        rv_cont = np.maximum(ev_df["river_q_z_max"].fillna(-5.0).to_numpy(), ev_df["river_rwl_z_max"].fillna(-5.0).to_numpy())
        rows.append(evaluate_predictions(ev_df, target, rv_cont, 2.0, "Rule: Today River Z>=2 (cont AP, Z>=2 bin)", binary_pred=(rv_cont >= 2.0).astype(int)))
        rows.append(evaluate_predictions(ev_df, target, rv_cont, 2.0, "Rule: Today River Z (cont AP, surge bin)", binary_pred=riv_bin))

        rcut = 80.0 if "24" in target else 70.0
        rain_val = ev_df["rain_3d_sum"].to_numpy()
        rain_bin = (rain_val >= rcut).astype(int)
        rows.append(evaluate_predictions(ev_df, target, rain_bin.astype(float), 0.5, f"Rule: Rain 3d >= {int(rcut)}mm (bin)", binary_pred=rain_bin))
        rows.append(evaluate_predictions(ev_df, target, rain_val, rcut, f"Rule: Rain 3d >= {int(rcut)}mm (cont AP)", binary_pred=rain_bin))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_csv, index=False)
    print("\n=== SEALED 2026 RESULTS ===")
    cols_print = ["target", "model", "n_pos", "n_events", "th_alert", "AP", "ROC_AUC", "F1", "Precision", "Recall", "events_caught", "Event_Recall", "Onset_Recall", "Onset_Prec", "TP", "FP", "FN", "FPR"]
    print(res_df[cols_print].to_string(index=False))

    print("\n=== PRE-COMMITTED 'BETTER' VERDICT ON SEALED 2026 ===")
    for target in ["y_surge_24h", "y_surge_72h"]:
        sub = res_df[res_df["target"] == target].set_index("model")
        wr_name = [n for n in sub.index if n.startswith("Stage3 With-River")][0]
        nr_name = [n for n in sub.index if n.startswith("Stage3 No-River")][0]
        riv_pers = "Rule: Persistence (Today Surge bin)"
        riv_cont = "Rule: Today River Z>=2 (cont AP, Z>=2 bin)"
        p21_wr = "Recomputed Phase 2.1 (With-River)"
        p21_nr = "Recomputed Phase 2.1 (River-Missing)"
        rcut = 80 if "24" in target else 70
        rain_bin_m = f"Rule: Rain 3d >= {rcut}mm (bin)"
        rain_cont_m = f"Rule: Rain 3d >= {rcut}mm (cont AP)"

        wr_pass = (
            sub.loc[wr_name, "AP"] >= max(sub.loc[riv_cont, "AP"], sub.loc[riv_pers, "AP"], sub.loc[p21_wr, "AP"]) + 0.020
            and sub.loc[wr_name, "F1"] > max(sub.loc[riv_cont, "F1"], sub.loc[riv_pers, "F1"], sub.loc[p21_wr, "F1"])
            and sub.loc[wr_name, "Onset_Recall"] >= 0.05
            and sub.loc[wr_name, "Precision"] >= 0.25
            and sub.loc[wr_name, "FPR"] <= 0.05
        )
        nr_pass = (
            sub.loc[nr_name, "AP"] >= max(sub.loc[rain_cont_m, "AP"], sub.loc[rain_bin_m, "AP"], sub.loc[p21_nr, "AP"]) + 0.020
            and sub.loc[nr_name, "F1"] > sub.loc[rain_bin_m, "F1"]
            and sub.loc[nr_name, "FP"] <= sub.loc[rain_bin_m, "FP"]
        )
        print(f"  {target} With-River BETTER? {wr_pass} | No-River BETTER? {nr_pass} | BOTH? {wr_pass and nr_pass}")


if __name__ == "__main__":
    main()
