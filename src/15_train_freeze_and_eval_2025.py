"""
15_train_freeze_and_eval_2025.py
--------------------------------
Frozen Phase 2.1 Training, Dual 2022 Calibration, and ONCE-ONLY Sealed 2025 Evaluation:
- Features selected strictly on 2022: Open-Meteo Rain + Terrain + Extended KSEB Dams + CWC Rivers.
- Trains on 2018-2021 with 2x River-Dropout (normal copy + river_* = NaN copy) for all 3 targets.
- Fits TWO Platt calibrators on 2022 ONLY:
    1) River-Present calibrator (2022 with CWC rivers intact)
    2) River-Missing calibrator (2022 with all 8 river_* columns masked to NaN)
- Evaluates ONCE on untouched, sealed 2025 (complete CWC y_surge_24h & y_surge_72h through 2025-12-31)
  reporting Overall AP, River-Present AP, River-Missing AP, and New-Onset Recall & Precision.
"""

import json, os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_score, recall_score, f1_score, precision_recall_curve
)
from sklearn.calibration import calibration_curve

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
OUT_MOD = os.path.join(BASE, "outputs", "models")
OUT_FIG = os.path.join(BASE, "outputs", "figures")
os.makedirs(OUT_TBL, exist_ok=True)
os.makedirs(OUT_MOD, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

FEAT_RAIN_TERRAIN = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "water_balance_1d",
    "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy",
]
FEAT_DAMS_EXT = [
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum",
    "dam_rule_headroom_min_m", "dam_inflow_max", "dam_outflow_sum", "dam_net_inflow_max",
]
FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]
FEATURES_FULL = FEAT_RAIN_TERRAIN + FEAT_DAMS_EXT + FEAT_RIVERS

def mask_rivers(df_in, cols):
    out = df_in.copy()
    for c in cols:
        if c in out.columns:
            out[c] = np.nan
    return out

def fit_platt(raw_p, y_val):
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0)
    lr.fit(logit, y_val)
    cal_p = lr.predict_proba(logit)[:, 1]
    pr, rc, th = precision_recall_curve(y_val, cal_p)
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    bth = 0.25
    if len(th) > 0:
        valid = np.where((th >= 0.15) & (th <= 0.65))[0]
        if len(valid) > 0:
            bth = float(th[valid[int(np.argmax(f1[valid]))]])
    return lr, bth

def apply_platt(raw_p, lr):
    eps = 1e-6
    p = np.clip(raw_p, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return lr.predict_proba(logit)[:, 1]

def train_dropout_model(df_tr, df_val, feats, target_col, use_dropout=True):
    tr = df_tr.dropna(subset=[target_col]).copy()
    va = df_val.dropna(subset=[target_col]).copy()

    rv_in = [c for c in FEAT_RIVERS if c in feats]
    if use_dropout and rv_in:
        tr_fit = pd.concat([tr, mask_rivers(tr, rv_in)], ignore_index=True)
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

    pl_pres, th_pres = fit_platt(clf.predict_proba(va[feats])[:, 1], y_va)
    if rv_in:
        va_nr = mask_rivers(va, rv_in)
        pl_miss, th_miss = fit_platt(clf.predict_proba(va_nr[feats])[:, 1], y_va)
    else:
        pl_miss, th_miss = pl_pres, th_pres

    return clf, pl_pres, th_pres, pl_miss, th_miss

def calc_metrics(y_true, scores, th, split_name, target_label, mode_name, is_prob=True):
    pred = (scores >= th).astype(int)
    return {
        "split": split_name,
        "target": target_label,
        "model": mode_name,
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "prevalence": round(float(y_true.mean()), 4),
        "threshold": round(float(th), 3),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "brier": round(float(brier_score_loss(y_true, scores)), 4) if is_prob else np.nan,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }

def main():
    print("=== Phase 2.1 Frozen Training + Dual 2022 Calib + Sealed 2025 Eval ===", flush=True)
    df = pd.read_parquet(os.path.join(DATA, "phase2_1_unified_2018_2025.parquet")).sort_values(["district", "date"]).reset_index(drop=True)
    df_tr = df[df["year"].isin([2018, 2019, 2020, 2021])].copy()
    df_val = df[df["year"] == 2022].copy()
    df_25 = df[df["year"] == 2025].copy()
    print(f"Rows -> Train(18-21): {len(df_tr):,} | Val(2022): {len(df_val):,} | Sealed Test(2025): {len(df_25):,}")

    # Train ALL 3 targets with River-Dropout (frozen config D) + compare No-Dropout & Rain-Only baselines
    frozen_models = {}
    cal_meta = {}
    rows_2022 = []
    rows_2025 = []
    onset_2025 = []

    configs = [
        ("1. Rain + Terrain only", FEAT_RAIN_TERRAIN, False),
        ("2. Rain + Terrain + Extended Dams (No Rivers)", FEAT_RAIN_TERRAIN + FEAT_DAMS_EXT, False),
        ("3. Rivers Only (CWC RWL + Q)", FEAT_RIVERS, False),
        ("4. No-Dropout Full (Baseline)", FEATURES_FULL, False),
        ("5. Frozen River-Dropout Full", FEATURES_FULL, True),
    ]

    for tcol, tlabel in [
        ("y_surge_24h", "Next-24h River Surge (CWC Q/RWL)"),
        ("y_surge_72h", "Next-72h River Surge (CWC Q/RWL)"),
        ("y_hazard_72h", "Next-72h Hazard (CWC+IFI/KSDMA)"),
    ]:
        va = df_val.dropna(subset=[tcol]).copy()
        y_va = va[tcol].astype(int).values
        onset_va = va["is_river_surge_today"].values == 0

        for cname, feats, drop_flag in configs:
            clf, pl_pres, th_pres, pl_miss, th_miss = train_dropout_model(df_tr, df_val, feats, tcol, use_dropout=drop_flag)
            rv_in = [c for c in FEAT_RIVERS if c in feats]

            # 2022 Validation metrics (River-Present & River-Missing)
            p_va_pres = apply_platt(clf.predict_proba(va[feats])[:, 1], pl_pres)
            rows_2022.append(calc_metrics(y_va, p_va_pres, th_pres, "2022_Val (River Present)", tlabel, cname))
            if rv_in:
                p_va_miss = apply_platt(clf.predict_proba(mask_rivers(va, rv_in)[feats])[:, 1], pl_miss)
                rows_2022.append(calc_metrics(y_va, p_va_miss, th_miss, "2022_Val (River Missing)", tlabel, cname))

            # Evaluate ONCE on Sealed 2025 for CWC Surge targets (complete 2025 ground truth)
            if tcol in ("y_surge_24h", "y_surge_72h"):
                te = df_25.dropna(subset=[tcol]).copy()
                y_te = te[tcol].astype(int).values
                onset_te = te["is_river_surge_today"].values == 0

                p_te_pres = apply_platt(clf.predict_proba(te[feats])[:, 1], pl_pres)
                rows_2025.append(calc_metrics(y_te, p_te_pres, th_pres, "2025_Sealed (River Present)", tlabel, cname))
                onset_2025.append(calc_metrics(y_te[onset_te], p_te_pres[onset_te], th_pres, "2025_Sealed (River Present) [New Onset]", tlabel, cname))

                if rv_in:
                    p_te_miss = apply_platt(clf.predict_proba(mask_rivers(te, rv_in)[feats])[:, 1], pl_miss)
                    rows_2025.append(calc_metrics(y_te, p_te_miss, th_miss, "2025_Sealed (River Missing)", tlabel, cname))
                    onset_2025.append(calc_metrics(y_te[onset_te], p_te_miss[onset_te], th_miss, "2025_Sealed (River Missing) [New Onset]", tlabel, cname))

            if cname == "5. Frozen River-Dropout Full":
                mfile = f"phase2_1_{tcol}.json"
                clf.save_model(os.path.join(OUT_MOD, mfile))
                frozen_models[tcol] = (clf, pl_pres, th_pres, pl_miss, th_miss)
                cal_meta[tcol] = {
                    "model_file": mfile,
                    "features": FEATURES_FULL,
                    "platt_present": {"coef": float(pl_pres.coef_[0][0]), "intercept": float(pl_pres.intercept_[0]), "th": round(th_pres, 4)},
                    "platt_missing": {"coef": float(pl_miss.coef_[0][0]), "intercept": float(pl_miss.intercept_[0]), "th": round(th_miss, 4)},
                }

        # Add Persistence & River-Z Rule benchmarks on Sealed 2025 for surge targets
        if tcol in ("y_surge_24h", "y_surge_72h"):
            te = df_25.dropna(subset=[tcol]).copy()
            y_te = te[tcol].astype(int).values
            rv_rule = np.maximum(te["river_q_z_max"].fillna(-5).values, te["river_rwl_z_max"].fillna(-5).values)
            pers = te["is_river_surge_today"].astype(float).values
            rows_2025.append(calc_metrics(y_te, rv_rule, 2.0, "2025_Sealed (River Present)", tlabel, "6. No-ML Rule: Today River Z>=2", is_prob=False))
            rows_2025.append(calc_metrics(y_te, pers, 0.5, "2025_Sealed (River Present)", tlabel, "7. Persistence (Today Surge)", is_prob=True))

    df_22_tbl = pd.DataFrame(rows_2022)
    df_25_tbl = pd.DataFrame(rows_2025)
    df_on25 = pd.DataFrame(onset_2025)
    df_22_tbl.to_csv(os.path.join(OUT_TBL, "phase2_1_val_2022.csv"), index=False)
    df_25_tbl.to_csv(os.path.join(OUT_TBL, "phase2_1_sealed_2025.csv"), index=False)
    df_on25.to_csv(os.path.join(OUT_TBL, "phase2_1_onset_2025.csv"), index=False)
    with open(os.path.join(OUT_MOD, "phase2_1_calibration.json"), "w") as f:
        json.dump(cal_meta, f, indent=2)

    print("\n=== SEALED 2025 HOLDOUT RESULTS (ONCE-ONLY TEST) ===")
    print(df_25_tbl[["split", "target", "model", "pos", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]].to_string(index=False))
    print("\n=== SEALED 2025 NEW-ONSET RESULTS (DAYS NOT SURGING TODAY) ===")
    print(df_on25[["split", "target", "model", "pos", "pr_auc", "recall", "precision", "f1"]].to_string(index=False))

    # Tier Calibration Check on Sealed 2025 (River-Present vs River-Missing) for Next-72h River Surge
    clf72, pl_p72, _, pl_m72, _ = frozen_models["y_surge_72h"]
    te72 = df_25.dropna(subset=["y_surge_72h"]).copy()
    p25_pres = apply_platt(clf72.predict_proba(te72[FEATURES_FULL])[:, 1], pl_p72)
    p25_miss = apply_platt(clf72.predict_proba(mask_rivers(te72, FEAT_RIVERS)[FEATURES_FULL])[:, 1], pl_m72)
    for tag, sc in [("River-Present", p25_pres), ("River-Missing", p25_miss)]:
        tier_s = np.where(sc >= 0.60, "CRITICAL (>=60%)", np.where(sc >= 0.35, "ALERT (35-59%)", np.where(sc >= 0.15, "WATCH (15-34%)", "NORMAL (<15%)")))
        print(f"\n=== Sealed 2025 Tier Event Rates ({tag}, Next-72h Surge) ===")
        print(pd.DataFrame({"tier": tier_s, "y": te72["y_surge_72h"]}).groupby("tier")["y"].agg(["count", "mean"]).round(4).to_string())

    # Global SHAP on Sealed 2025 (Both River-Present and River-Missing!)
    expl = shap.TreeExplainer(clf72)
    sv_pres = expl(te72[FEATURES_FULL])
    sv_miss = expl(mask_rivers(te72, FEAT_RIVERS)[FEATURES_FULL])
    shap_df = pd.DataFrame({
        "feature": FEATURES_FULL,
        "mean_abs_shap_river_present": np.abs(sv_pres.values).mean(axis=0),
        "mean_abs_shap_river_missing": np.abs(sv_miss.values).mean(axis=0),
    }).sort_values("mean_abs_shap_river_present", ascending=False).reset_index(drop=True)
    shap_df.to_csv(os.path.join(OUT_TBL, "phase2_1_shap_importance.csv"), index=False)

    # Feature Correlations (2018-2025)
    corr_cols = [
        "rain_1d", "rain_3d_sum", "rain_7d_sum", "rain_30d_sum",
        "dam_storage_pct_max", "dam_headroom_min_m", "dam_inflow_max", "dam_net_inflow_max",
        "river_rwl_z_max", "river_rwl_rise_3d", "river_q_z_max",
        "y_surge_24h", "y_surge_72h",
    ]
    df[corr_cols].corr().round(3).to_csv(os.path.join(OUT_TBL, "phase2_1_feature_correlations.csv"))

    # District Patterns (2018-2025 CWC Surges)
    dist_rows = []
    for d, grp in df.groupby("district"):
        sub = grp.dropna(subset=["y_surge_72h"])
        pos_g = sub[sub["y_surge_72h"] == 1]
        norm_g = sub[sub["y_surge_72h"] == 0]
        dist_rows.append({
            "district": d,
            "surge_72h_rate_pct": round(float(pos_g.shape[0] / len(sub) * 100), 2),
            "median_3d_rain_on_surge_mm": round(float(pos_g["rain_3d_sum"].median()), 1) if len(pos_g) else np.nan,
            "median_3d_rain_normal_mm": round(float(norm_g["rain_3d_sum"].median()), 1),
            "median_inflow_on_surge": round(float(pos_g["dam_inflow_max"].median()), 1) if pos_g["dam_inflow_max"].notna().any() else np.nan,
            "has_kseb_dams": "Yes" if grp["dam_feed_active"].max() == 1 else "No",
        })
    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT_TBL, "phase2_1_district_patterns.csv"), index=False)

    # Score full 2018-2025 timeline (dual calibrated: uses pl_present when gauges active, pl_missing when blank)
    has_rv = df["has_river_sensor"].values == 1
    for tcol in ["y_surge_24h", "y_surge_72h", "y_hazard_72h"]:
        clf_f, pl_p, _, pl_m, _ = frozen_models[tcol]
        raw_p = clf_f.predict_proba(df[FEATURES_FULL])[:, 1]
        df[f"prob_{tcol}"] = np.where(has_rv, apply_platt(raw_p, pl_p), apply_platt(raw_p, pl_m))
        raw_nr = clf_f.predict_proba(mask_rivers(df, FEAT_RIVERS)[FEATURES_FULL])[:, 1]
        df[f"prob_noriv_{tcol}"] = apply_platt(raw_nr, pl_m)

    df["eval_partition"] = np.select(
        [df["year"] <= 2021, df["year"] == 2022, df["year"].isin([2023, 2024]), df["year"] == 2025],
        ["Train (2018-21)", "Calib/Val (2022)", "Prior Audit Ref (2023-24)", "Sealed Test (2025)"],
        default="Other",
    )
    out_scored = os.path.join(DATA, "phase2_1_scored_2018_2025.parquet")
    df.to_parquet(out_scored, index=False)
    print(f"Saved {out_scored}")

    # Visual Figures (300 DPI)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    sub25 = df_25_tbl[df_25_tbl["target"] == "Next-72h River Surge (CWC Q/RWL)"]
    models_plot = ["1. Rain + Terrain only", "2. Rain + Terrain + Extended Dams (No Rivers)", "4. No-Dropout Full (Baseline)", "5. Frozen River-Dropout Full"]
    labels_x = ["Rain+Terrain\nOnly", "Rain+Terrain\n+KSEB Dams", "No-Dropout\nFull Model", "River-Dropout\nFull Model"]
    ap_p = [float(sub25[(sub25["model"] == m) & (sub25["split"].str.contains("Present"))]["pr_auc"].iloc[0]) for m in models_plot]
    ap_m = []
    for m in models_plot:
        s_m = sub25[(sub25["model"] == m) & (sub25["split"].str.contains("Missing"))]["pr_auc"]
        ap_m.append(float(s_m.iloc[0]) if len(s_m) else float(sub25[sub25["model"] == m]["pr_auc"].iloc[0]))
    x = np.arange(len(models_plot))
    w = 0.35
    b1 = ax.bar(x - w/2, ap_p, w, label="River Gauges Present", color="#1565C0", edgecolor="black")
    b2 = ax.bar(x + w/2, ap_m, w, label="River Gauges Missing (Live Mode)", color="#EF6C00", edgecolor="black")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=9, fontweight="bold")
    ax.set_ylabel("Average Precision (PR-AUC, Sealed 2025)")
    ax.set_title("Sealed 2025 Holdout: River-Dropout Preserves Skill When Gauges Are Missing (Next-72h Surge)", fontweight="bold")
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_1_fig1_river_dropout_lift.png"), dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for lbl, col, preds in [("River-Present (2025)", "#1565C0", p25_pres), ("River-Missing (2025)", "#EF6C00", p25_miss)]:
        pt, pp = calibration_curve(te72["y_surge_72h"].astype(int), preds, n_bins=8, strategy="quantile")
        ax.plot(pp, pt, "o-", linewidth=2, color=col, label=lbl)
    ax.set_xlabel("Predicted 72h Surge Probability")
    ax.set_ylabel("Observed 2025 Surge Frequency")
    ax.set_title("Dual Calibration Reliability (Sealed 2025 Holdout)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_1_fig2_calibration_2025.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
