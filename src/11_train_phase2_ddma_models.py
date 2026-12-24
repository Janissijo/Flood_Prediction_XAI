"""
11_train_phase2_ddma_models.py
------------------------------
Train, calibrate, and run full 5-way ablation for the Phase 2 Kerala DDMA Decision Models (2018-2024):
- Uses average_precision_score (exact area under step PR curve, never trapezoidal-inflated)
  for BOTH models AND binary persistence benchmarks.
- Temporal Split (Zero Leakage — all scalers/station stats fit <= 2021-12-31):
    * Train: 2018-2021 (4 years)
    * Calib/Val: 2022 (1 year, Platt scaling & threshold selection)
    * Out-of-Time Test: 2023-2024 (2 full years)
- Benchmarks full 5-way ablation:
    1. Rain + Terrain only
    2. Rain + Terrain + ERA5 SM + Dams (No Rivers)
    3. Rivers Only (CWC RWL + Q)
    4. Rain + Terrain + Rivers (No SM/Dams)
    5. Full Model (Rain + Terrain + Rivers + ERA5 SM + Dams)
    6. Simple River Rule (Today Max River Z-Score) & Persistence (Today Surge)
"""

import json, os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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
    "rain_burst_ratio", "rain_zscore", "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy"
]
FEAT_SM_DAMS = [
    "sm_0_7", "sm_7_28", "sm_28_100", "sm_100_255",
    "sm_root_zscore", "sm_deep_zscore", "sm_surface_rise_3d", "sm_root_rise_3d",
    "water_balance_1d", "saturation_x_burst",
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum",
]
FEAT_RIVERS = [
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
]
FEATURES_FULL = FEAT_RAIN_TERRAIN + FEAT_SM_DAMS + FEAT_RIVERS

ABLATION_CONFIGS = [
    ("1. Rain + Terrain only", FEAT_RAIN_TERRAIN),
    ("2. Rain + Terrain + ERA5 SM + Dams (No Rivers)", FEAT_RAIN_TERRAIN + FEAT_SM_DAMS),
    ("3. Rivers Only (CWC RWL + Q)", FEAT_RIVERS),
    ("4. Rain + Terrain + Rivers (No SM/Dams)", FEAT_RAIN_TERRAIN + FEAT_RIVERS),
    ("5. Full Model (Rain + Terrain + Rivers + SM + Dams)", FEATURES_FULL),
]

def train_and_calibrate(df_tr, df_val, df_te, feats, target_col):
    tr = df_tr.dropna(subset=[target_col]).copy()
    va = df_val.dropna(subset=[target_col]).copy()
    te = df_te.dropna(subset=[target_col]).copy()

    y_tr = tr[target_col].astype(int).values
    y_va = va[target_col].astype(int).values
    y_te = te[target_col].astype(int).values

    pos = max(int((y_tr == 1).sum()), 1)
    spw = float(np.sqrt(int((y_tr == 0).sum()) / pos))

    clf = xgb.XGBClassifier(
        n_estimators=220, max_depth=4, min_child_weight=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, reg_alpha=1.0,
        scale_pos_weight=spw, random_state=SEED, tree_method="hist", eval_metric="logloss",
    )
    clf.fit(tr[feats], y_tr)

    raw_va = clf.predict_proba(va[feats])[:, 1]
    raw_te = clf.predict_proba(te[feats])[:, 1]

    eps = 1e-6
    logit_va = np.log(np.clip(raw_va, eps, 1 - eps) / (1 - np.clip(raw_va, eps, 1 - eps))).reshape(-1, 1)
    logit_te = np.log(np.clip(raw_te, eps, 1 - eps) / (1 - np.clip(raw_te, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(C=1.0)
    platt.fit(logit_va, y_va)
    cal_va = platt.predict_proba(logit_va)[:, 1]
    cal_te = platt.predict_proba(logit_te)[:, 1]

    p_v, r_v, th_v = precision_recall_curve(y_va, cal_va)
    f1_v = 2 * p_v * r_v / (p_v + r_v + 1e-9)
    best_th = 0.25
    if len(th_v) > 0:
        valid_idx = np.where((th_v >= 0.15) & (th_v <= 0.60))[0]
        if len(valid_idx) > 0:
            best_th = float(th_v[valid_idx[int(np.argmax(f1_v[valid_idx]))]])

    return clf, platt, best_th, y_te, cal_te, te

def eval_metrics(y_true, scores, th, label_name, model_name, is_prob=True):
    pred = (scores >= th).astype(int)
    return {
        "target": label_name,
        "model": model_name,
        "n_test": int(len(y_true)),
        "pos_test": int(y_true.sum()),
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
    print("=== Phase 2 DDMA Training & 5-Way Ablation (2018-2024) ===", flush=True)
    df = pd.read_parquet(os.path.join(DATA, "phase2_unified_2018_2024.parquet"))
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    df_tr = df[df["year"].isin([2018, 2019, 2020, 2021])].copy()
    df_val = df[df["year"] == 2022].copy()
    df_te = df[df["year"].isin([2023, 2024])].copy()
    print(f"Split rows -> Train (2018-21): {len(df_tr):,} | Calib (2022): {len(df_val):,} | Test (2023-24): {len(df_te):,}", flush=True)

    targets = [
        ("y_surge_24h", "Next-24h River Surge (CWC Q/RWL)"),
        ("y_surge_72h", "Next-72h River Surge (CWC Q/RWL)"),
        ("y_hazard_72h", "Next-72h Hydro Hazard (Rivers+IFI)"),
    ]

    metrics_rows = []
    ablation_rows = []
    onset_rows = []
    cal_params = {}
    saved_models = {}

    for tcol, tlabel in targets:
        res_by_cfg = {}
        for cfg_name, feats in ABLATION_CONFIGS:
            clf, platt, th, y_te, cal_te, te_clean = train_and_calibrate(df_tr, df_val, df_te, feats, tcol)
            m = eval_metrics(y_te, cal_te, th, tlabel, cfg_name, is_prob=True)
            ablation_rows.append(m)
            res_by_cfg[cfg_name] = (clf, platt, th, y_te, cal_te, te_clean)
            if cfg_name.startswith("1.") or cfg_name.startswith("4.") or cfg_name.startswith("5."):
                metrics_rows.append(m)

        # Benchmarks: No-ML River Z-Max score & Persistence (today surge)
        _, _, _, y_te, _, te_clean = res_by_cfg["5. Full Model (Rain + Terrain + Rivers + SM + Dams)"]
        river_score = np.maximum(te_clean["river_q_z_max"].fillna(-5).values, te_clean["river_rwl_z_max"].fillna(-5).values)
        m_rv_rule = eval_metrics(y_te, river_score, 2.0, tlabel, "6. No-ML Rule: Today River Z-Max", is_prob=False)
        pers_p = te_clean["is_river_surge_today"].astype(float).values
        m_pers = eval_metrics(y_te, pers_p, 0.5, tlabel, "7. Persistence (Today Surge)", is_prob=True)
        ablation_rows.extend([m_rv_rule, m_pers])
        metrics_rows.append(m_pers)

        # New-Onset subset (days NOT already surging on day t)
        onset_mask = te_clean["is_river_surge_today"].values == 0
        for cfg_name in ["1. Rain + Terrain only", "4. Rain + Terrain + Rivers (No SM/Dams)", "5. Full Model (Rain + Terrain + Rivers + SM + Dams)"]:
            _, _, th_c, _, cal_c, _ = res_by_cfg[cfg_name]
            onset_rows.append(eval_metrics(y_te[onset_mask], cal_c[onset_mask], th_c, tlabel + " [New Onset]", cfg_name, is_prob=True))

        # Save Full Model + Platt parameters
        clf_f, pl_f, th_f, _, _, _ = res_by_cfg["5. Full Model (Rain + Terrain + Rivers + SM + Dams)"]
        mod_file = f"phase2_{tcol}.json"
        clf_f.save_model(os.path.join(OUT_MOD, mod_file))
        saved_models[tcol] = (clf_f, pl_f, th_f)
        cal_params[tcol] = {
            "model_file": mod_file,
            "platt_coef": float(pl_f.coef_[0][0]),
            "platt_intercept": float(pl_f.intercept_[0]),
            "val_best_threshold": round(float(th_f), 4),
            "tier_thresholds": {"watch": 0.15, "alert": 0.35, "critical": 0.60},
        }

    df_met = pd.DataFrame(metrics_rows)
    df_abl = pd.DataFrame(ablation_rows)
    df_on = pd.DataFrame(onset_rows)
    df_met.to_csv(os.path.join(OUT_TBL, "phase2_model_metrics.csv"), index=False)
    df_abl.to_csv(os.path.join(OUT_TBL, "phase2_ablation_5way.csv"), index=False)
    df_on.to_csv(os.path.join(OUT_TBL, "phase2_onset_metrics.csv"), index=False)
    with open(os.path.join(OUT_MOD, "phase2_calibration.json"), "w") as f:
        json.dump(cal_params, f, indent=2)

    print("\n=== Full 5-Way Ablation (2023-2024 Out-of-Time Test, AP = Average Precision) ===")
    print(df_abl[["target", "model", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]].to_string(index=False))
    print("\n=== New-Onset Evaluation (Days NOT Surging Today) ===")
    print(df_on[["target", "model", "pos_test", "threshold", "pr_auc", "roc_auc", "recall", "precision", "f1"]].to_string(index=False))

    # Tier Empirical Calibration Check on 2023-2024
    clf_h72, pl_h72, _ = saved_models["y_hazard_72h"]
    te_h72 = df_te.dropna(subset=["y_hazard_72h"]).copy()
    raw_h = clf_h72.predict_proba(te_h72[FEATURES_FULL])[:, 1]
    eps = 1e-6
    logit_h = np.log(np.clip(raw_h, eps, 1 - eps) / (1 - np.clip(raw_h, eps, 1 - eps))).reshape(-1, 1)
    p_h72 = pl_h72.predict_proba(logit_h)[:, 1]
    te_h72["tier"] = np.where(p_h72 >= 0.60, "CRITICAL (>=60%)", np.where(p_h72 >= 0.35, "ALERT (35-59%)", np.where(p_h72 >= 0.15, "WATCH (15-34%)", "NORMAL (<15%)")))
    print("\n=== 2023-2024 Empirical Event Rate by Tier (Next-72h Hydro Hazard) ===")
    print(te_h72.groupby("tier")["y_hazard_72h"].agg(["count", "mean"]).round(4).to_string())

    # SHAP Drivers
    expl = shap.TreeExplainer(clf_h72)
    sv = expl(te_h72[FEATURES_FULL])
    shap_imp = pd.DataFrame({
        "feature": FEATURES_FULL, "mean_abs_shap": np.abs(sv.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_imp.to_csv(os.path.join(OUT_TBL, "phase2_shap_importance.csv"), index=False)

    # Feature Correlations
    corr_cols = [
        "rain_1d", "rain_3d_sum", "rain_7d_sum", "rain_30d_sum",
        "sm_0_7", "sm_28_100", "sm_100_255", "sm_root_zscore",
        "river_rwl_z_max", "river_rwl_rise_3d", "river_q_z_max",
        "dam_storage_pct_max", "dam_headroom_min_m",
        "y_surge_24h", "y_surge_72h", "y_hazard_72h"
    ]
    df[corr_cols].corr().round(3).to_csv(os.path.join(OUT_TBL, "phase2_feature_correlations.csv"))

    # District Patterns Table
    dist_rows = []
    for d, grp in df.groupby("district"):
        sub_h = grp.dropna(subset=["y_hazard_72h"])
        pos_g = sub_h[sub_h["y_hazard_72h"] == 1]
        norm_g = sub_h[sub_h["y_hazard_72h"] == 0]
        hi_cond = sub_h[(sub_h["rain_3d_sum"] >= 100) & (sub_h["sm_root_zscore"] >= 0.5)]
        dist_rows.append({
            "district": d,
            "total_days": int(len(sub_h)),
            "hazard_72h_days": int(pos_g.shape[0]),
            "base_rate_pct": round(float(pos_g.shape[0] / len(sub_h) * 100), 2),
            "rwl_coverage_pct": round(float((grp["active_rwl_gauges"] > 0).mean() * 100), 1),
            "has_kseb_dams": "Yes" if grp["dam_feed_active"].max() == 1 else "No (Unregulated/Irrigation)",
            "median_3d_rain_on_hazard_mm": round(float(pos_g["rain_3d_sum"].median()), 1) if len(pos_g) else np.nan,
            "median_3d_rain_normal_mm": round(float(norm_g["rain_3d_sum"].median()), 1),
            "median_root_sm_on_hazard": round(float(pos_g["sm_28_100"].median()), 3) if len(pos_g) else np.nan,
            "median_rwl_z_on_hazard": round(float(pos_g["river_rwl_z_max"].median()), 2) if pos_g["river_rwl_z_max"].notna().any() else np.nan,
            "hazard_rate_when_rain3d_100_wet_pct": round(float(hi_cond["y_hazard_72h"].mean() * 100), 1) if len(hi_cond) >= 5 else np.nan,
            "rain3d_100_wet_days": int(len(hi_cond)),
        })
    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT_TBL, "phase2_district_patterns.csv"), index=False)

    # Scored Full Timeline
    for tcol in ["y_surge_24h", "y_surge_72h", "y_hazard_72h"]:
        clf_f, pl_f, _ = saved_models[tcol]
        raw_all = clf_f.predict_proba(df[FEATURES_FULL])[:, 1]
        logit_all = np.log(np.clip(raw_all, eps, 1 - eps) / (1 - np.clip(raw_all, eps, 1 - eps))).reshape(-1, 1)
        df[f"prob_{tcol}"] = pl_f.predict_proba(logit_all)[:, 1]
    df["eval_partition"] = np.where(df["year"] <= 2021, "Train (2018-21)", np.where(df["year"] == 2022, "Calib (2022)", "Test Out-of-Time (2023-24)"))
    df.to_parquet(os.path.join(DATA, "phase2_scored_2018_2024.parquet"), index=False)

    # Figures (300 DPI)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # Fig 1: 5-Way Ablation AP on 24h & 72h Surge
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    sub24 = df_abl[df_abl["target"] == "Next-24h River Surge (CWC Q/RWL)"].head(5).reset_index(drop=True)
    sub72 = df_abl[df_abl["target"] == "Next-72h River Surge (CWC Q/RWL)"].head(5).reset_index(drop=True)
    x = np.arange(len(sub24))
    w = 0.36
    b1 = ax.bar(x - w/2, sub24["pr_auc"], w, label="Next-24h River Surge", color="#1565C0", edgecolor="black")
    b2 = ax.bar(x + w/2, sub72["pr_auc"], w, label="Next-72h River Surge", color="#42A5F5", edgecolor="black")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Rain+Terrain", "Rain+Terrain\n+SM+Dams", "Rivers Only", "Rain+Terrain\n+Rivers", "Full Model\n(All Sources)"], fontsize=9, fontweight="bold")
    ax.set_ylabel("Average Precision (PR-AUC, 2023–2024 Test)")
    ax.set_title("5-Way Ablation: River Telemetry Drives Gain (2023–2024 Out-of-Time Test)", fontweight="bold")
    ax.set_ylim(0, 0.96)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig1_model_lift.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(9, 6.5), dpi=300)
    shap.plots.beeswarm(sv, max_display=14, show=False)
    plt.title("Key Hazard Drivers — SHAP on 2023–2024 Test Set", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig2_shap_drivers.png"), dpi=300)
    plt.close()

    prob_true, prob_pred = calibration_curve(te_h72["y_hazard_72h"].astype(int), p_h72, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(prob_pred, prob_true, "o-", color="#D32F2F", linewidth=2, label="Calibrated Model (2023–24 Test)")
    ax.set_xlabel("Predicted 72h Hazard Probability")
    ax.set_ylabel("Observed Event Frequency")
    ax.set_title("Probability Trustworthiness (2023–2024 Calibration)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig3_calibration_patterns.png"), dpi=300)
    plt.close()

    focus_dists = ["Wayanad", "Kozhikode", "Idukki", "Pathanamthitta"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=300, sharex=True)
    sub24_t = df[(df["date"] >= "2024-07-15") & (df["date"] <= "2024-08-15")].copy()
    for ax, dname in zip(axes.flat, focus_dists):
        sd = sub24_t[sub24_t["district"] == dname].sort_values("date")
        dt = pd.to_datetime(sd["date"])
        ax.plot(dt, sd["prob_y_hazard_72h"], color="#C62828", linewidth=2, label="72h Surge/Flood Risk Prob")
        ax.axhline(0.35, color="#EF6C00", linestyle="--", linewidth=1, label="Alert (0.35)")
        for x_i, sg in zip(dt, sd["is_river_surge_today"]):
            if sg == 1:
                ax.axvspan(x_i - pd.Timedelta(hours=10), x_i + pd.Timedelta(hours=10), color="#FFCDD2", alpha=0.5)
        ax2 = ax.twinx()
        ax2.bar(dt, sd["rain_1d"], width=0.6, color="#64B5F6", alpha=0.55)
        ax2.set_ylabel("Rain (mm/d)", color="#1565C0", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{dname} — July–Aug 2024 (River Surge Replay)", fontweight="bold", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    plt.suptitle("2024 Out-of-Time River Surge Replay (Red Shaded = CWC River Surge Day)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig4_july2024_wayanad_kerala.png"), dpi=300)
    plt.close()
    print("Completed 5-way ablation and saved all outputs!", flush=True)

if __name__ == "__main__":
    main()
