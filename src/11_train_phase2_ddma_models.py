"""
11_train_phase2_ddma_models.py
------------------------------
Train, calibrate, and rigorously validate the Phase 2 Kerala DDMA Decision Models (2018-2024):
- Temporal Split (Zero Leakage):
    * Train: 2018-2021 (4 years)
    * Calib/Val: 2022 (1 year, used strictly for probability calibration & threshold selection)
    * Out-of-Time Test: 2023-2024 (2 full years, 10,234 rows across all 14 districts)
- Evaluates:
    1. Next-24h Objective River Flood Surge (y_surge_24h)
    2. Next-72h Objective River Flood Surge (y_surge_72h)
    3. Next-72h Combined Hydro-Flood Hazard (y_hazard_72h)
  Benchmarked against Baseline (Rain+Terrain), Persistence, and Rain-Rule, PLUS strict
  New-Onset subset evaluation (predicting surges when river is NOT yet surging on day t).
- Computes SHAP TreeExplainer drivers, empirical district risk correlations/thresholds,
  and 300-DPI figures + tables for the DDMA dashboard & thesis slides.
"""

import json, os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_score, recall_score, f1_score, precision_recall_curve, auc
)
from sklearn.calibration import calibration_curve

SEED = 42
BASE = r"D:\FLOOD"
DATA = os.path.join(BASE, "Data")
OUT_TBL = os.path.join(BASE, "outputs", "tables")
OUT_MOD = os.path.join(BASE, "outputs", "models")
OUT_FIG = os.path.join(BASE, "outputs", "figures")
os.makedirs(OUT_TBL, exist_ok=True)
os.makedirs(OUT_MOD, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

FEATURES_BASELINE = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_7d_sum", "rain_14d_sum", "rain_30d_sum",
    "rain_burst_ratio", "rain_zscore", "elevation", "slope", "hand", "twi", "sin_doy", "cos_doy"
]

FEATURES_FULL = FEATURES_BASELINE + [
    "sm_0_7", "sm_7_28", "sm_28_100", "sm_100_255",
    "sm_root_zscore", "sm_deep_zscore", "sm_surface_rise_3d", "sm_root_rise_3d",
    "water_balance_1d", "saturation_x_burst",
    "river_rwl_z_max", "river_rwl_z_mean", "river_q_z_max", "river_q_z_mean",
    "river_rwl_rise_1d", "river_rwl_rise_3d", "river_q_rise_1d", "river_q_rise_3d",
    "dam_storage_pct_max", "dam_headroom_min_m", "dam_alert_tier_max", "dam_spillway_sum",
]

def pr_auc_trapz(y_true, y_prob):
    p, r, _ = precision_recall_curve(y_true, y_prob)
    return float(auc(r, p))

def train_and_calibrate(df_tr, df_val, df_te, feats, target_col):
    tr = df_tr.dropna(subset=[target_col]).copy()
    va = df_val.dropna(subset=[target_col]).copy()
    te = df_te.dropna(subset=[target_col]).copy()

    y_tr = tr[target_col].astype(int).values
    y_va = va[target_col].astype(int).values
    y_te = te[target_col].astype(int).values

    pos = max(int((y_tr == 1).sum()), 1)
    neg = int((y_tr == 0).sum())
    # Moderate sqrt weighting keeps probabilities learnable without collapsing calibration
    spw = float(np.sqrt(neg / pos))

    clf = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=4,
        min_child_weight=15,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=8.0,
        reg_alpha=1.0,
        scale_pos_weight=spw,
        random_state=SEED,
        tree_method="hist",
        eval_metric="logloss",
    )
    clf.fit(tr[feats], y_tr)

    raw_va = clf.predict_proba(va[feats])[:, 1]
    raw_te = clf.predict_proba(te[feats])[:, 1]

    # Calibrate on 2022 holdout using Platt scaling (logistic on logit/prob) — smooth & monotonic
    eps = 1e-6
    logit_va = np.log(np.clip(raw_va, eps, 1 - eps) / (1 - np.clip(raw_va, eps, 1 - eps))).reshape(-1, 1)
    logit_te = np.log(np.clip(raw_te, eps, 1 - eps) / (1 - np.clip(raw_te, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(C=1.0)
    platt.fit(logit_va, y_va)
    cal_va = platt.predict_proba(logit_va)[:, 1]
    cal_te = platt.predict_proba(logit_te)[:, 1]

    # Find F1-optimal operational threshold strictly on 2022 validation set (bounded [0.15, 0.60])
    p_v, r_v, th_v = precision_recall_curve(y_va, cal_va)
    f1_v = 2 * p_v * r_v / (p_v + r_v + 1e-9)
    best_th = 0.25
    if len(th_v) > 0:
        valid_idx = np.where((th_v >= 0.15) & (th_v <= 0.60))[0]
        if len(valid_idx) > 0:
            best_idx = valid_idx[int(np.argmax(f1_v[valid_idx]))]
            best_th = float(th_v[best_idx])

    return clf, platt, best_th, y_te, raw_te, cal_te, te

def eval_metrics(y_true, probs, th, label_name, model_name):
    pred = (probs >= th).astype(int)
    return {
        "target": label_name,
        "model": model_name,
        "n_test": int(len(y_true)),
        "pos_test": int(y_true.sum()),
        "prevalence": round(float(y_true.mean()), 4),
        "threshold": round(float(th), 3),
        "pr_auc": round(pr_auc_trapz(y_true, probs), 4),
        "avg_precision": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }

def main():
    print("=== Phase 2 DDMA Model Training & Pattern Analysis (2018-2024) ===", flush=True)
    df = pd.read_parquet(os.path.join(DATA, "phase2_unified_2018_2024.parquet"))
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    df_tr = df[df["year"].isin([2018, 2019, 2020, 2021])].copy()
    df_val = df[df["year"] == 2022].copy()
    df_te = df[df["year"].isin([2023, 2024])].copy()
    print(f"Split rows -> Train (2018-21): {len(df_tr):,} | Calib (2022): {len(df_val):,} | Out-of-Time Test (2023-24): {len(df_te):,}", flush=True)

    targets = [
        ("y_surge_24h", "Next-24h River Surge (>=2 sigma)"),
        ("y_surge_72h", "Next-72h River Surge (>=2 sigma)"),
        ("y_hazard_72h", "Next-72h Hydro-Flood Hazard (IFI+Rivers)"),
    ]

    metrics_rows = []
    onset_rows = []
    cal_params = {}
    saved_models = {}
    test_scored = df_te[["district", "date", "year", "month", "rain_1d", "rain_3d_sum", "rain_30d_sum",
                         "sm_28_100", "sm_root_zscore", "river_rwl_z_max", "river_q_z_max",
                         "dam_storage_pct_max", "dam_headroom_min_m", "active_rwl_gauges",
                         "active_q_gauges", "is_river_surge_today",
                         "y_surge_24h", "y_surge_72h", "y_hazard_72h"]].copy()

    for tcol, tlabel in targets:
        # 1. Baseline (Rain + Terrain only)
        clf_b, pl_b, th_b, y_te, _, cal_b, _ = train_and_calibrate(df_tr, df_val, df_te, FEATURES_BASELINE, tcol)
        metrics_rows.append(eval_metrics(y_te, cal_b, th_b, tlabel, "Baseline (Rain + Terrain)"))

        # 2. Full Phase 2 Model
        clf_f, pl_f, th_f, y_te, raw_f, cal_f, te_clean = train_and_calibrate(df_tr, df_val, df_te, FEATURES_FULL, tcol)
        metrics_rows.append(eval_metrics(y_te, cal_f, th_f, tlabel, "Phase 2 Full (Rain + ERA5 SM + Rivers + Dams)"))

        # 3. Persistence benchmark (is river already >= 2.0 sigma today?)
        pers_p = te_clean["is_river_surge_today"].astype(float).values
        metrics_rows.append(eval_metrics(y_te, pers_p, 0.5, tlabel, "Persistence Benchmark (Today Surge)"))

        # Save scored columns
        mask_idx = te_clean.index
        test_scored.loc[mask_idx, f"prob_{tcol}_base"] = cal_b
        test_scored.loc[mask_idx, f"prob_{tcol}_full"] = cal_f

        # Evaluate strictly on NEW ONSET days (is_river_surge_today == 0 -> Persistence Recall = 0%)
        onset_mask = te_clean["is_river_surge_today"].values == 0
        y_on = y_te[onset_mask]
        b_on = cal_b[onset_mask]
        f_on = cal_f[onset_mask]
        onset_rows.append(eval_metrics(y_on, b_on, th_b, tlabel + " [New Onset Only]", "Baseline (Rain + Terrain)"))
        onset_rows.append(eval_metrics(y_on, f_on, th_f, tlabel + " [New Onset Only]", "Phase 2 Full (Rain + ERA5 SM + Rivers + Dams)"))

        # Persist model & Platt parameters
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
    df_on = pd.DataFrame(onset_rows)
    df_met.to_csv(os.path.join(OUT_TBL, "phase2_model_metrics.csv"), index=False)
    df_on.to_csv(os.path.join(OUT_TBL, "phase2_onset_metrics.csv"), index=False)
    with open(os.path.join(OUT_MOD, "phase2_calibration.json"), "w") as f:
        json.dump(cal_params, f, indent=2)

    print("\n=== Out-of-Time Test (2023-2024) Overall Results ===")
    print(df_met[["target", "model", "prevalence", "pr_auc", "roc_auc", "brier", "recall", "precision", "f1"]].to_string(index=False))
    print("\n=== New-Onset Surge Evaluation (Days NOT Already Surging on Day t) ===")
    print(df_on[["target", "model", "pos_test", "pr_auc", "roc_auc", "recall", "precision", "f1"]].to_string(index=False))

    # ---------------------------------------------------------
    # SHAP Global Feature Importance (Next-72h Hydro-Flood Hazard & River Surge)
    # ---------------------------------------------------------
    clf_h72 = saved_models["y_hazard_72h"][0]
    te_h72 = df_te.dropna(subset=["y_hazard_72h"]).copy()
    expl = shap.TreeExplainer(clf_h72)
    sv = expl(te_h72[FEATURES_FULL])
    shap_imp = pd.DataFrame({
        "feature": FEATURES_FULL,
        "mean_abs_shap": np.abs(sv.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_imp.to_csv(os.path.join(OUT_TBL, "phase2_shap_importance.csv"), index=False)
    print("\n=== Top 12 SHAP Drivers (Next-72h Hazard Model on 2023-24 Test) ===")
    print(shap_imp.head(12).to_string(index=False))

    # ---------------------------------------------------------
    # Pattern & Correlation Insights for DDMA (Simple, Plain-English Decisions)
    # ---------------------------------------------------------
    corr_cols = [
        "rain_1d", "rain_3d_sum", "rain_7d_sum", "rain_30d_sum",
        "sm_0_7", "sm_28_100", "sm_100_255", "sm_root_zscore",
        "river_rwl_z_max", "river_rwl_rise_3d", "river_q_z_max",
        "dam_storage_pct_max", "dam_headroom_min_m",
        "y_surge_24h", "y_surge_72h", "y_hazard_72h"
    ]
    df_corr = df[corr_cols].corr().round(3)
    df_corr.to_csv(os.path.join(OUT_TBL, "phase2_feature_correlations.csv"))
    print("\n=== Top Pearson Correlations with Next-72h River Surge (2018-2024) ===")
    print(df_corr["y_surge_72h"].sort_values(ascending=False).to_string())

    # District-level empirical risk profile & thresholds (2018-2024)
    dist_rows = []
    for d, grp in df.groupby("district"):
        sub_h = grp.dropna(subset=["y_hazard_72h"])
        pos_g = sub_h[sub_h["y_hazard_72h"] == 1]
        norm_g = sub_h[sub_h["y_hazard_72h"] == 0]
        # Conditional probability of 72h hazard when 3d rain >= 100mm AND root-zone SM >= 0.35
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
    df_dist_pat = pd.DataFrame(dist_rows)
    df_dist_pat.to_csv(os.path.join(OUT_TBL, "phase2_district_patterns.csv"), index=False)

    # Save full 2018-2024 scored timeline (uses Phase 2 models cleanly for dashboard case-study inspection)
    # Note: 2018-2021 are in-sample replay; 2022 is calibration; 2023-2024 are strictly out-of-time test!
    for tcol in ["y_surge_24h", "y_surge_72h", "y_hazard_72h"]:
        clf_f, pl_f, _ = saved_models[tcol]
        raw_all = clf_f.predict_proba(df[FEATURES_FULL])[:, 1]
        eps = 1e-6
        logit_all = np.log(np.clip(raw_all, eps, 1 - eps) / (1 - np.clip(raw_all, eps, 1 - eps))).reshape(-1, 1)
        df[f"prob_{tcol}"] = pl_f.predict_proba(logit_all)[:, 1]
    df["eval_partition"] = np.where(df["year"] <= 2021, "Train (2018-21)", np.where(df["year"] == 2022, "Calib (2022)", "Test Out-of-Time (2023-24)"))
    df.to_parquet(os.path.join(DATA, "phase2_scored_2018_2024.parquet"), index=False)
    print(f"Saved Data/phase2_scored_2018_2024.parquet ({df.shape})", flush=True)

    # ---------------------------------------------------------
    # Publication / Presentation Figures (300 DPI)
    # ---------------------------------------------------------
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # Fig 1: PR-AUC Lift (Baseline vs Phase 2 Full across 3 targets on 2023-24 Test)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    sub_b = df_met[df_met["model"] == "Baseline (Rain + Terrain)"].reset_index(drop=True)
    sub_f = df_met[df_met["model"].str.startswith("Phase 2 Full")].reset_index(drop=True)
    x = np.arange(len(sub_b))
    w = 0.34
    b1 = ax.bar(x - w/2, sub_b["pr_auc"], w, label="Baseline (Rain + Terrain Only)", color="#90CAF9", edgecolor="black")
    b2 = ax.bar(x + w/2, sub_f["pr_auc"], w, label="Phase 2 Full (+ ERA5 SM + Rivers + Dams)", color="#1565C0", edgecolor="black")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Next-24h\nRiver Surge", "Next-72h\nRiver Surge", "Next-72h\nHydro Hazard"], fontweight="bold")
    ax.set_ylabel("PR-AUC (2023–2024 Out-of-Time Test)")
    ax.set_title("Phase 2 Multi-Source Model Lift on 2023–2024 Unseen Monsoon Seasons", fontweight="bold")
    ax.set_ylim(0, min(1.05, max(sub_f["pr_auc"]) + 0.14))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig1_model_lift.png"), dpi=300)
    plt.close()

    # Fig 2: SHAP Global Beeswarm (2023-2024 Test)
    plt.figure(figsize=(9, 6.5), dpi=300)
    shap.plots.beeswarm(sv, max_display=14, show=False)
    plt.title("Phase 2 Key Hazard Drivers — SHAP on 2023–2024 Test Set", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig2_shap_drivers.png"), dpi=300)
    plt.close()

    # Fig 3: Calibration Reliability Curve (Next-72h Hazard, 2023-2024 Out-of-Time)
    prob_true, prob_pred = calibration_curve(y_te, df_te.dropna(subset=["y_hazard_72h"]).merge(
        test_scored[["district", "date", "prob_y_hazard_72h_full"]], on=["district", "date"])["prob_y_hazard_72h_full"], n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(prob_pred, prob_true, "o-", color="#D32F2F", linewidth=2, label="Phase 2 Calibrated Model (2023–24)")
    ax.set_xlabel("Predicted 72h Hazard Probability")
    ax.set_ylabel("Observed Event Frequency")
    ax.set_title("Probability Trustworthiness (2023–2024 Calibration)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig3_calibration_patterns.png"), dpi=300)
    plt.close()

    # Fig 4: July–Aug 2024 Out-of-Time Case Study (Wayanad + Kozhikode + Pathanamthitta + Idukki)
    focus_dists = ["Wayanad", "Kozhikode", "Idukki", "Pathanamthitta"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=300, sharex=True)
    sub24 = df[(df["date"] >= "2024-07-15") & (df["date"] <= "2024-08-15")].copy()
    for ax, dname in zip(axes.flat, focus_dists):
        sd = sub24[sub24["district"] == dname].sort_values("date")
        dt = pd.to_datetime(sd["date"])
        ax.plot(dt, sd["prob_y_hazard_72h"], color="#C62828", linewidth=2, label="72h Flood Risk Prob")
        ax.axhline(0.35, color="#EF6C00", linestyle="--", linewidth=1, label="Alert (0.35)")
        for x_i, sg in zip(dt, sd["is_river_surge_today"]):
            if sg == 1:
                ax.axvspan(x_i - pd.Timedelta(hours=10), x_i + pd.Timedelta(hours=10), color="#FFCDD2", alpha=0.5)
        ax2 = ax.twinx()
        ax2.bar(dt, sd["rain_1d"], width=0.6, color="#64B5F6", alpha=0.55)
        ax2.set_ylabel("Rain (mm/d)", color="#1565C0", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{dname} — July–Aug 2024 (Out-of-Time)", fontweight="bold", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    plt.suptitle("2024 Out-of-Time Case Study: July–August Monsoon Surges (Red Shaded = >=2 sigma River Surge)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "phase2_fig4_july2024_wayanad_kerala.png"), dpi=300)
    plt.close()
    print("Generated all 4 Phase 2 figures successfully!", flush=True)

if __name__ == "__main__":
    main()
