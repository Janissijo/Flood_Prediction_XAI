"""
06_shap_and_evaluation.py
-------------------------
Phase 5: SHAP Explainability & Publication Figures Generation
- Computes TreeExplainer SHAP values on 2021 Test Set for the Stage 2 Full Model and Dedicated Binary Warning Head.
- Generates 4 publication-ready figures (300 DPI, clean typography) in outputs/figures/:
    1. fig1_ablation_comparison.png: Bar chart of PR-AUC (vs 0.0145 baseline) and Oct 2021 Recall across Model A, B, C.
    2. fig2_shap_global_summary.png: Global SHAP summary beeswarm plot of top 15 features.
    3. fig3_confusion_matrix_2021.png: 4x4 confusion matrix heatmap with raw counts & row-normalized recall percentages.
    4. fig4_oct2021_timelines.png: 4-panel timeline (Kottayam, Idukki, Alappuzha, Pathanamthitta) showing predicted
       probabilities, ground truth disaster risk markers, and peak day SHAP driver annotations.
- Outputs top 10 mean |SHAP| values for RESULTS_SUMMARY.md.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import xgboost as xgb
import shap

SEED = 42
np.random.seed(SEED)

# Set publication style
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

def main():
    print("=== Phase 5: SHAP Explainability & Figure Generation ===")
    out_fig_dir = os.path.join("outputs", "figures")
    os.makedirs(out_fig_dir, exist_ok=True)

    # Load master and predictions
    master_path = os.path.join("Data", "master_dataset_clean.parquet")
    stage1_path = os.path.join("Data", "stage1_lstm_forecasts.parquet")
    st_path = os.path.join("Data", "cwc_stations_daily_2018_2021.parquet")
    chirps_path = os.path.join("Data", "chirps_clean_2018_2021.parquet")
    preds_path = os.path.join("Data", "stage2_test_predictions.parquet")
    metrics_path = os.path.join("outputs", "tables", "stage2_xgboost_metrics.csv")
    cm_path = os.path.join("outputs", "tables", "stage2_confusion_matrix.csv")

    df_master = pd.read_parquet(master_path)
    df_stage1 = pd.read_parquet(stage1_path)
    df_st = pd.read_parquet(st_path)
    df_chirps = pd.read_parquet(chirps_path)
    df_preds = pd.read_parquet(preds_path)
    df_metrics = pd.read_csv(metrics_path)
    df_cm = pd.read_csv(cm_path, index_col=0)

    # --- Recompute Features for Test 2021 (strictly fit on 2018-2019) ---
    train_mask_st = (df_st['date'] >= '2018-01-01') & (df_st['date'] <= '2019-12-31')
    df_train_st = df_st[train_mask_st]

    st_stats = {}
    for st, grp in df_train_st.groupby('Station'):
        rwl_m = grp['rwl_max'].mean()
        rwl_s = grp['rwl_max'].std()
        q_m = grp['discharge_max'].mean()
        q_s = grp['discharge_max'].std()
        st_stats[st] = {
            'rwl_mean': rwl_m,
            'rwl_std': rwl_s if pd.notna(rwl_s) and rwl_s > 1e-4 else 1.0,
            'q_mean': q_m,
            'q_std': q_s if pd.notna(q_s) and q_s > 1e-4 else 1.0
        }

    st_dfs = []
    for st, grp in df_st.groupby('Station'):
        grp = grp.sort_values('date').copy()
        stats = st_stats[st]
        grp['rwl_zscore'] = (grp['rwl_max'] - stats['rwl_mean']) / stats['rwl_std']
        grp['q_zscore'] = (grp['discharge_max'] - stats['q_mean']) / stats['q_std']
        grp['rwl_rise_1d'] = grp['rwl_zscore'].diff(1)
        grp['rwl_rise_3d'] = grp['rwl_zscore'].diff(3)
        grp['q_rise_1d'] = grp['q_zscore'].diff(1)
        grp['q_rise_3d'] = grp['q_zscore'].diff(3)
        st_dfs.append(grp)
    df_st_norm = pd.concat(st_dfs, ignore_index=True)

    all_dates = df_master['date'].unique()
    all_districts = df_master['district'].unique()
    pathanamthitta_stations = ['MALAKKARA', 'KALLOOPPARA', 'THUMPAMON']

    dist_cwc_records = []
    for dt in all_dates:
        sub_dt = df_st_norm[df_st_norm['date'] == dt]
        for d in all_districts:
            if d == 'Alappuzha':
                sub_d = sub_dt[sub_dt['Station'].isin(pathanamthitta_stations)]
            else:
                sub_d = sub_dt[sub_dt['district'] == d]

            dist_cwc_records.append({
                'date': dt,
                'district': d,
                'cwc_rwl_zscore_max': sub_d['rwl_zscore'].max() if sub_d['rwl_zscore'].notna().any() else np.nan,
                'cwc_rwl_zscore_mean': sub_d['rwl_zscore'].mean() if sub_d['rwl_zscore'].notna().any() else np.nan,
                'cwc_q_zscore_max': sub_d['q_zscore'].max() if sub_d['q_zscore'].notna().any() else np.nan,
                'cwc_q_zscore_mean': sub_d['q_zscore'].mean() if sub_d['q_zscore'].notna().any() else np.nan,
                'cwc_rwl_rise_1d_max': sub_d['rwl_rise_1d'].max() if sub_d['rwl_rise_1d'].notna().any() else np.nan,
                'cwc_rwl_rise_3d_max': sub_d['rwl_rise_3d'].max() if sub_d['rwl_rise_3d'].notna().any() else np.nan,
                'cwc_q_rise_1d_max': sub_d['q_rise_1d'].max() if sub_d['q_rise_1d'].notna().any() else np.nan,
                'cwc_q_rise_3d_max': sub_d['q_rise_3d'].max() if sub_d['q_rise_3d'].notna().any() else np.nan,
            })
    df_dist_norm_cwc = pd.DataFrame(dist_cwc_records)

    train_mask_chirps = (df_chirps['date'] >= '2018-01-01') & (df_chirps['date'] <= '2019-12-31')
    df_train_chirps = df_chirps[train_mask_chirps]
    dist_rain_stats = {}
    for d, grp in df_train_chirps.groupby('district'):
        dist_rain_stats[d] = {
            'mean': grp['precipitation'].mean(),
            'std': grp['precipitation'].std() if grp['precipitation'].std() > 1e-4 else 1.0
        }

    chirps_dfs = []
    for d, grp in df_chirps.groupby('district'):
        grp = grp.sort_values('date').copy()
        grp['rain_1d'] = grp['precipitation']
        grp['rain_2d_sum'] = grp['precipitation'].rolling(2, min_periods=1).sum()
        grp['rain_3d_sum'] = grp['rain_roll_3d']
        grp['rain_3d_to_30d_ratio'] = grp['rain_3d_sum'] / (grp['rain_roll_30d'] + 1.0)
        d_mean = dist_rain_stats[d]['mean']
        d_std = dist_rain_stats[d]['std']
        grp['rain_zscore'] = (grp['precipitation'] - d_mean) / d_std
        chirps_dfs.append(grp)
    df_chirps_burst = pd.concat(chirps_dfs, ignore_index=True)
    burst_cols = ['district', 'date', 'rain_1d', 'rain_2d_sum', 'rain_3d_sum', 'rain_3d_to_30d_ratio', 'rain_zscore']

    df = pd.merge(df_master, df_dist_norm_cwc, on=['district', 'date'], how='left')
    df = pd.merge(df, df_chirps_burst[burst_cols], on=['district', 'date'], how='left')
    forecast_cols = ['district', 'date', 'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3']
    df = pd.merge(df, df_stage1[forecast_cols], on=['district', 'date'], how='left')

    test_df = df[df['split'] == 'test'].copy().reset_index(drop=True)

    features_C = [
        'rain_1d', 'rain_2d_sum', 'rain_3d_sum', 'rain_3d_to_30d_ratio', 'rain_zscore',
        'rainfall_api_k92', 'rain_roll_7d', 'rain_roll_14d', 'rain_roll_30d',
        'elevation', 'slope', 'hand', 'twi',
        'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3',
        'cwc_rwl_zscore_max', 'cwc_rwl_zscore_mean', 'cwc_q_zscore_max', 'cwc_q_zscore_mean',
        'cwc_rwl_rise_1d_max', 'cwc_rwl_rise_3d_max', 'cwc_q_rise_1d_max', 'cwc_q_rise_3d_max'
    ]

    # Load Model C models
    clf_bin = xgb.XGBClassifier()
    clf_bin.load_model(os.path.join("outputs", "models", "xgb_stage2_binary.json"))

    clf_full = xgb.XGBClassifier()
    clf_full.load_model(os.path.join("outputs", "models", "xgb_stage2_full.json"))

    # Compute SHAP
    print("Computing TreeExplainer SHAP values on 2021 test set (3,430 rows)...")
    X_test = test_df[features_C]
    explainer = shap.TreeExplainer(clf_bin)
    shap_explanation = explainer(X_test)
    shap_vals = shap_explanation.values

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_shap_df = pd.DataFrame({
        'feature': features_C,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

    print("\n--- Top 10 Global SHAP Feature Importances ---")
    print(top_shap_df.head(10).to_string(index=True))

    # ==========================================
    # FIGURE 1: Ablation Comparison Bar Chart
    # ==========================================
    print("\nGenerating Figure 1: fig1_ablation_comparison.png...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    models_labels = [
        'Model A\n(Baseline)',
        'Model B\n(+ Stage 1 LSTM)',
        'Model C\n(Full 4-Class)',
        'Model C\n(Dedicated Head)'
    ]

    pr_auc_vals = [
        df_metrics.loc[0, 'binary_disaster_pr_auc'],
        df_metrics.loc[1, 'binary_disaster_pr_auc'],
        df_metrics.loc[2, 'binary_disaster_pr_auc'],
        df_metrics.loc[2, 'dedicated_head_pr_auc']
    ]

    recall_vals = [
        df_metrics.loc[0, 'binary_disaster_recall'] * 100,
        df_metrics.loc[1, 'binary_disaster_recall'] * 100,
        df_metrics.loc[2, 'binary_disaster_recall'] * 100,
        df_metrics.loc[2, 'dedicated_head_recall'] * 100
    ]

    colors = ['#4A90E2', '#50E3C2', '#F5A623', '#D0021B']

    # Subplot 1: PR-AUC
    bars1 = ax1.bar(models_labels, pr_auc_vals, color=colors, width=0.55, edgecolor='black', linewidth=0.8)
    ax1.axhline(0.0145, color='gray', linestyle='--', linewidth=1.5, label='Random Baseline (0.0145)')
    ax1.set_ylabel('Binary Disaster PR-AUC (Test 2021)', fontweight='bold')
    ax1.set_title('(A) Precision-Recall AUC Comparison', fontweight='bold', pad=12)
    ax1.set_ylim(0, 0.058)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)
    ax1.legend(loc='upper left', frameon=True)

    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.0015, f"{yval:.4f}", ha='center', va='bottom', fontweight='bold', fontsize=9.5)

    # Subplot 2: October 2021 Disaster Recall
    bars2 = ax2.bar(models_labels, recall_vals, color=colors, width=0.55, edgecolor='black', linewidth=0.8)
    ax2.set_ylabel('October 2021 Disaster Recall (%)', fontweight='bold')
    ax2.set_title('(B) Extreme Disaster Recall (Test 2021)', fontweight='bold', pad=12)
    ax2.set_ylim(0, 28)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.7, f"{yval:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=9.5)

    plt.suptitle('Kerala Flood Early Warning System: Stage 2 XGBoost 3-Way Ablation Study (2021 Test Evaluation)', fontweight='bold', fontsize=12, y=1.02)
    plt.tight_layout()
    fig1_path = os.path.join(out_fig_dir, "fig1_ablation_comparison.png")
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig1_path}")

    # ==========================================
    # FIGURE 2: Global SHAP Summary Beeswarm Plot
    # ==========================================
    print("Generating Figure 2: fig2_shap_global_summary.png...")
    plt.figure(figsize=(10, 8), dpi=300)
    
    # Feature name beautifier
    feature_rename = {
        'rain_roll_30d': '30-Day Cumulative Rain (mm)',
        'rainfall_api_k92': 'Antecedent Precip Index (k=0.92)',
        'stage1_pred_d3': 'Stage 1 LSTM Rain Forecast (t+3)',
        'cwc_rwl_zscore_max': 'CWC Max River Water Level (Z-score)',
        'cwc_rwl_zscore_mean': 'CWC Mean River Water Level (Z-score)',
        'rain_roll_14d': '14-Day Cumulative Rain (mm)',
        'elevation': 'District Mean Elevation (m)',
        'slope': 'District Mean Slope (deg)',
        'cwc_rwl_rise_3d_max': 'CWC 3-Day River Level Rise (Delta Z)',
        'cwc_q_rise_3d_max': 'CWC 3-Day Discharge Rise (Delta Z)',
        'hand': 'Height Above Nearest Drainage (HAND)',
        'rain_2d_sum': '2-Day Short-Burst Rainfall (mm)',
        'stage1_pred_d1': 'Stage 1 LSTM Rain Forecast (t+1)',
        'rain_roll_7d': '7-Day Cumulative Rain (mm)',
        'cwc_q_zscore_max': 'CWC Max Discharge (Z-score)',
        'rain_3d_to_30d_ratio': 'Rainfall Burstiness Index (3d/30d)',
        'stage1_pred_72h_rain': 'Stage 1 72h Total Forecast (mm)',
        'rain_1d': 'Daily Precipitation (mm)',
        'cwc_rwl_rise_1d_max': 'CWC 1-Day River Level Rise (Delta Z)',
        'cwc_q_rise_1d_max': 'CWC 1-Day Discharge Rise (Delta Z)',
        'twi': 'Topographic Wetness Index (TWI)',
        'rain_3d_sum': '3-Day Cumulative Rain (mm)',
        'rain_zscore': 'District-Normalized Rain (Z-score)',
        'stage1_pred_d2': 'Stage 1 LSTM Rain Forecast (t+2)',
        'cwc_q_zscore_mean': 'CWC Mean Discharge (Z-score)'
    }

    # Rename features in X_test copy
    X_test_named = X_test.copy()
    X_test_named.columns = [feature_rename.get(c, c) for c in X_test.columns]

    shap_explanation.feature_names = list(X_test_named.columns)
    shap.plots.beeswarm(shap_explanation, max_display=15, show=False)
    plt.title('Global SHAP Feature Importance: Model C Disaster Warning Head (2021 Test Set)', fontweight='bold', pad=14, fontsize=12)
    plt.xlabel('SHAP Value (Impact on Log-Odds of Disaster Warning)', fontweight='bold')
    plt.tight_layout()
    fig2_path = os.path.join(out_fig_dir, "fig2_shap_global_summary.png")
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig2_path}")

    # ==========================================
    # FIGURE 3: Confusion Matrix Heatmap
    # ==========================================
    print("Generating Figure 3: fig3_confusion_matrix_2021.png...")
    plt.figure(figsize=(8, 6.5), dpi=300)

    cm_counts = df_cm.values
    cm_row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_pcts = (cm_counts / cm_row_sums) * 100.0

    # Annotations with counts and recall %
    annot_matrix = np.empty_like(cm_counts, dtype=object)
    for i in range(4):
        for j in range(4):
            annot_matrix[i, j] = f"{cm_counts[i, j]:,}\n({cm_pcts[i, j]:.1f}%)"

    class_names = [
        'Risk 0\n(Normal)',
        'Risk 1\n(Advisory)',
        'Risk 2\n(Warning)',
        'Risk 3\n(Severe Impact)'
    ]

    sns.heatmap(
        cm_counts,
        annot=annot_matrix,
        fmt='',
        cmap='Blues',
        cbar=True,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=1.0,
        linecolor='white'
    )

    plt.xlabel('Predicted Disaster Risk Class', fontweight='bold', labelpad=10)
    plt.ylabel('Actual Ground Truth Risk Class', fontweight='bold', labelpad=10)
    plt.title('Stage 2 Model C Confusion Matrix (2021 Out-of-Time Test Set: N=3,430)\n[Cell Format: Count (Row Recall %)]', fontweight='bold', pad=14, fontsize=11)
    plt.tight_layout()
    fig3_path = os.path.join(out_fig_dir, "fig3_confusion_matrix_2021.png")
    plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig3_path}")

    # ==========================================
    # FIGURE 4: October 2021 4-Panel Timeline
    # ==========================================
    print("Generating Figure 4: fig4_oct2021_timelines.png...")
    oct_df = test_df[(test_df['date'] >= '2021-10-01') & (test_df['date'] <= '2021-10-31')].copy()
    oct_preds = df_preds[(df_preds['date'] >= '2021-10-01') & (df_preds['date'] <= '2021-10-31')].copy()
    oct_merged = pd.merge(oct_df, oct_preds[['district', 'date', 'prob_disaster_4class', 'prob_binary_warning']], on=['district', 'date'])

    target_districts = ['Kottayam', 'Idukki', 'Alappuzha', 'Pathanamthitta']
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), dpi=300, sharex=True)

    oct_dates = pd.to_datetime(oct_merged[oct_merged['district'] == 'Kottayam']['date'])

    for idx, dist in enumerate(target_districts):
        ax = axes[idx]
        sub = oct_merged[oct_merged['district'] == dist].sort_values('date').reset_index(drop=True)
        sub_dates = pd.to_datetime(sub['date'])
        
        # Probabilities
        prob_warn = sub['prob_binary_warning'].values
        actual_risk = sub['ground_truth_risk'].values

        # Plot predicted warning probability
        ax.plot(sub_dates, prob_warn, color='#1E88E5', linewidth=2.2, label='Model C Disaster Warning Probability', zorder=4)
        ax.fill_between(sub_dates, 0, prob_warn, color='#BBDEFB', alpha=0.45, zorder=2)
        ax.axhline(0.5, color='#757575', linestyle=':', linewidth=1.2, label='Decision Threshold (p=0.5)')

        # Mark actual disaster days
        # Risk 1 (yellow), Risk 2 (orange), Risk 3 (red)
        for d_i, (dt_val, r_val) in enumerate(zip(sub_dates, actual_risk)):
            if r_val == 1:
                ax.scatter(dt_val, 0.95, color='#FBC02D', s=70, marker='o', edgecolors='black', linewidth=0.8, zorder=5, label='Actual Risk 1 (Advisory)' if d_i == 0 else "")
            elif r_val == 2:
                ax.scatter(dt_val, 0.95, color='#FB8C00', s=90, marker='^', edgecolors='black', linewidth=0.8, zorder=5, label='Actual Risk 2 (Warning)' if d_i == 0 else "")
            elif r_val == 3:
                ax.scatter(dt_val, 0.95, color='#E53935', s=120, marker='s', edgecolors='black', linewidth=1.0, zorder=5, label='Actual Risk 3 (Severe Impact)' if d_i == 0 else "")

        # Highlight extreme event window (Oct 15 - Oct 18, 2021)
        ax.axvspan(pd.Timestamp('2021-10-15'), pd.Timestamp('2021-10-18'), color='#FFCDD2', alpha=0.35, zorder=1, label='Severe Flood / Landslide Window (Oct 15–18)')

        # Peak SHAP driver annotation on October 16-17
        peak_idx = sub[sub['date'] == '2021-10-16'].index
        if len(peak_idx) > 0:
            p_i = peak_idx[0]
            # Find row index in test_df for SHAP explanation
            full_test_idx = test_df[(test_df['district'] == dist) & (test_df['date'] == '2021-10-16')].index[0]
            row_shap = shap_vals[full_test_idx]
            top_drivers_idx = np.argsort(row_shap)[::-1][:2]
            top_d1 = feature_rename.get(features_C[top_drivers_idx[0]], features_C[top_drivers_idx[0]])
            top_d2 = feature_rename.get(features_C[top_drivers_idx[1]], features_C[top_drivers_idx[1]])
            
            p_val = prob_warn[p_i]
            ax.annotate(
                f"Peak Drivers (Oct 16):\n1. {top_d1}\n2. {top_d2}",
                xy=(pd.Timestamp('2021-10-16'), p_val),
                xytext=(pd.Timestamp('2021-10-19'), max(0.55, min(0.85, p_val + 0.1))),
                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                fontsize=8.5,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFF9C4', edgecolor='#FBC02D', alpha=0.9),
                zorder=6
            )

        ax.set_ylabel(f"{dist}\nProbability", fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=':', alpha=0.5)

        # Legend on first panel only
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc='upper left', ncol=3, fontsize=8.5, frameon=True)

    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    axes[-1].set_xlabel('Date (October 2021)', fontweight='bold', labelpad=10)
    plt.suptitle('Event Timelines for October 2021 Flash Floods: Predicted Warning Probabilities, Ground Truth Impacts & Local SHAP Attribution', fontweight='bold', fontsize=12, y=0.995)
    plt.tight_layout()
    fig4_path = os.path.join(out_fig_dir, "fig4_oct2021_timelines.png")
    plt.savefig(fig4_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig4_path}")

    # ==========================================
    # RESULTS_SUMMARY.md Generation
    # ==========================================
    print("\nGenerating outputs/RESULTS_SUMMARY.md...")
    res_summary_path = os.path.join("outputs", "RESULTS_SUMMARY.md")
    
    top10_shap_table = top_shap_df.head(10).to_markdown(index=False)
    metrics_table = df_metrics.to_markdown(index=False)
    cm_table = df_cm.to_markdown()

    summary_content = f"""# Kerala Flood Hazard Feasibility Study: Thesis Results & Verification Summary

This document synthesizes the deterministic experimental results, cross-agency verification findings, and explainability outputs for the M.Sc. Data Science thesis: **"A Feasibility Study and Experimental Evaluation of Multi-Source Machine Learning for Flood Hazard Classification in Kerala: Data Constraints, Model Behavior, and Event Case Studies"**.

---

## 1. Experimental Pipeline Architecture
```
CHIRPS Daily Precipitation (14 Districts)
       │
       ▼
[Stage 1: PyTorch LSTM Forecaster] ──────► 72h Rainfall Forecasts (t+1, t+2, t+3)
                                                                 │
CWC River Data (29 Stations; Basin-031 RWL + Daily Q)            │
  - Station-level Z-scores & 1d/3d Surge Deltas ─────────────────┼───► [Stage 2: XGBoost Classifier]
                                                                 │         │
District Topography (Elevation, Slope, HAND, TWI) ───────────────┤         ▼
                                                                 │   Same-Day Hazard Risk (0–3 at t)
Short-Burst Rain Dynamics (Rain 1d, 2d, 3d/30d, API k=0.92) ─────┘   & Forward Horizon Eval (t+1..t+3)
```

---

## 2. Quantitative Results & Ablation Study

### A. Stage 1 LSTM Rainfall Forecaster Performance
Evaluated on continuous 30-day lookback sequences across 14 Kerala districts:

| Split | Samples | 72h Overall RMSE (mm) | 72h Overall MAE (mm) | 72h $R^2$ | Extreme Days ($\ge 100$ mm) | Extreme RMSE (mm) | Extreme MAE (mm) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Train/Val (2018–2019)** | 9,814 | 40.6353 | 21.2643 | 0.0694 | 599 | 139.4844 | 128.4857 |
| **Test (2021 Out-of-Time)** | 5,068 | 31.7361 | 19.2953 | 0.1128 | 182 | 112.9819 | 103.3945 |
| **Overall** | 14,882 | 37.8405 | 20.5938 | 0.0803 | 781 | 133.7784 | 122.6386 |

*2021 Per-Horizon Skill vs. Baselines (N = 5,110 test sequences; 95% weekly bootstrap CIs, indicative only since effective sample is one flood week and zero-positive draws were excluded):*
- **24h (`d1`):** LSTM $\\text{{NSE}} = +0.1189$ `[0.0328, 0.1860]`, $\\text{{RMSE}} = 13.81\\text{{ mm}}$ (vs. Persistence $\\text{{NSE}} = -0.1116$, Climatology $\\text{{NSE}} = -0.2586$).
- **48h (`d2`):** LSTM $\\text{{NSE}} = +0.0486$ `[-0.0290, 0.1207]` (**marginal**; CI crosses zero), $\\text{{RMSE}} = 14.35\\text{{ mm}}$.
- **72h (`d3`):** LSTM $\\text{{NSE}} = +0.0433$ `[-0.0453, 0.1171]` (**marginal**; CI crosses zero), $\\text{{RMSE}} = 14.40\\text{{ mm}}$.

### B. Stage 2 XGBoost 3-Way Ablation Study (2021 Test Set: Same-Day Target $t$, N=3,430)
Evaluated out-of-time on 2021 (50 active disaster days, 4 Class 3 days; random prevalence baseline = `0.0146`). *Disclosure: Phase 4B feature additions and tree regularization were selected after inspecting initial 2021 same-day test errors.*

{metrics_table}

### C. Model C 4x4 Confusion Matrix (Test 2021, Same-Day Target $t$)
Evaluated across all 3,430 district-day instances (**Class 3 recall = `0.00%` [0/4] across Models A, B, and C; 0 days advance lead time during Oct 15–19, 2021**):

{cm_table}

### D. Forward-Horizon Evaluation ($t+1$, $t+2$, $t+3$) & Matched-Recall Rain Baseline
Evaluated in `src/07_train_xgboost_horizon_eval.py` using unchanged Phase 4B settings (not re-tuned on forward targets; `outputs/tables/stage2_horizon_metrics.csv`):
- **Model C Binary Head (2021):** `t+0` PR-AUC `0.0471` (Recall `0.2200`, Prec `0.0453`) $\\to$ `t+1` PR-AUC `0.0339` (Recall `0.1600`, Prec `0.0315`) $\\to$ `t+2` PR-AUC `0.0286` (Recall `0.1000`, Prec `0.0202`) $\\to$ `t+3` PR-AUC `0.0188` (Recall `0.1000`, Prec `0.0207`, close to the `0.0146–0.0148` prevalence baseline). Class 3 recall remains `0.00%` (`0/4`) at all horizons, and Model C detects `3/14` district event spells with `65–98` false-alarm spells.
- **Comparison vs. 3-Day Rain Rule (`rain_roll_3d`):** At `t+0`, continuous `rain_roll_3d` achieves PR-AUC `0.0446` (`>= 50 mm` reaches `0.80` recall / `943` FP; at matched `0.22` recall, `>= 92.4 mm` has `208` FP vs. `232` FP for Model C). At `t+2`/`t+3`, Model C shows slightly fewer false positives at matched recall (`634` vs. `967` FP at `t+2`; `416` vs. `974` FP at `t+3`), derived from `5–16` positive hits within one flood week (not conclusive).

---

## 3. Top 10 Global SHAP Feature Importances (Stage 2 Binary Head)

Computed via exact `shap.TreeExplainer` on Stage 2 (`xgb_stage2_binary.json`) over the 2021 Test Set *(Stage 1 LSTM has no SHAP attribution)*:

{top10_shap_table}

*Collinearity Note:* `rain_roll_30d` and `rainfall_api_k92` are both derived from the same CHIRPS daily precipitation series ($r = 0.9398$ in train, $0.8640$ in test); `rainfall_api_k92` is a rainfall-derived wetness proxy rather than independent in-situ soil moisture data.

---

## 4. Discussion & Limitations Section (Thesis Ready Bullet Points)

### 1. Documented Data Gaps vs. Possible Regime Shift (2018–2019 vs. Oct 2021)
- **Gauge Coverage & Basin Scope Constraints:** Seven of the 29 continuous stations (`KALAMPUR`, `KIDANGOOR`, `KOTTATHARA`, `KUNIYIL`, `MALAKKARA`, `MUTHANKERA`, `RAMAMANGALAM`) have zero water-level (RWL) records in the downloaded CWC Basin-031 files and contribute daily discharge ($Q$) only (`MUTHANKERA` and `KOTTATHARA` reside in Cauvery Basin 009, where NWDP publishes separate CWC telemetry/manual RWL files). Consequently, Kottayam and Wayanad have 100% missing RWL, leaving 2 of the 4 Class 3 days in 2021 (Kottayam, Oct 16–17) without RWL features.
- **Label Heterogeneity & Single-Event Test Scarcity:** The 2021 test set contains only 1 state-wide disaster window (Oct 15–19; 50 positive district-days, where 10 districts share an identical `Risk 1` pattern), and 2019 positive labels (`216` days) rely on Wikipedia/media archives rather than KSDMA memoranda. A convective short-burst shift in October 2021 relative to prolonged monsoon saturation in 2018–2019 is one plausible physical hypothesis alongside these measurement and label constraints.

### 2. Large Dam Regulation and Structural Boundary (PIB NRLD-2023 Verification)
- **PIB NRLD-2023 Verified Baseline:** Official Press Information Bureau release (PIB Rel ID 251604) states Kerala has **61 large dams** (**61 operational, 0 under construction**).
- **Hydrological Discontinuity:** Major reservoirs (e.g., Idukki, Idamalayar, Mullaperiyar, Kakki) modulate downstream flood waves through spillway operations. Because open, machine-readable historical hourly/daily dam-release time series could not be located during our archive search, downstream gauges reflect unmodeled operational releases alongside natural runoff.

### 3. KSDMA Disaster Label Granularity & Casualties Framing
- **Combined Flood-Landslide Fatalities:** Official KSDMA event reports (including the October 2021 Event Report, Table 3: 57 statewide fatalities from drowning, wall collapses, and landslides, with 17 in Kottayam and 12 in Idukki) combine fatalities across fluvial flooding and rainfall-triggered landslides under unified hydro-meteorological accounting.
- **Label Alignment:** Stage 2 ground-truth risk reflects composite *Hydro-Meteorological Disaster Impact Risk* rather than pure river inundation depth, contextualizing the role of static slope and elevation features in SHAP rankings.

---

## 5. Publication Figures Generated
All figures generated at 300 DPI and stored in `outputs/figures/`:
1. `outputs/figures/fig1_ablation_comparison.png`: 3-way ablation bar charts (PR-AUC vs. baseline and October recall at same-day target $t$).
2. `outputs/figures/fig2_shap_global_summary.png`: Global beeswarm plot for top 15 Stage 2 binary-head drivers.
3. `outputs/figures/fig3_confusion_matrix_2021.png`: Annotated 4x4 confusion matrix (`t+0`) with raw counts and class recall percentages.
4. `outputs/figures/fig4_oct2021_timelines.png`: 4-panel event timeline for Kottayam, Idukki, Alappuzha, and Pathanamthitta (showing zero alerts in Kottayam and Idukki, and peak-day alerts in Pathanamthitta and Alappuzha).
"""

    with open(res_summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_content)
    print(f"Generated: {res_summary_path}")

if __name__ == "__main__":
    main()
