"""
05_train_xgboost_stage2.py
--------------------------
Phase 4B: Stage 2 XGBoost Multi-Class Risk Classifier & 3-Way Ablation Study
(Diagnostic & Feature Normalization Fix):
- Normalizes station-level CWC river water levels and discharge into z-scores and 1d/3d rise deltas
  (fit strictly on 2018-2019 baseline) before district aggregation to eliminate datum dependency.
- Adds short-burst meteorological features to detect rapid convective flood events (e.g. October 2021):
  rain_1d, rain_2d_sum, rain_3d_sum, rain_3d_to_30d_ratio (burstiness index), and district-normalized rain_zscore.
- Replaces raw balanced weights with softer square-root balanced weights (np.sqrt(balanced_weights)).
- Constrains tree complexity (max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0).
- Trains both a 4-class multi-risk model and a dedicated binary disaster warning head (scale_pos_weight).
- Strict Zero-Leakage: All baselines and scalers fit on 2018-2019 train set; evaluated on 2021 Test set.
- Saves comparison metrics to outputs/tables/stage2_xgboost_metrics.csv, Model C confusion matrix to
  outputs/tables/stage2_confusion_matrix.csv, models to outputs/models/, and 2021 predictions to Data/stage2_test_predictions.parquet.
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    f1_score, precision_score, recall_score, precision_recall_curve, auc, 
    confusion_matrix, classification_report
)

SEED = 42

def main():
    print("=== Stage 2 XGBoost (Phase 4B: Feature Normalization & Regularization) ===")

    # --- 1. Load Data ---
    master_path = os.path.join("Data", "master_dataset_clean.parquet")
    stage1_path = os.path.join("Data", "stage1_lstm_forecasts.parquet")
    st_path = os.path.join("Data", "cwc_stations_daily_2018_2021.parquet")
    chirps_path = os.path.join("Data", "chirps_clean_2018_2021.parquet")

    df_master = pd.read_parquet(master_path)
    df_stage1 = pd.read_parquet(stage1_path)
    df_st = pd.read_parquet(st_path)
    df_chirps = pd.read_parquet(chirps_path)

    # --- 2. Station-Level CWC River Normalization (Zero-Leakage: fit strictly on 2018-2019) ---
    print("\nComputing station-level CWC river z-scores and rise deltas (fit on 2018-2019)...")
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

    # Aggregate station z-scores and rise deltas to district level
    dist_cwc_records = []
    all_dates = df_master['date'].unique()
    all_districts = df_master['district'].unique()
    pathanamthitta_stations = ['MALAKKARA', 'KALLOOPPARA', 'THUMPAMON']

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

    # --- 3. Short-Burst Meteorological Features (fit strictly on 2018-2019) ---
    print("Computing short-burst rainfall features & burstiness indices...")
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

    # --- 4. Merge All Features ---
    df = pd.merge(df_master, df_dist_norm_cwc, on=['district', 'date'], how='left')
    df = pd.merge(df, df_chirps_burst[burst_cols], on=['district', 'date'], how='left')

    forecast_cols = ['district', 'date', 'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3']
    df = pd.merge(df, df_stage1[forecast_cols], on=['district', 'date'], how='left')

    # Split verification
    train_df = df[df['split'] == 'train'].copy().reset_index(drop=True)
    test_df = df[df['split'] == 'test'].copy().reset_index(drop=True)

    print("\n--- Zero-Leakage Split Verification ---")
    print(f"Train (2018-2019): {len(train_df):,} rows (Expected: 6,860)")
    print(f"Test  (2021):      {len(test_df):,} rows (Expected: 3,430)")
    assert len(train_df) == 6860
    assert len(test_df) == 3430

    y_train = train_df['ground_truth_risk'].values
    y_test = test_df['ground_truth_risk'].values
    y_test_bin = (y_test >= 1).astype(int)

    # Square-root balanced weights
    raw_weights = compute_sample_weight('balanced', y_train)
    sqrt_weights = np.sqrt(raw_weights)

    # --- 5. Feature Sets for 3-Way Ablation ---
    features_A = [
        'rain_1d', 'rain_2d_sum', 'rain_3d_sum', 'rain_3d_to_30d_ratio', 'rain_zscore',
        'rainfall_api_k92', 'rain_roll_7d', 'rain_roll_14d', 'rain_roll_30d',
        'elevation', 'slope', 'hand', 'twi'
    ]

    features_B = features_A + [
        'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3'
    ]

    features_C = features_B + [
        'cwc_rwl_zscore_max', 'cwc_rwl_zscore_mean', 'cwc_q_zscore_max', 'cwc_q_zscore_mean',
        'cwc_rwl_rise_1d_max', 'cwc_rwl_rise_3d_max', 'cwc_q_rise_1d_max', 'cwc_q_rise_3d_max'
    ]

    print(f"\nAblation Configurations:")
    print(f"  Model A (Baseline):          {len(features_A)} features")
    print(f"  Model B (+ Stage 1 LSTM):    {len(features_B)} features")
    print(f"  Model C (Full Model):        {len(features_C)} features")

    xgb_params_4class = {
        'n_estimators': 150,
        'max_depth': 4,
        'min_child_weight': 10,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_lambda': 5.0,
        'random_state': SEED,
        'tree_method': 'hist',
        'objective': 'multi:softprob',
        'num_class': 4,
        'eval_metric': 'mlogloss'
    }

    # Binary head parameters
    y_train_bin = (y_train >= 1).astype(int)
    neg_count = (y_train_bin == 0).sum()
    pos_count = (y_train_bin == 1).sum()
    scale_pos = np.sqrt(neg_count / pos_count)

    xgb_params_binary = {
        'n_estimators': 150,
        'max_depth': 4,
        'min_child_weight': 10,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_lambda': 5.0,
        'random_state': SEED,
        'tree_method': 'hist',
        'scale_pos_weight': scale_pos,
        'eval_metric': 'logloss'
    }

    models_config = {
        'Model A (Baseline: Rain + Terrain)': features_A,
        'Model B (+ Stage 1 LSTM Forecasts)': features_B,
        'Model C (Full Model: Rain + LSTM + CWC Rivers)': features_C
    }

    metrics_records = []
    trained_4class_models = {}
    trained_binary_models = {}
    test_preds_4class = {}
    test_probs_4class = {}
    test_preds_binary = {}
    test_probs_binary = {}

    print("\n--- Training & Evaluating 4-Class and Binary Models on 2021 Test Set ---")
    for model_name, feats in models_config.items():
        print(f"\nTraining {model_name}...")
        # 4-class training
        clf_4 = xgb.XGBClassifier(**xgb_params_4class)
        clf_4.fit(train_df[feats], y_train, sample_weight=sqrt_weights)
        trained_4class_models[model_name] = clf_4

        preds_4 = clf_4.predict(test_df[feats])
        probs_4 = clf_4.predict_proba(test_df[feats])
        test_preds_4class[model_name] = preds_4
        test_probs_4class[model_name] = probs_4

        # Binary warning head training
        clf_bin = xgb.XGBClassifier(**xgb_params_binary)
        clf_bin.fit(train_df[feats], y_train_bin)
        trained_binary_models[model_name] = clf_bin

        preds_bin = clf_bin.predict(test_df[feats])
        probs_bin = clf_bin.predict_proba(test_df[feats])[:, 1]
        test_preds_binary[model_name] = preds_bin
        test_probs_binary[model_name] = probs_bin

        # 4-class metrics
        macro_f1 = f1_score(y_test, preds_4, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_test, preds_4, average='weighted', zero_division=0)
        f1_per_class = f1_score(y_test, preds_4, average=None, labels=[0, 1, 2, 3], zero_division=0)
        rec_per_class = recall_score(y_test, preds_4, average=None, labels=[0, 1, 2, 3], zero_division=0)

        # 4-class derived binary disaster metrics (Risk 0 vs Risk >= 1)
        preds_4_bin = (preds_4 >= 1).astype(int)
        bin_p = precision_score(y_test_bin, preds_4_bin, zero_division=0)
        bin_r = recall_score(y_test_bin, preds_4_bin, zero_division=0)
        bin_f1 = f1_score(y_test_bin, preds_4_bin, zero_division=0)
        prob_disaster_4 = 1.0 - probs_4[:, 0]
        prec_c4, rec_c4, _ = precision_recall_curve(y_test_bin, prob_disaster_4)
        pr_auc_4 = auc(rec_c4, prec_c4)

        # Dedicated binary head metrics
        head_p = precision_score(y_test_bin, preds_bin, zero_division=0)
        head_r = recall_score(y_test_bin, preds_bin, zero_division=0)
        head_f1 = f1_score(y_test_bin, preds_bin, zero_division=0)
        prec_cb, rec_cb, _ = precision_recall_curve(y_test_bin, probs_bin)
        pr_auc_head = auc(rec_cb, prec_cb)

        metrics_records.append({
            'model': model_name,
            'num_features': len(feats),
            'macro_f1': round(float(macro_f1), 4),
            'weighted_f1': round(float(weighted_f1), 4),
            'risk0_f1': round(float(f1_per_class[0]), 4),
            'risk1_f1': round(float(f1_per_class[1]), 4),
            'risk2_f1': round(float(f1_per_class[2]), 4),
            'risk3_f1': round(float(f1_per_class[3]), 4),
            'risk0_recall': round(float(rec_per_class[0]), 4),
            'risk1_recall': round(float(rec_per_class[1]), 4),
            'risk2_recall': round(float(rec_per_class[2]), 4),
            'risk3_recall': round(float(rec_per_class[3]), 4),
            'binary_disaster_precision': round(float(bin_p), 4),
            'binary_disaster_recall': round(float(bin_r), 4),
            'binary_disaster_f1': round(float(bin_f1), 4),
            'binary_disaster_pr_auc': round(float(pr_auc_4), 4),
            'dedicated_head_recall': round(float(head_r), 4),
            'dedicated_head_precision': round(float(head_p), 4),
            'dedicated_head_f1': round(float(head_f1), 4),
            'dedicated_head_pr_auc': round(float(pr_auc_head), 4)
        })

        print(f"  4-Class Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}")
        print(f"  Disaster Detection (4-Class): Prec={bin_p:.4f}, Rec={bin_r:.4f}, F1={bin_f1:.4f}, PR-AUC={pr_auc_4:.4f}")
        print(f"  Dedicated Binary Warning Head: Prec={head_p:.4f}, Rec={head_r:.4f}, F1={head_f1:.4f}, PR-AUC={pr_auc_head:.4f}")

    # Save metrics
    df_metrics = pd.DataFrame(metrics_records)
    out_metrics_path = os.path.join("outputs", "tables", "stage2_xgboost_metrics.csv")
    df_metrics.to_csv(out_metrics_path, index=False)
    print(f"\nSaved Phase 4B metrics to {out_metrics_path}")

    # --- 6. Confusion Matrix for Model C ---
    full_model_name = 'Model C (Full Model: Rain + LSTM + CWC Rivers)'
    full_preds_4 = test_preds_4class[full_model_name]
    cm_full = confusion_matrix(y_test, full_preds_4, labels=[0, 1, 2, 3])

    df_cm = pd.DataFrame(
        cm_full,
        index=['Actual_Risk_0', 'Actual_Risk_1', 'Actual_Risk_2', 'Actual_Risk_3'],
        columns=['Pred_Risk_0', 'Pred_Risk_1', 'Pred_Risk_2', 'Pred_Risk_3']
    )
    out_cm_path = os.path.join("outputs", "tables", "stage2_confusion_matrix.csv")
    df_cm.to_csv(out_cm_path)
    print(f"\nSaved Model C confusion matrix to {out_cm_path}")
    print("\nModel C 4x4 Confusion Matrix (Test 2021):")
    print(df_cm)

    # --- 7. Save Models & Predictions ---
    out_model_json = os.path.join("outputs", "models", "xgb_stage2_full.json")
    trained_4class_models[full_model_name].save_model(out_model_json)
    
    out_bin_json = os.path.join("outputs", "models", "xgb_stage2_binary.json")
    trained_binary_models[full_model_name].save_model(out_bin_json)
    print(f"Saved full models to {out_model_json} and {out_bin_json}")

    # Save 2021 test predictions with probabilities
    test_out_df = test_df[['date', 'district', 'ground_truth_risk']].copy()
    test_out_df['pred_risk_A'] = test_preds_4class['Model A (Baseline: Rain + Terrain)']
    test_out_df['pred_risk_B'] = test_preds_4class['Model B (+ Stage 1 LSTM Forecasts)']
    test_out_df['pred_risk_C'] = full_preds_4
    
    full_probs_4 = test_probs_4class[full_model_name]
    test_out_df['prob_risk_0'] = full_probs_4[:, 0]
    test_out_df['prob_risk_1'] = full_probs_4[:, 1]
    test_out_df['prob_risk_2'] = full_probs_4[:, 2]
    test_out_df['prob_risk_3'] = full_probs_4[:, 3]
    test_out_df['prob_disaster_4class'] = 1.0 - full_probs_4[:, 0]
    
    test_out_df['pred_binary_warning'] = test_preds_binary[full_model_name]
    test_out_df['prob_binary_warning'] = test_probs_binary[full_model_name]

    out_preds_parquet = os.path.join("Data", "stage2_test_predictions.parquet")
    test_out_df.to_parquet(out_preds_parquet, index=False)
    print(f"Saved 2021 test predictions to {out_preds_parquet} (Shape: {test_out_df.shape})")

    # --- 8. Monthly Error Diagnostics for Model C ---
    print("\n--- Model C 2021 Monthly Error Diagnostic ---")
    test_eval = test_out_df.copy()
    test_eval['month'] = pd.to_datetime(test_eval['date']).dt.strftime('%Y-%m')
    test_eval['actual_disaster'] = (test_eval['ground_truth_risk'] >= 1).astype(int)
    test_eval['pred_disaster_4class'] = (test_eval['pred_risk_C'] >= 1).astype(int)
    test_eval['is_tp'] = (test_eval['pred_disaster_4class'] == 1) & (test_eval['actual_disaster'] == 1)
    test_eval['is_fp'] = (test_eval['pred_disaster_4class'] == 1) & (test_eval['actual_disaster'] == 0)
    test_eval['is_fn'] = (test_eval['pred_disaster_4class'] == 0) & (test_eval['actual_disaster'] == 1)

    monthly_summary = test_eval.groupby('month').agg(
        total_days=('date', 'count'),
        actual_disasters=('actual_disaster', 'sum'),
        pred_disasters=('pred_disaster_4class', 'sum'),
        true_positives=('is_tp', 'sum'),
        false_positives=('is_fp', 'sum'),
        false_negatives=('is_fn', 'sum')
    ).reset_index()

    monthly_summary['recall'] = np.where(monthly_summary['actual_disasters'] > 0, 
                                         monthly_summary['true_positives'] / monthly_summary['actual_disasters'], np.nan)
    monthly_summary['precision'] = np.where(monthly_summary['pred_disasters'] > 0, 
                                           monthly_summary['true_positives'] / monthly_summary['pred_disasters'], np.nan)

    out_diag_csv = os.path.join("outputs", "tables", "stage2_monthly_diagnostic.csv")
    monthly_summary.to_csv(out_diag_csv, index=False)
    print(monthly_summary.to_string(index=False))

    print("\n--- Summary Table ---")
    print(df_metrics[['model', 'num_features', 'macro_f1', 'weighted_f1', 'binary_disaster_f1', 'binary_disaster_pr_auc', 'dedicated_head_recall', 'dedicated_head_pr_auc']].to_string())

if __name__ == "__main__":
    main()
