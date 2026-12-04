"""
07_train_xgboost_horizon_eval.py
--------------------------------
Advance-Horizon Evaluation (t+1, t+2, t+3) using Unchanged Phase 4B Settings:
- Uses the exact same features, station-level CWC normalizations (fit on 2018-2019),
  short-burst rainfall features, square-root sample weights, and XGBoost hyperparameters
  as src/05_train_xgboost_stage2.py (Phase 4B).
- DISCLOSURE: Phase 4B feature additions and tree regularization hyperparameters were
  originally selected after inspecting 2021 same-day test errors; here they are held
  fixed without any further tuning to evaluate true forward targets at t+1 (24h),
  t+2 (48h), and t+3 (72h) using strictly day-t inputs.
- Target alignment: Within each (district, year) contiguous May-Dec block, day-t
  features predict ground_truth_risk at date t+h (no cross-year shifting).
- Leaves all existing Phase 4B models, metrics tables, and predictions untouched.
- Saves:
    * outputs/tables/stage2_horizon_metrics.csv
    * Data/stage2_horizon_predictions.parquet (includes continuous probabilities for Models A, B, and C)
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    f1_score, precision_score, recall_score, precision_recall_curve, auc,
    average_precision_score
)

SEED = 42


def build_feature_table():
    """Replicate exact unchanged Phase 4B feature engineering from 05_train_xgboost_stage2.py."""
    master_path = os.path.join("Data", "master_dataset_clean.parquet")
    stage1_path = os.path.join("Data", "stage1_lstm_forecasts.parquet")
    st_path = os.path.join("Data", "cwc_stations_daily_2018_2021.parquet")
    chirps_path = os.path.join("Data", "chirps_clean_2018_2021.parquet")

    df_master = pd.read_parquet(master_path)
    df_stage1 = pd.read_parquet(stage1_path)
    df_st = pd.read_parquet(st_path)
    df_chirps = pd.read_parquet(chirps_path)

    # 1. Station-level CWC river normalization (fit strictly on 2018-2019)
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

    # 2. Short-burst meteorological features (fit strictly on 2018-2019)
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

    # 3. Merge all day-t features
    df = pd.merge(df_master, df_dist_norm_cwc, on=['district', 'date'], how='left')
    df = pd.merge(df, df_chirps_burst[burst_cols], on=['district', 'date'], how='left')
    forecast_cols = ['district', 'date', 'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3']
    df = pd.merge(df, df_stage1[forecast_cols], on=['district', 'date'], how='left')

    df = df.sort_values(['district', 'year', 'date']).reset_index(drop=True)
    return df


def main():
    print("=== Stage 2 Advance-Horizon Evaluation (t+1, t+2, t+3) — Unchanged Phase 4B Settings ===")
    df_base = build_feature_table()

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

    models_config = {
        'A': ('Model A (Baseline: Rain + Terrain)', features_A),
        'B': ('Model B (+ Stage 1 LSTM Forecasts)', features_B),
        'C': ('Model C (Full Model: Rain + LSTM + CWC Rivers)', features_C),
    }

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

    metrics_records = []
    pred_frames = []

    for h in [1, 2, 3]:
        horizon_label = f"t+{h}"
        df_h = df_base.copy()
        df_h['target_risk'] = df_h.groupby(['district', 'year'])['ground_truth_risk'].shift(-h)
        df_h['target_date'] = df_h.groupby(['district', 'year'])['date'].shift(-h)
        df_h = df_h.dropna(subset=['target_risk']).copy()
        df_h['target_risk'] = df_h['target_risk'].astype(int)

        train_df = df_h[df_h['split'] == 'train'].copy().reset_index(drop=True)
        test_df = df_h[df_h['split'] == 'test'].copy().reset_index(drop=True)

        y_train = train_df['target_risk'].values
        y_test = test_df['target_risk'].values
        y_train_bin = (y_train >= 1).astype(int)
        y_test_bin = (y_test >= 1).astype(int)

        raw_weights = compute_sample_weight('balanced', y_train)
        sqrt_weights = np.sqrt(raw_weights)
        scale_pos = np.sqrt((y_train_bin == 0).sum() / (y_train_bin == 1).sum())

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

        print(f"\n--- Horizon {horizon_label} (Train={len(train_df)}, Test={len(test_df)}, Test Pos={y_test_bin.sum()}) ---")
        out_df = test_df[['date', 'target_date', 'district', 'target_risk']].copy()
        out_df.rename(columns={'target_risk': 'ground_truth_risk'}, inplace=True)
        out_df.insert(0, 'horizon', horizon_label)

        for key, (model_name, feats) in models_config.items():
            clf_4 = xgb.XGBClassifier(**xgb_params_4class)
            clf_4.fit(train_df[feats], y_train, sample_weight=sqrt_weights)
            preds_4 = clf_4.predict(test_df[feats])
            probs_4 = clf_4.predict_proba(test_df[feats])

            clf_bin = xgb.XGBClassifier(**xgb_params_binary)
            clf_bin.fit(train_df[feats], y_train_bin)
            preds_bin = clf_bin.predict(test_df[feats])
            probs_bin = clf_bin.predict_proba(test_df[feats])[:, 1]

            # Save ALL probabilities & discrete predictions for every model
            out_df[f'pred_risk_{key}'] = preds_4
            out_df[f'prob_risk_0_{key}'] = probs_4[:, 0]
            out_df[f'prob_risk_1_{key}'] = probs_4[:, 1]
            out_df[f'prob_risk_2_{key}'] = probs_4[:, 2]
            out_df[f'prob_risk_3_{key}'] = probs_4[:, 3]
            prob_dis_4 = 1.0 - probs_4[:, 0]
            out_df[f'prob_disaster_4class_{key}'] = prob_dis_4
            out_df[f'pred_binary_warning_{key}'] = preds_bin
            out_df[f'prob_binary_warning_{key}'] = probs_bin

            macro_f1 = f1_score(y_test, preds_4, average='macro', zero_division=0)
            weighted_f1 = f1_score(y_test, preds_4, average='weighted', zero_division=0)
            rec_per_class = recall_score(y_test, preds_4, average=None, labels=[0, 1, 2, 3], zero_division=0)

            preds_4_bin = (preds_4 >= 1).astype(int)
            bin_p = precision_score(y_test_bin, preds_4_bin, zero_division=0)
            bin_r = recall_score(y_test_bin, preds_4_bin, zero_division=0)
            bin_f1 = f1_score(y_test_bin, preds_4_bin, zero_division=0)
            prec_c4, rec_c4, _ = precision_recall_curve(y_test_bin, prob_dis_4)
            pr_auc_4 = auc(rec_c4, prec_c4)
            ap_4 = average_precision_score(y_test_bin, prob_dis_4)

            head_p = precision_score(y_test_bin, preds_bin, zero_division=0)
            head_r = recall_score(y_test_bin, preds_bin, zero_division=0)
            head_f1 = f1_score(y_test_bin, preds_bin, zero_division=0)
            prec_cb, rec_cb, _ = precision_recall_curve(y_test_bin, probs_bin)
            pr_auc_head = auc(rec_cb, prec_cb)
            ap_head = average_precision_score(y_test_bin, probs_bin)

            metrics_records.append({
                'horizon': horizon_label,
                'model': model_name,
                'num_features': len(feats),
                'test_rows': len(test_df),
                'test_pos_days': int(y_test_bin.sum()),
                'macro_f1': round(float(macro_f1), 4),
                'weighted_f1': round(float(weighted_f1), 4),
                'risk0_recall': round(float(rec_per_class[0]), 4),
                'risk1_recall': round(float(rec_per_class[1]), 4),
                'risk2_recall': round(float(rec_per_class[2]), 4),
                'risk3_recall': round(float(rec_per_class[3]), 4),
                'binary_disaster_precision': round(float(bin_p), 4),
                'binary_disaster_recall': round(float(bin_r), 4),
                'binary_disaster_f1': round(float(bin_f1), 4),
                'binary_disaster_pr_auc': round(float(pr_auc_4), 4),
                'binary_disaster_ap': round(float(ap_4), 4),
                'dedicated_head_recall': round(float(head_r), 4),
                'dedicated_head_precision': round(float(head_p), 4),
                'dedicated_head_f1': round(float(head_f1), 4),
                'dedicated_head_pr_auc': round(float(pr_auc_head), 4),
                'dedicated_head_ap': round(float(ap_head), 4),
            })

            print(
                f"  {model_name}: 4C-Rec={bin_r:.4f} (Prec={bin_p:.4f}, PR-AUC={pr_auc_4:.4f}) | "
                f"Head-Rec={head_r:.4f} (Prec={head_p:.4f}, PR-AUC={pr_auc_head:.4f}) | R3-Rec={rec_per_class[3]:.4f}"
            )

        pred_frames.append(out_df)

    df_metrics = pd.DataFrame(metrics_records)
    out_csv = os.path.join("outputs", "tables", "stage2_horizon_metrics.csv")
    df_metrics.to_csv(out_csv, index=False)

    df_preds_all = pd.concat(pred_frames, ignore_index=True)
    out_parquet = os.path.join("Data", "stage2_horizon_predictions.parquet")
    df_preds_all.to_parquet(out_parquet, index=False)

    print(f"\nSaved horizon metrics to {out_csv}")
    print(f"Saved horizon predictions (all models + probabilities) to {out_parquet} (Shape: {df_preds_all.shape})")


if __name__ == "__main__":
    main()
