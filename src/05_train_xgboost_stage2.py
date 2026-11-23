"""
05_train_xgboost_stage2.py
--------------------------
Stage 2 XGBoost Multi-Class Disaster Impact Risk Classifier & 3-Way Ablation Study:
- Target: ground_truth_risk (classes 0, 1, 2, 3).
- Zero-Leakage: Trained strictly on 2018-2019 (6,860 rows); evaluated strictly on 2021 Test set (3,430 rows).
- Class Imbalance: compute_sample_weight('balanced', y_train). No SMOTE. Native NaN handling for CWC river telemetry.
- 3-Way Ablation Study:
    * Model A (Baseline): CHIRPS rainfall + API (k=0.92) + rolling sums + static terrain
    * Model B (+ Stage 1 LSTM): Model A + Stage 1 LSTM 72h rainfall forecast features
    * Model C (Full Model): Model B + CWC river water level & discharge features + 1d lags & surge
- Computes 4-class Macro-F1, Weighted-F1, per-class Precision/Recall/F1, and Binary Disaster PR-AUC.
- Saves comparison metrics to outputs/tables/stage2_xgboost_metrics.csv, Model C confusion matrix to
  outputs/tables/stage2_confusion_matrix.csv, Full Model to outputs/models/xgb_stage2_full.json,
  and 2021 test predictions to Data/stage2_test_predictions.parquet.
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
    print("=== Stage 2 XGBoost Multi-Class Risk Classifier & Ablation Study ===")
    
    # --- 1. Load Datasets & Merge ---
    master_path = os.path.join("Data", "master_dataset_clean.parquet")
    stage1_path = os.path.join("Data", "stage1_lstm_forecasts.parquet")
    print(f"Loading master dataset from {master_path}...")
    df_master = pd.read_parquet(master_path)
    print(f"Loading Stage 1 forecasts from {stage1_path}...")
    df_stage1 = pd.read_parquet(stage1_path)

    # Merge on (district, date)
    forecast_cols = ['district', 'date', 'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3']
    df = pd.merge(df_master, df_stage1[forecast_cols], on=['district', 'date'], how='left')

    # Add hydrological lag and surge features per district
    df = df.sort_values(['district', 'date']).reset_index(drop=True)
    df['cwc_rwl_max_lag1'] = df.groupby('district')['cwc_rwl_max'].shift(1)
    df['cwc_discharge_max_lag1'] = df.groupby('district')['cwc_discharge_max'].shift(1)
    df['cwc_rwl_surge_1d'] = df['cwc_rwl_max'] - df['cwc_rwl_max_lag1']
    df['cwc_q_surge_1d'] = df['cwc_discharge_max'] - df['cwc_discharge_max_lag1']

    # --- 2. Zero-Leakage Split Verification ---
    train_df = df[df['split'] == 'train'].copy().reset_index(drop=True)
    test_df = df[df['split'] == 'test'].copy().reset_index(drop=True)

    print("\n--- Zero-Leakage Split Verification ---")
    print(f"Train (2018-2019): {len(train_df):,} rows (Expected: 6,860)")
    print(f"Test  (2021):      {len(test_df):,} rows (Expected: 3,430)")
    assert len(train_df) == 6860, f"Expected 6,860 train rows, got {len(train_df)}"
    assert len(test_df) == 3430, f"Expected 3,430 test rows, got {len(test_df)}"

    y_train = train_df['ground_truth_risk'].values
    y_test = test_df['ground_truth_risk'].values

    # Check class distributions
    print("\nTrain Risk Distribution (2018-2019):")
    print(pd.Series(y_train).value_counts().sort_index())
    print("\nTest Risk Distribution (2021):")
    print(pd.Series(y_test).value_counts().sort_index())

    # Compute balanced sample weights on training data only (No SMOTE)
    sample_weights_train = compute_sample_weight('balanced', y_train)

    # --- 3. Define Feature Sets for 3-Way Ablation ---
    features_A = [
        'precipitation', 'rainfall_api_k92', 'rain_roll_3d', 'rain_roll_7d', 'rain_roll_14d', 'rain_roll_30d',
        'elevation', 'slope', 'hand', 'twi'
    ]

    features_B = features_A + [
        'stage1_pred_72h_rain', 'stage1_pred_d1', 'stage1_pred_d2', 'stage1_pred_d3'
    ]

    features_C = features_B + [
        'cwc_rwl_max', 'cwc_rwl_mean', 'cwc_discharge_max', 'cwc_discharge_mean',
        'cwc_rwl_max_lag1', 'cwc_discharge_max_lag1', 'cwc_rwl_surge_1d', 'cwc_q_surge_1d'
    ]

    print(f"\nAblation Feature Configurations:")
    print(f"  Model A (Baseline):          {len(features_A)} features")
    print(f"  Model B (+ Stage 1 LSTM):    {len(features_B)} features")
    print(f"  Model C (Full Model):        {len(features_C)} features")

    xgb_params = {
        'n_estimators': 250,
        'max_depth': 5,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': SEED,
        'tree_method': 'hist',
        'objective': 'multi:softprob',
        'num_class': 4,
        'eval_metric': 'mlogloss'
    }

    models = {
        'Model A (Baseline: Rainfall + Terrain)': (features_A, xgb.XGBClassifier(**xgb_params)),
        'Model B (+ Stage 1 LSTM Forecasts)': (features_B, xgb.XGBClassifier(**xgb_params)),
        'Model C (Full Model: Rain + LSTM + CWC Rivers)': (features_C, xgb.XGBClassifier(**xgb_params))
    }

    metrics_records = []
    trained_models = {}
    test_predictions_dict = {}
    test_probabilities_dict = {}

    y_test_bin = (y_test >= 1).astype(int)

    print("\n--- Training Models & Evaluating on 2021 Test Set ---")
    for model_name, (feats, clf) in models.items():
        print(f"\nTraining {model_name}...")
        clf.fit(train_df[feats], y_train, sample_weight=sample_weights_train)
        trained_models[model_name] = clf

        preds = clf.predict(test_df[feats])
        probs = clf.predict_proba(test_df[feats])
        test_predictions_dict[model_name] = preds
        test_probabilities_dict[model_name] = probs

        # 4-Class Overall Metrics
        macro_f1 = f1_score(y_test, preds, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_test, preds, average='weighted', zero_division=0)

        # Per-class metrics
        prec_per_class = precision_score(y_test, preds, average=None, labels=[0, 1, 2, 3], zero_division=0)
        rec_per_class = recall_score(y_test, preds, average=None, labels=[0, 1, 2, 3], zero_division=0)
        f1_per_class = f1_score(y_test, preds, average=None, labels=[0, 1, 2, 3], zero_division=0)

        # Binary Disaster Detection: Normal (0) vs Active Disaster (>=1)
        preds_bin = (preds >= 1).astype(int)
        bin_p = precision_score(y_test_bin, preds_bin, zero_division=0)
        bin_r = recall_score(y_test_bin, preds_bin, zero_division=0)
        bin_f1 = f1_score(y_test_bin, preds_bin, zero_division=0)

        prob_disaster = 1.0 - probs[:, 0]
        prec_curve, rec_curve, _ = precision_recall_curve(y_test_bin, prob_disaster)
        pr_auc = auc(rec_curve, prec_curve)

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
            'binary_disaster_pr_auc': round(float(pr_auc), 4)
        })

        print(f"  Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}")
        print(f"  Binary Disaster Detection: Precision={bin_p:.4f}, Recall={bin_r:.4f}, F1={bin_f1:.4f}, PR-AUC={pr_auc:.4f}")

    # Save metrics table
    df_metrics = pd.DataFrame(metrics_records)
    out_metrics_path = os.path.join("outputs", "tables", "stage2_xgboost_metrics.csv")
    df_metrics.to_csv(out_metrics_path, index=False)
    print(f"\nSaved ablation metrics to {out_metrics_path}")

    # --- 4. Confusion Matrix for Model C (Full Model) ---
    full_model_name = 'Model C (Full Model: Rain + LSTM + CWC Rivers)'
    full_preds = test_predictions_dict[full_model_name]
    full_probs = test_probabilities_dict[full_model_name]
    cm_full = confusion_matrix(y_test, full_preds, labels=[0, 1, 2, 3])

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

    # --- 5. Save Full Model & Test Predictions ---
    full_model = trained_models[full_model_name]
    out_model_json = os.path.join("outputs", "models", "xgb_stage2_full.json")
    full_model.save_model(out_model_json)
    print(f"\nSaved trained full model to {out_model_json}")

    # Save 2021 test predictions with probabilities and dates/districts for Phase 5 SHAP & timelines
    test_out_df = test_df[['date', 'district', 'ground_truth_risk']].copy()
    test_out_df['pred_risk_A'] = test_predictions_dict['Model A (Baseline: Rainfall + Terrain)']
    test_out_df['pred_risk_B'] = test_predictions_dict['Model B (+ Stage 1 LSTM Forecasts)']
    test_out_df['pred_risk_C'] = full_preds
    test_out_df['prob_risk_0'] = full_probs[:, 0]
    test_out_df['prob_risk_1'] = full_probs[:, 1]
    test_out_df['prob_risk_2'] = full_probs[:, 2]
    test_out_df['prob_risk_3'] = full_probs[:, 3]
    test_out_df['prob_disaster'] = 1.0 - full_probs[:, 0]

    out_preds_parquet = os.path.join("Data", "stage2_test_predictions.parquet")
    test_out_df.to_parquet(out_preds_parquet, index=False)
    print(f"Saved 2021 test predictions to {out_preds_parquet} (Shape: {test_out_df.shape})")

    print("\n--- Summary Table ---")
    print(df_metrics[['model', 'num_features', 'macro_f1', 'weighted_f1', 'binary_disaster_f1', 'binary_disaster_pr_auc']].to_string())

if __name__ == "__main__":
    main()
