import os
import pandas as pd
import numpy as np
import xgboost as xgb

def run_diagnostic():
    preds_path = os.path.join("Data", "stage2_test_predictions.parquet")
    df_preds = pd.read_parquet(preds_path)
    df_preds['month'] = pd.to_datetime(df_preds['date']).dt.strftime('%Y-%m')

    # Binary definitions:
    # Actual Disaster: ground_truth_risk >= 1
    # Model C Predicted Disaster: pred_risk_C >= 1
    df_preds['actual_disaster'] = (df_preds['ground_truth_risk'] >= 1).astype(int)
    df_preds['pred_disaster_C'] = (df_preds['pred_risk_C'] >= 1).astype(int)

    # False Positives: pred == 1 and actual == 0
    # False Negatives: pred == 0 and actual == 1
    # True Positives: pred == 1 and actual == 1
    df_preds['is_fp'] = (df_preds['pred_disaster_C'] == 1) & (df_preds['actual_disaster'] == 0)
    df_preds['is_fn'] = (df_preds['pred_disaster_C'] == 0) & (df_preds['actual_disaster'] == 1)
    df_preds['is_tp'] = (df_preds['pred_disaster_C'] == 1) & (df_preds['actual_disaster'] == 1)
    df_preds['is_tn'] = (df_preds['pred_disaster_C'] == 0) & (df_preds['actual_disaster'] == 0)

    print("=== Model C (Full Model) 2021 Diagnostic Breakdown ===")
    print(f"Total Test Rows: {len(df_preds):,}")
    print(f"Total Actual Disasters (Risk >= 1): {df_preds['actual_disaster'].sum()}")
    print(f"Total False Positives: {df_preds['is_fp'].sum()}")
    print(f"Total False Negatives: {df_preds['is_fn'].sum()}")
    print(f"Total True Positives:  {df_preds['is_tp'].sum()}")

    monthly = df_preds.groupby('month').agg(
        total_days=('date', 'count'),
        actual_disasters=('actual_disaster', 'sum'),
        pred_disasters=('pred_disaster_C', 'sum'),
        true_positives=('is_tp', 'sum'),
        false_positives=('is_fp', 'sum'),
        false_negatives=('is_fn', 'sum')
    ).reset_index()

    monthly['recall'] = np.where(monthly['actual_disasters'] > 0, monthly['true_positives'] / monthly['actual_disasters'], np.nan)
    monthly['precision'] = np.where(monthly['pred_disasters'] > 0, monthly['true_positives'] / monthly['pred_disasters'], np.nan)

    print("\n--- 2021 Monthly Breakdown ---")
    print(monthly.to_string(index=False))

    # Feature Importance of Model C
    model_path = os.path.join("outputs", "models", "xgb_stage2_full.json")
    clf = xgb.XGBClassifier()
    clf.load_model(model_path)

    # Feature importance: gain and weight
    booster = clf.get_booster()
    score_gain = booster.get_score(importance_type='gain')
    score_weight = booster.get_score(importance_type='weight')

    df_imp = pd.DataFrame({
        'feature': list(score_gain.keys()),
        'gain': list(score_gain.values()),
        'weight': [score_weight.get(k, 0) for k in score_gain.keys()]
    }).sort_values('gain', ascending=False).reset_index(drop=True)

    print("\n--- Model C Top 10 Feature Importances (by Gain) ---")
    print(df_imp.head(10).to_string(index=True))

if __name__ == "__main__":
    run_diagnostic()
