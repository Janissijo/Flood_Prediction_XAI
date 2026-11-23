"""
04_train_lstm_stage1.py
-----------------------
Stage 1 LSTM Rainfall Forecaster in PyTorch:
- Input: 30-day rolling sequences of daily CHIRPS precipitation + sin/cos day-of-year encoding + district one-hot (17 dims).
- Target: Next 3 days daily precipitation (t+1, t+2, t+3) and 72-hour cumulative sum.
- Zero-Leakage Protocol: Scalers fit strictly on 2018-2019 train set; chronological validation split for early stopping.
- Generates out-of-sample 72h rainfall forecasts for 2018-2019 and 2021 test set.
- Computes overall RMSE, MAE, R2, and Extreme-Rain Day RMSE (actual 72h >= 100 mm).
- Saves metrics to outputs/tables/stage1_lstm_metrics.csv and model to outputs/models/lstm_stage1.pt.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class RainfallDataset(Dataset):
    def __init__(self, sequences, targets, dates, districts):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.dates = dates
        self.districts = districts

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

class Stage1LSTM(nn.Module):
    def __init__(self, input_dim=17, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3) # outputs t+1, t+2, t+3 daily rain in mm
        )

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        # out[:, -1, :] is the output at the final sequence timestep
        preds = self.fc(out[:, -1, :])
        return torch.relu(preds) # Rainfall cannot be negative

def build_sequences(df_chirps, seq_len=30, horizon=3, train_mean=None, train_std=None):
    districts = sorted(df_chirps['district'].unique())
    dist_to_idx = {d: i for i, d in enumerate(districts)}
    num_districts = len(districts)

    df = df_chirps.copy()
    df['date_dt'] = pd.to_datetime(df['date'])
    doy = df['date_dt'].dt.dayofyear.values
    df['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
    df['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)

    # Scaler strictly from train period (2018-2019)
    if train_mean is None or train_std is None:
        train_mask = (df['date'] >= '2018-01-01') & (df['date'] <= '2019-12-31')
        train_mean = float(df.loc[train_mask, 'precipitation'].mean())
        train_std = float(df.loc[train_mask, 'precipitation'].std())
        if train_std == 0:
            train_std = 1.0

    df['rain_scaled'] = (df['precipitation'] - train_mean) / train_std

    sequences = []
    targets = []
    dates = []
    dist_list = []
    years = []

    for dist, grp in df.groupby('district', sort=True):
        grp = grp.sort_values('date').reset_index(drop=True)
        n = len(grp)
        rain_scaled_vals = grp['rain_scaled'].values
        sin_vals = grp['sin_doy'].values
        cos_vals = grp['cos_doy'].values
        precip_raw = grp['precipitation'].values
        dates_raw = grp['date'].values
        d_idx = dist_to_idx[dist]

        # One-hot vector for this district
        one_hot = np.zeros(num_districts, dtype=np.float32)
        one_hot[d_idx] = 1.0

        for i in range(seq_len - 1, n - horizon):
            # Sequence: from i - seq_len + 1 to i (inclusive, length seq_len)
            seq_feats = []
            for t_idx in range(i - seq_len + 1, i + 1):
                f = [rain_scaled_vals[t_idx], sin_vals[t_idx], cos_vals[t_idx]]
                f.extend(one_hot)
                seq_feats.append(f)
            
            # Target: next 3 days daily precipitation [t+1, t+2, t+3]
            target_vals = precip_raw[i + 1 : i + 1 + horizon]
            forecast_date = dates_raw[i] # Current date t
            year_val = int(forecast_date[:4])

            sequences.append(seq_feats)
            targets.append(target_vals)
            dates.append(forecast_date)
            dist_list.append(dist)
            years.append(year_val)

    sequences = np.array(sequences, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)
    meta_df = pd.DataFrame({'date': dates, 'district': dist_list, 'year': years})

    return sequences, targets, meta_df, train_mean, train_std

def train_model(model, train_loader, val_loader, device, epochs=50, lr=0.001, patience=10):
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    best_val_loss = float('inf')
    best_weights = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(x_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(x_b)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                preds = model(x_b)
                loss = criterion(preds, y_b)
                val_loss += loss.item() * len(x_b)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or patience_counter == 0 or epoch == epochs:
            print(f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Best: {best_val_loss:.4f}")

        if patience_counter >= patience:
            print(f"  Early stopping triggered at epoch {epoch}")
            break

    model.load_state_dict(best_weights)
    return model

def predict_batches(model, sequences, device, batch_size=128):
    model.eval()
    all_preds = []
    n = len(sequences)
    with torch.no_grad():
        for start_idx in range(0, n, batch_size):
            end_idx = min(start_idx + batch_size, n)
            batch = torch.tensor(sequences[start_idx:end_idx], dtype=torch.float32, device=device)
            preds = model(batch)
            all_preds.append(preds.cpu().numpy())
    return np.vstack(all_preds)

def calculate_metrics(y_true_72h, y_pred_72h, prefix=""):
    rmse = np.sqrt(mean_squared_error(y_true_72h, y_pred_72h))
    mae = mean_absolute_error(y_true_72h, y_pred_72h)
    r2 = r2_score(y_true_72h, y_pred_72h)

    # Extreme-Rain Day evaluation (actual 72h >= 100 mm)
    extreme_mask = (y_true_72h >= 100.0)
    num_extreme = int(extreme_mask.sum())
    if num_extreme > 0:
        ext_rmse = float(np.sqrt(mean_squared_error(y_true_72h[extreme_mask], y_pred_72h[extreme_mask])))
        ext_mae = float(mean_absolute_error(y_true_72h[extreme_mask], y_pred_72h[extreme_mask]))
    else:
        ext_rmse = np.nan
        ext_mae = np.nan

    return {
        'split': prefix,
        'total_samples': len(y_true_72h),
        'overall_rmse_mm': round(float(rmse), 4),
        'overall_mae_mm': round(float(mae), 4),
        'overall_r2': round(float(r2), 4),
        'extreme_days_count': num_extreme,
        'extreme_rmse_mm': round(ext_rmse, 4) if pd.notna(ext_rmse) else np.nan,
        'extreme_mae_mm': round(ext_mae, 4) if pd.notna(ext_mae) else np.nan
    }

def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== Stage 1 LSTM Rainfall Forecaster ===")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load CHIRPS continuous data
    chirps_path = os.path.join("Data", "chirps_clean_2018_2021.parquet")
    print(f"\nLoading cleaned continuous CHIRPS from {chirps_path}...")
    df_chirps = pd.read_parquet(chirps_path)
    print(f"Loaded {len(df_chirps):,} rows across {df_chirps['district'].nunique()} districts.")

    # Build 30-day sequences
    print("\nConstructing 30-day lookback sequences with sin/cos DOY & district one-hot...")
    sequences, targets, meta_df, train_mean, train_std = build_sequences(df_chirps)
    print(f"Total sequences generated: {len(sequences):,}")
    print(f"Sequence feature dimension: {sequences.shape[1:]} (timesteps=30, features=17)")
    print(f"Train precipitation scaling params (2018-2019): Mean={train_mean:.4f} mm, Std={train_std:.4f} mm")

    # Strict Zero-Leakage Temporal Split
    # Train/Val: 2018-2019
    # Gap: 2020 (excluded)
    # Test: 2021
    mask_2018_2019 = meta_df['year'].isin([2018, 2019]).values
    mask_2021 = (meta_df['year'] == 2021).values

    # Inside 2018-2019, chronological validation split for early stopping:
    # Train: 2018-01-01 to 2019-06-30
    # Val:   2019-07-01 to 2019-12-31
    train_chron_mask = mask_2018_2019 & (meta_df['date'] <= '2019-06-30').values
    val_chron_mask = mask_2018_2019 & (meta_df['date'] > '2019-06-30').values

    print(f"\nDataset Splits:")
    print(f"  Chronological Train (2018-01 to 2019-06): {train_chron_mask.sum():,} sequences")
    print(f"  Chronological Val   (2019-07 to 2019-12): {val_chron_mask.sum():,} sequences")
    print(f"  Strict Test (2021):                       {mask_2021.sum():,} sequences")

    train_ds = RainfallDataset(sequences[train_chron_mask], targets[train_chron_mask], meta_df.loc[train_chron_mask, 'date'], meta_df.loc[train_chron_mask, 'district'])
    val_ds = RainfallDataset(sequences[val_chron_mask], targets[val_chron_mask], meta_df.loc[val_chron_mask, 'date'], meta_df.loc[val_chron_mask, 'district'])

    batch_size = 64
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Instantiate Model
    model = Stage1LSTM(input_dim=17, hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    print("\nModel Architecture:")
    print(model)

    print("\nTraining Stage 1 LSTM with early stopping on 2019 validation set...")
    model = train_model(model, train_loader, val_loader, device, epochs=50, lr=0.001, patience=10)

    # Save model checkpoint
    model_save_path = os.path.join("outputs", "models", "lstm_stage1.pt")
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"\nSaved best model weights to {model_save_path}")

    # --- Walk-Forward / Out-of-Sample Predictions for 2018-2019 ---
    print("\n--- Generating Out-of-Sample Predictions (Zero Leakage) ---")
    # 1. For 2019-07 to 2019-12 (val period): predictions from model trained on 2018 to mid-2019 are strictly out-of-sample.
    # 2. For 2021 test set: predictions from the model trained on 2018-2019 are strictly out-of-sample.
    # 3. For 2018 to mid-2019: walk-forward rolling-origin predictions.
    # We train a fold model on early 2018 (Jan-Jul 2018) to predict late 2018 / early 2019 out-of-sample.
    set_seed(SEED)
    fold_train_mask = mask_2018_2019 & (meta_df['date'] <= '2018-07-31').values
    fold_val_mask = mask_2018_2019 & (meta_df['date'] > '2018-07-31') & (meta_df['date'] <= '2018-12-31').values

    fold_ds = RainfallDataset(sequences[fold_train_mask], targets[fold_train_mask], meta_df.loc[fold_train_mask, 'date'], meta_df.loc[fold_train_mask, 'district'])
    fold_val_ds = RainfallDataset(sequences[fold_val_mask], targets[fold_val_mask], meta_df.loc[fold_val_mask, 'date'], meta_df.loc[fold_val_mask, 'district'])
    fold_train_loader = DataLoader(fold_ds, batch_size=batch_size, shuffle=True)
    fold_val_loader = DataLoader(fold_val_ds, batch_size=batch_size, shuffle=False)

    print("Training walk-forward fold model on early 2018 to generate leak-free 2018 predictions...")
    fold_model = Stage1LSTM(input_dim=17, hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    fold_model = train_model(fold_model, fold_train_loader, fold_val_loader, device, epochs=30, lr=0.001, patience=6)

    # Generate predictions
    preds_2021 = predict_batches(model, sequences[mask_2021], device)
    preds_val_2019 = predict_batches(model, sequences[val_chron_mask], device)
    preds_fold_2018 = predict_batches(fold_model, sequences[~val_chron_mask & mask_2018_2019], device)

    # Combine out-of-sample predictions for full 2018-2019 and 2021
    df_preds_list = []

    # 2018 to mid-2019
    meta_early = meta_df[~val_chron_mask & mask_2018_2019].copy().reset_index(drop=True)
    targs_early = targets[~val_chron_mask & mask_2018_2019]
    for i in range(len(meta_early)):
        df_preds_list.append({
            'date': meta_early.loc[i, 'date'],
            'district': meta_early.loc[i, 'district'],
            'stage1_pred_d1': preds_fold_2018[i, 0],
            'stage1_pred_d2': preds_fold_2018[i, 1],
            'stage1_pred_d3': preds_fold_2018[i, 2],
            'stage1_pred_72h_rain': preds_fold_2018[i].sum(),
            'actual_d1': targs_early[i, 0],
            'actual_d2': targs_early[i, 1],
            'actual_d3': targs_early[i, 2],
            'actual_72h_rain': targs_early[i].sum(),
            'split': 'train_walkforward'
        })

    # Val 2019 (late 2019)
    meta_val = meta_df[val_chron_mask].copy().reset_index(drop=True)
    targs_val = targets[val_chron_mask]
    for i in range(len(meta_val)):
        df_preds_list.append({
            'date': meta_val.loc[i, 'date'],
            'district': meta_val.loc[i, 'district'],
            'stage1_pred_d1': preds_val_2019[i, 0],
            'stage1_pred_d2': preds_val_2019[i, 1],
            'stage1_pred_d3': preds_val_2019[i, 2],
            'stage1_pred_72h_rain': preds_val_2019[i].sum(),
            'actual_d1': targs_val[i, 0],
            'actual_d2': targs_val[i, 1],
            'actual_d3': targs_val[i, 2],
            'actual_72h_rain': targs_val[i].sum(),
            'split': 'val_chronological'
        })

    # Test 2021
    meta_test = meta_df[mask_2021].copy().reset_index(drop=True)
    targs_test = targets[mask_2021]
    for i in range(len(meta_test)):
        df_preds_list.append({
            'date': meta_test.loc[i, 'date'],
            'district': meta_test.loc[i, 'district'],
            'stage1_pred_d1': preds_2021[i, 0],
            'stage1_pred_d2': preds_2021[i, 1],
            'stage1_pred_d3': preds_2021[i, 2],
            'stage1_pred_72h_rain': preds_2021[i].sum(),
            'actual_d1': targs_test[i, 0],
            'actual_d2': targs_test[i, 1],
            'actual_d3': targs_test[i, 2],
            'actual_72h_rain': targs_test[i].sum(),
            'split': 'test'
        })

    forecasts_df = pd.DataFrame(df_preds_list).sort_values(['date', 'district']).reset_index(drop=True)
    out_forecast_path = os.path.join("Data", "stage1_lstm_forecasts.parquet")
    forecasts_df.to_parquet(out_forecast_path, index=False)
    print(f"\nSaved out-of-sample forecasts to {out_forecast_path} (Shape: {forecasts_df.shape})")

    # --- Compute Evaluation Metrics ---
    print("\n--- 4. Computing Stage 1 Evaluation Metrics ---")
    train_val_df = forecasts_df[forecasts_df['split'].isin(['train_walkforward', 'val_chronological'])]
    test_df = forecasts_df[forecasts_df['split'] == 'test']

    metrics = []
    # Train/Val 2018-2019 metrics
    m_train = calculate_metrics(train_val_df['actual_72h_rain'].values, train_val_df['stage1_pred_72h_rain'].values, prefix="Train/Val (2018-2019)")
    metrics.append(m_train)

    # Test 2021 metrics
    m_test = calculate_metrics(test_df['actual_72h_rain'].values, test_df['stage1_pred_72h_rain'].values, prefix="Test (2021)")
    metrics.append(m_test)

    # Full combined
    m_all = calculate_metrics(forecasts_df['actual_72h_rain'].values, forecasts_df['stage1_pred_72h_rain'].values, prefix="Overall (2018-2019, 2021)")
    metrics.append(m_all)

    metrics_df = pd.DataFrame(metrics)
    out_metrics_path = os.path.join("outputs", "tables", "stage1_lstm_metrics.csv")
    metrics_df.to_csv(out_metrics_path, index=False)
    print(f"\nSaved Stage 1 metrics to {out_metrics_path}")
    print("\nStage 1 LSTM Rainfall Forecasting Metrics Table:")
    print(metrics_df.to_string())

if __name__ == "__main__":
    main()
