"""Forecast utilities: relative_error, time feature update, recursive 96-step forecast."""
import warnings
import numpy as np
import pandas as pd
from feature_engineering import TARGET

# warnings.filterwarnings('ignore', message='X does not have valid feature names')


def relative_error(y_true, y_pred):
    m = y_true > 1
    if m.sum() < 5:
        return 0.0
    return float(np.mean(np.abs(y_true[m] - y_pred[m]) / (np.abs(y_true[m]) + 1e-6)) * 100)


def update_time_features(row, start_time, step):
    target_time = start_time + pd.Timedelta(minutes=15 * (step + 1))
    row['hour'] = target_time.hour
    row['day'] = target_time.day
    row['month'] = target_time.month
    row['dayofweek'] = target_time.dayofweek
    row['hour_sin'] = np.sin(2 * np.pi * target_time.hour / 24)
    row['hour_cos'] = np.cos(2 * np.pi * target_time.hour / 24)
    return row


def recursive_forecast_96(model, test_df, idx, feat_cols):
    n_steps = 96
    base_row = test_df.iloc[idx].copy()
    start_time = test_df['Time'].iloc[idx]
    ctx_start = max(0, idx - 100)
    history = list(test_df[TARGET].iloc[ctx_start:idx + 1].values)
    preds = []
    for step in range(n_steps):
        base_row = update_time_features(base_row, start_time, step)
        base_row['lag_1'] = history[-1]
        base_row['lag_4'] = history[-4] if len(history) >= 4 else history[-1]
        base_row['lag_96'] = history[-96] if len(history) >= 96 else history[-1]
        base_row['rolling_mean_4'] = np.mean(history[-4:]) if len(history) >= 4 else np.mean(history)
        base_row['rolling_std_8'] = np.std(history[-8:]) if len(history) >= 8 else np.std(history)
        base_row['sun_efficiency'] = history[-1] / (base_row['GHI'] + 1)
        X = base_row[feat_cols].values.reshape(1, -1).astype(np.float64)
        pred = model.predict(X)[0]
        pred = max(0.0, pred)
        preds.append(pred)
        history.append(pred)
    return np.array(preds)
