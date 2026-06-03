import numpy as np
import pandas as pd
import joblib
import time
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocessing import load_data, clean_data
from feature_engineering import add_features, get_feature_cols, TARGET
from forecast import relative_error, recursive_forecast_96

os.makedirs('results/figures', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})
RANDOM_STATE = 42


TARGET_MRE = 5.0


def check_target(name, re, target=TARGET_MRE):
    status = 'PASS' if re <= target else 'FAIL'
    print(f"  >>> {name}: MRE={re:.2f}%  Target=<={target:.0f}%  [{status}]")
    return status


def load_test_data():
    df = load_data('test.csv')
    df = clean_data(df, name='test')
    df = add_features(df, nighttime_filter=False)
    if '_context' in df.columns:
        before = len(df)
        df = df[df['_context'] == 0].copy()
        print(f"  Removed {before - len(df)} context rows")
    return df


def load_model():
    model = joblib.load('models/lightgbm.pkl')
    print("  Loaded: models/lightgbm.pkl")
    return model


def compute_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    re = relative_error(y_true, y_pred)
    return rmse, mae, r2, re


# ── Single-step plots ──

def plot_actual_vs_predicted(y_true, y_pred, rmse, r2):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, s=3, alpha=0.3, color='#4CAF50')
    lims = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, alpha=0.7, label='Perfect')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Actual EnergyDelta [Wh]')
    ax.set_ylabel('Predicted EnergyDelta [Wh]')
    ax.set_title(f'Test: Actual vs Predicted (RMSE={rmse:.0f}, R²={r2:.4f})')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/test_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_actual_vs_predicted.png")


def plot_residuals(y_true, y_pred, mae):
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(residuals, bins=80, color='#2196F3', alpha=0.8)
    ax.axvline(0, color='red', ls='--', linewidth=1.5)
    ax.set_xlabel('Residual (Actual - Predicted) [Wh]')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Test Residual Distribution (MAE={mae:.0f} Wh)')
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('results/figures/test_residuals.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_residuals.png")


def plot_stratified_error(y_true, y_pred):
    thresholds = [1, 10, 50, 100, 200, 500, 1000, 2000]
    stratified = []
    for th in thresholds:
        m = y_true > th
        if m.sum() < 5:
            continue
        stratified.append({
            'Threshold': f'> {th} Wh',
            'RelErr': relative_error(y_true[m], y_pred[m]),
            'Count': m.sum()
        })
    sdf = pd.DataFrame(stratified)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Greens(np.linspace(0.3, 0.8, len(sdf)))
    bars = ax.bar(range(len(sdf)), sdf['RelErr'].values, color=colors, alpha=0.8)
    ax.set_xticks(range(len(sdf)))
    ax.set_xticklabels(sdf['Threshold'].values)
    ax.set_xlabel('EnergyDelta Threshold')
    ax.set_ylabel('MRE [%]')
    ax.set_title('Test: Stratified Mean Relative Error')
    ax.axhline(5, color='red', ls='--', linewidth=1.5, label='5% Target')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    for bar, count in zip(bars, sdf['Count'].values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'n={count}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig('results/figures/test_stratified_error.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_stratified_error.png")


# ── Recursive forecast ──

def run_recursive_forecast(model, test_df, feat_cols, n_samples=500):
    print("  Running recursive 96-step forecast...")
    step = max(1, len(test_df) // n_samples)
    all_actuals = []
    all_preds = []
    horizon_data = {h: {'actuals': [], 'preds': []} for h in range(1, 97)}
    t1 = time.time()
    count = 0
    for i in range(0, len(test_df) - 96, step):
        y_pred_96 = recursive_forecast_96(model, test_df, i, feat_cols)
        y_actual_96 = test_df[TARGET].iloc[i + 1:i + 97].values
        all_actuals.extend(y_actual_96)
        all_preds.extend(y_pred_96)
        for h in range(96):
            horizon_data[h + 1]['actuals'].append(y_actual_96[h])
            horizon_data[h + 1]['preds'].append(y_pred_96[h])
        count += 1
        if count % 50 == 0:
            print(f"    {count} forecasts [{time.time()-t1:.0f}s]", flush=True)
    return np.array(all_actuals), np.array(all_preds), horizon_data, count


# ── Forecast plots ──

def plot_horizon_errors(horizon_data):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    horizons = range(1, 97)
    rmse_h = [np.sqrt(mean_squared_error(
        np.array(horizon_data[h]['actuals']),
        np.array(horizon_data[h]['preds']))) for h in horizons]
    mae_h = [mean_absolute_error(
        np.array(horizon_data[h]['actuals']),
        np.array(horizon_data[h]['preds'])) for h in horizons]
    re_h = [relative_error(
        np.array(horizon_data[h]['actuals']),
        np.array(horizon_data[h]['preds'])) for h in horizons]

    ax = axes[0]
    ax.plot(horizons, rmse_h, color='#E65100', linewidth=1.5)
    ax.fill_between(horizons, 0, rmse_h, alpha=0.15, color='#E65100')
    ax.set_xlabel('Forecast Horizon (steps)')
    ax.set_ylabel('RMSE [Wh]')
    ax.set_title('Error Accumulation: RMSE')
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.axhline(rmse_h[0], color='gray', ls=':', alpha=0.5, label=f't+1: {rmse_h[0]:.0f} Wh')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(horizons, mae_h, color='#2196F3', linewidth=1.5)
    ax.fill_between(horizons, 0, mae_h, alpha=0.15, color='#2196F3')
    ax.set_xlabel('Forecast Horizon (steps)')
    ax.set_ylabel('MAE [Wh]')
    ax.set_title('Error Accumulation: MAE')
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.grid(alpha=0.3)

    ax = axes[2]
    re_plot = np.array(re_h)
    re_plot[re_plot > 1000] = np.nan
    ax.plot(horizons, re_plot, color='#F44336', linewidth=1.5)
    ax.fill_between(horizons, 0, re_plot, alpha=0.15, color='#F44336')
    ax.set_xlabel('Forecast Horizon (steps)')
    ax.set_ylabel('MRE [%]')
    ax.set_title('Error Accumulation: MRE')
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/figures/test_horizon_errors.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_horizon_errors.png")

    # Save CSV
    pd.DataFrame({
        'horizon': list(horizons), 'rmse': rmse_h, 'mae': mae_h, 'rel_err': re_h
    }).to_csv('results/horizon_errors.csv', index=False)
    print("  Saved: results/horizon_errors.csv")

    return rmse_h, mae_h, re_h


def plot_horizon_comparison(rmse_h, mae_h):
    key_h = [1, 4, 8, 12, 24, 48, 72, 96]
    h_rmse = [rmse_h[h - 1] for h in key_h]
    h_mae = [mae_h[h - 1] for h in key_h]
    x = np.arange(len(key_h))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - w/2, h_rmse, w, label='RMSE', color='#E65100', alpha=0.8)
    bars2 = ax.bar(x + w/2, h_mae, w, label='MAE', color='#2196F3', alpha=0.8)
    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('Error [Wh]')
    ax.set_title('Test: RMSE and MAE at Key Horizons')
    ax.set_xticks(x)
    ax.set_xticklabels([f't+{h}\n({h*0.25:.1f}h)' for h in key_h])
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig('results/figures/test_horizon_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_horizon_comparison.png")


def plot_forecast_examples(model, test_df, feat_cols):
    test_days = test_df.copy()
    test_days['date'] = test_days['Time'].dt.date
    unique_days = test_days.groupby('date')[TARGET].sum().sort_values(ascending=False)
    example_dates = [
        unique_days.index[0],
        unique_days.index[len(unique_days) // 2],
        unique_days.index[-1]
    ]
    fig, axes = plt.subplots(len(example_dates), 1, figsize=(14, 12))
    for ax_idx, (ax, ex_date) in enumerate(zip(axes, example_dates)):
        ex_date = pd.Timestamp(ex_date)
        match = test_df['Time'].dt.date == ex_date.date()
        if match.sum() == 0:
            ax.text(0.5, 0.5, f'{ex_date.date()} not in test', ha='center', va='center', transform=ax.transAxes)
            continue
        idx = match.idxmax()
        if idx >= len(test_df) - 96:
            ax.text(0.5, 0.5, f'{ex_date.date()}: insufficient data', ha='center', va='center', transform=ax.transAxes)
            continue
        actual_slice = test_df[TARGET].iloc[idx:idx + 97].values
        forecast = recursive_forecast_96(model, test_df, idx, feat_cols)
        time_labels = test_df['Time'].iloc[idx + 1:idx + 97]
        ax.plot(time_labels, actual_slice[1:], 'b-', linewidth=1.5, label='Actual')
        ax.plot(time_labels, forecast, 'r--', linewidth=1.5, label='Recursive Forecast', alpha=0.8)
        ax.axvline(x=time_labels.iloc[0], color='gray', ls=':', alpha=0.5)
        ax.set_ylabel('EnergyDelta [Wh]')
        ax.set_title(f'24-Hour Recursive Forecast: {ex_date.date()}')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        for label in ax.get_xticklabels():
            label.set_rotation(30)
            label.set_ha('right')
    plt.suptitle('Example 24-Hour Forecast Days', fontsize=14)
    plt.tight_layout()
    plt.savefig('results/figures/test_forecast_examples.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_forecast_examples.png")


def plot_singlestep_vs_recursive(ss_re, re_h):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(ss_re, color='#4CAF50', linewidth=2, linestyle='--',
               label=f'Single-Step MRE = {ss_re:.2f}%')
    re_plot = np.array(re_h)
    re_plot[re_plot > 1000] = np.nan
    ax.plot(range(1, 97), re_plot, color='#F44336', linewidth=1.5,
            label='Recursive 96-Step MRE')
    ax.fill_between(range(1, 97), 0, re_plot, alpha=0.1, color='#F44336')
    ax.set_xlabel('Forecast Horizon (steps)')
    ax.set_ylabel('MRE [%]')
    ax.set_title('Test: Single-Step vs Recursive 96-Step MRE')
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/test_singlestep_vs_recursive.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: test_singlestep_vs_recursive.png")


def main():
    print("=" * 60)
    print("TEST (test.csv + Recursive Forecast)")
    print("=" * 60)
    t0 = time.time()

    print("\n[1] LOAD TEST DATA")
    df = load_test_data()
    feat_cols = get_feature_cols()
    print(f"  Test set: {len(df)} samples")

    print("\n[2] LOAD MODEL")
    model = load_model()

    # ── Single-step ──
    print("\n[3] SINGLE-STEP EVALUATION (unseen data)")
    print(f"  Test data is chronologically after train+val — model never saw these rows during training")
    X = df[feat_cols].values
    y = df[TARGET].values
    yp = model.predict(X)
    rmse, mae, r2, re = compute_metrics(y, yp)
    print(f"  RMSE={rmse:.0f}  MAE={mae:.0f}  R²={r2:.4f}  RelErr={re:.2f}%")
    check_target('Single-Step', re)
    for th in [10, 50, 100, 200, 500, 1000]:
        msk = y > th
        if msk.sum() < 5:
            continue
        r = relative_error(y[msk], yp[msk])
        print(f"    > {th:>4} Wh (n={msk.sum():>6}): RelErr={r:.2f}%")

    print("\n[4] SINGLE-STEP PLOTS")
    plot_actual_vs_predicted(y, yp, rmse, r2)
    plot_residuals(y, yp, mae)
    plot_stratified_error(y, yp)

    # ── Recursive forecast ──
    print("\n[5] RECURSIVE 96-STEP FORECAST")
    all_actuals, all_preds, horizon_data, n_forecasts = run_recursive_forecast(model, df, feat_cols)
    print(f"  Total predictions: {len(all_actuals)} ({n_forecasts} forecasts x 96 steps)")
    f_rmse = np.sqrt(mean_squared_error(all_actuals, all_preds))
    f_mae = mean_absolute_error(all_actuals, all_preds)
    f_r2 = r2_score(all_actuals, all_preds)
    print(f"  Overall: RMSE={f_rmse:.0f}  MAE={f_mae:.0f}  R²={f_r2:.4f}")
    f_re = relative_error(all_actuals, all_preds)
    check_target('Recursive 96-Step', f_re)
    print(f"  (Recursive forecast persists weather features — degradation is expected)"
          f"\n   Single-step is the correct evaluation for the 5% target)")
    for th in [1, 10, 50, 100, 200, 500, 1000]:
        m = all_actuals > th
        if m.sum() < 5:
            continue
        print(f"    > {th:>4} Wh (n={m.sum():>6}): RMSE={np.sqrt(mean_squared_error(all_actuals[m], all_preds[m])):.0f}  RelErr={relative_error(all_actuals[m], all_preds[m]):.2f}%")

    print("\n[6] HORIZON ANALYSIS")
    key_h = [1, 4, 8, 12, 24, 48, 72, 96]
    print(f"  {'Horizon':<8} {'Time':<8} {'RMSE':>6} {'MAE':>5} {'RelErr':>8}")
    print(f"  {'-'*40}")
    for h in key_h:
        ha = np.array(horizon_data[h]['actuals'])
        hp = np.array(horizon_data[h]['preds'])
        h_rmse = np.sqrt(mean_squared_error(ha, hp))
        h_mae = mean_absolute_error(ha, hp)
        m = ha > 1
        h_re = relative_error(ha[m], hp[m]) if m.sum() > 0 else 0
        print(f"  t+{h:<3} ({h*0.25:<4.1f}h): RMSE={h_rmse:>5.0f}  MAE={h_mae:>5.0f}  RelErr={h_re:>6.2f}%")

    print("\n[7] FORECAST PLOTS")
    rmse_h, mae_h, re_h = plot_horizon_errors(horizon_data)
    plot_horizon_comparison(rmse_h, mae_h)
    plot_forecast_examples(model, df, feat_cols)
    plot_singlestep_vs_recursive(re, re_h)

    print(f"\n  Total: {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
