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
from forecast import relative_error

os.makedirs('results/figures', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})


def load_val_data():
    df = load_data('val.csv')
    df = clean_data(df, name='val')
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


def plot_actual_vs_predicted(y_true, y_pred, rmse, r2):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true, y_pred, s=3, alpha=0.3, color='#4CAF50')
    lims = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, alpha=0.7, label='Perfect')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Actual EnergyDelta [Wh]')
    ax.set_ylabel('Predicted EnergyDelta [Wh]')
    ax.set_title(f'Validation: Actual vs Predicted (RMSE={rmse:.0f}, R²={r2:.4f})')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/eval_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: eval_actual_vs_predicted.png")


def plot_residuals(y_true, y_pred, mae):
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(residuals, bins=80, color='#2196F3', alpha=0.8)
    ax.axvline(0, color='red', ls='--', linewidth=1.5)
    ax.set_xlabel('Residual (Actual - Predicted) [Wh]')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Validation Residual Distribution (MAE={mae:.0f} Wh)')
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('results/figures/eval_residuals.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: eval_residuals.png")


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
    ax.set_title('Validation: Stratified Mean Relative Error')
    ax.axhline(5, color='red', ls='--', linewidth=1.5, label='5% Target')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    for bar, count in zip(bars, sdf['Count'].values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'n={count}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig('results/figures/eval_stratified_error.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: eval_stratified_error.png")


def plot_error_by_hour(df, y_true, y_pred):
    df = df.copy()
    df['pred'] = y_pred
    df['abserr'] = np.abs(y_true - y_pred)
    df['relerr'] = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-6) * 100
    hourly = df[df[TARGET] > 1].groupby('hour').agg(
        mae=('abserr', 'mean'), mre=('relerr', 'mean'), count=('abserr', 'count')
    ).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.bar(hourly['hour'], hourly['mae'], color='#FF9800', alpha=0.8)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('MAE [Wh]')
    ax.set_title('Validation: MAE by Hour')
    ax.set_xticks(range(0, 24))
    ax.grid(alpha=0.3, axis='y')
    ax = axes[1]
    ax.bar(hourly['hour'], hourly['mre'], color='#F44336', alpha=0.8)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('MRE [%]')
    ax.set_title('Validation: MRE by Hour')
    ax.set_xticks(range(0, 24))
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('results/figures/eval_error_by_hour.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: eval_error_by_hour.png")


def main():
    print("=" * 60)
    print("EVALUATION (val.csv)")
    print("=" * 60)
    t0 = time.time()

    print("\n[1] LOAD VAL DATA")
    df = load_val_data()
    feat_cols = get_feature_cols()
    X = df[feat_cols].values
    y = df[TARGET].values
    print(f"  Val set: {len(df)} samples")

    print("\n[2] LOAD MODEL")
    model = load_model()

    print("\n[3] PREDICT & METRICS")
    yp = model.predict(X)
    rmse, mae, r2, re = compute_metrics(y, yp)
    print(f"  RMSE={rmse:.0f}  MAE={mae:.0f}  R²={r2:.4f}  RelErr={re:.2f}%")
    for th in [10, 50, 100, 200, 500, 1000]:
        msk = y > th
        if msk.sum() < 5:
            continue
        r = relative_error(y[msk], yp[msk])
        print(f"    > {th:>4} Wh (n={msk.sum():>6}): RelErr={r:.2f}%")

    print("\n[4] PLOT ACTUAL vs PREDICTED")
    plot_actual_vs_predicted(y, yp, rmse, r2)

    print("\n[5] PLOT RESIDUALS")
    plot_residuals(y, yp, mae)

    print("\n[6] PLOT STRATIFIED ERROR")
    plot_stratified_error(y, yp)

    print("\n[7] PLOT ERROR BY HOUR")
    plot_error_by_hour(df, y, yp)

    print(f"\n  Total: {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
