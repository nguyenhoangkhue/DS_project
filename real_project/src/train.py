import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
import time
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from preprocessing import load_data, clean_data
from feature_engineering import add_features, get_feature_cols, TARGET

os.makedirs('models', exist_ok=True)
os.makedirs('results/figures', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})

RANDOM_STATE = 42


def relative_error(y_true, y_pred):
    m = y_true > 1
    if m.sum() < 5:
        return 0.0
    return float(np.mean(np.abs(y_true[m] - y_pred[m]) / (np.abs(y_true[m]) + 1e-6)) * 100)


def load_train_data():
    df = load_data('train.csv')
    df = clean_data(df, name='train')
    df = add_features(df, nighttime_filter=False)
    return df


def internal_split(df, train_ratio=0.85):
    n = len(df)
    split = int(n * train_ratio)
    train = df.iloc[:split].copy()
    val = df.iloc[split:].copy()
    print(f"  Train: {len(train)}, Val: {len(val)}")
    return train, val


def train_lightgbm(X_train, y_train, X_val, y_val):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.03,
        'num_leaves': 64,
        'max_depth': 10,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'n_estimators': 2000,
        'random_state': RANDOM_STATE,
        'verbosity': -1,
        'n_jobs': -1,
    }
    t1 = time.time()
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    best_iter = model.best_iteration_
    evals = model.evals_result_ if hasattr(model, 'evals_result_') else {'valid_0': {'rmse': []}}
    print(f"  Best iteration: {best_iter}  [{time.time()-t1:.0f}s]")
    params['n_estimators'] = best_iter
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    return model, evals


def plot_training_curve(evals_result):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, metrics in evals_result.items():
        for metric, values in metrics.items():
            ax.plot(values, label=f'{name} {metric}', linewidth=1.5)
    ax.set_xlabel('Boosting Round')
    ax.set_ylabel('RMSE [Wh]')
    ax.set_title('LightGBM Training Curve (Early Stopping)')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/train_learning_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: train_learning_curve.png")


def plot_feature_importance(model, feat_cols):
    importances = model.feature_importances_
    fi = sorted(zip(feat_cols, importances), key=lambda x: x[1])
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(fi)))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.barh([f[0] for f in fi], [f[1] for f in fi], color=colors)
    ax.set_xlabel('Feature Importance (Gain)')
    ax.set_title('LightGBM Feature Importance (Training)')
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('results/figures/train_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: train_feature_importance.png")


def plot_val_scatter(y_val, yp, rmse, r2):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_val, yp, s=3, alpha=0.3, color='#4CAF50')
    lims = [0, max(y_val.max(), yp.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, alpha=0.7)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Actual EnergyDelta [Wh]')
    ax.set_ylabel('Predicted EnergyDelta [Wh]')
    ax.set_title(f'Internal Validation (RMSE={rmse:.0f}, R²={r2:.4f})')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/train_val_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Plot: train_val_scatter.png")


def main():
    print("=" * 60)
    print("TRAINING (train.csv)")
    print("=" * 60)
    t0 = time.time()

    print("\n[1] LOAD TRAIN DATA")
    df = load_train_data()
    feat_cols = get_feature_cols()
    print(f"  Features: {len(feat_cols)}")

    print("\n[2] INTERNAL 85/15 SPLIT")
    train_df, val_df = internal_split(df)

    X_tr = train_df[feat_cols].values
    y_tr = train_df[TARGET].values
    X_val = val_df[feat_cols].values
    y_val = val_df[TARGET].values

    print("\n[3] LIGHTGBM")
    model, evals = train_lightgbm(X_tr, y_tr, X_val, y_val)
    joblib.dump(model, 'models/lightgbm.pkl')
    print("  Saved: models/lightgbm.pkl")

    print("\n[4] PLOT TRAINING CURVE")
    if evals:
        plot_training_curve(evals)

    print("\n[5] PLOT FEATURE IMPORTANCE")
    plot_feature_importance(model, feat_cols)

    print("\n[6] VALIDATION METRICS")
    yp_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, yp_val))
    r2 = r2_score(y_val, yp_val)
    re = relative_error(y_val, yp_val)
    print(f"  RMSE={rmse:.0f}, R²={r2:.4f}, RelErr={re:.2f}%")
    for th in [10, 50, 100, 200, 500, 1000]:
        m = y_val > th
        if m.sum() < 5:
            continue
        r = relative_error(y_val[m], yp_val[m])
        print(f"    > {th:>4} Wh (n={m.sum():>6}): RelErr={r:.2f}%")

    print("\n[7] PLOT VALIDATION SCATTER")
    plot_val_scatter(y_val, yp_val, rmse, r2)

    print(f"\n  Total: {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
