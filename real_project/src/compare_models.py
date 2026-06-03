import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from preprocessing import load_data, clean_data
from feature_engineering import add_features, get_feature_cols, TARGET
from forecast import relative_error

warnings.filterwarnings('ignore')

# ── Paths ──
TRAIN_PATH = 'train.csv'
VAL_PATH = 'val.csv'
FIG_DIR = 'results/figures'

# ── Helpers ──

def metrics(y, p):
    mse = mean_squared_error(y, p)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y, p))
    r2 = float(r2_score(y, p))
    mre = relative_error(y, p)
    return rmse, mae, r2, mre


def print_table(rows):
    hdr = f"{'Model':<24} {'RMSE':>8} {'MAE':>8} {'R2':>8} {'MRE%':>8} {'Train(s)':>10}"
    sep = '-' * 66
    lines = [hdr, sep]
    for r in rows:
        lines.append(f"{r[0]:<24} {r[1]:>8.0f} {r[2]:>8.0f} {r[3]:>8.4f} {r[4]:>8.2f} {r[5]:>10.2f}")
    print('\n'.join(lines))


# ═══════════════════════════════════════════════════════
#  1. LOAD DATA
# ═══════════════════════════════════════════════════════

print('=' * 60)
print('MODEL COMPARISON (train.csv -> val.csv)')
print('=' * 60)

print('\n[1] LOAD & CLEAN')
df_train = clean_data(load_data(TRAIN_PATH), name='train')
df_val_full = clean_data(load_data(VAL_PATH), name='val')

# Feature engineering
df_train = add_features(df_train)
df_val = add_features(df_val_full)

# Remove context rows from val
if '_context' in df_val.columns:
    df_val = df_val[df_val['_context'] != 1].copy()
    print(f'  Removed context rows, val set: {len(df_val)} samples')
else:
    print(f'  Val set: {len(df_val)} samples')

feat_cols = get_feature_cols()
X_train = df_train[feat_cols].values
y_train = df_train[TARGET].values
X_val = df_val[feat_cols].values
y_val = df_val[TARGET].values

print(f'  Train: {len(df_train)} samples, {len(feat_cols)} features')
print(f'  Val:   {len(df_val)} samples')

# ═══════════════════════════════════════════════════════
#  2. TRAIN MODELS
# ═══════════════════════════════════════════════════════

print('\n[2] TRAINING MODELS')

MODELS = [
    ('Linear Regression', LinearRegression(), {}),
    ('Ridge (a=1)', Ridge(alpha=1.0), {}),
    ('Lasso (a=0.01)', Lasso(alpha=0.01, max_iter=5000), {}),
    ('Decision Tree', DecisionTreeRegressor(max_depth=15, min_samples_leaf=10), {}),
    ('Random Forest (100)', RandomForestRegressor(n_estimators=100,
                                                   n_jobs=-1, random_state=42), {}),
    ('Gradient Boosting (100)', GradientBoostingRegressor(n_estimators=100,
                                                           max_depth=5, random_state=42), {}),
]

results = []
models_obj = {}

for name, model, kw in MODELS:
    t0 = time.time()
    model.set_params(**kw)
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    yp = model.predict(X_val)
    rmse, mae, r2, mre = metrics(y_val, yp)
    results.append((name, rmse, mae, r2, mre, elapsed))
    models_obj[name] = (model, yp)
    print(f'  {name:<24} -> MRE={mre:.2f}%  ({elapsed:.1f}s)')

# ── LightGBM baseline ──
print()
print('  Loading saved LightGBM...')
import joblib
lgb_model = joblib.load('models/lightgbm.pkl')
t0 = time.time()
yp_lgb = lgb_model.predict(X_val)
elapsed = time.time() - t0
rmse_l, mae_l, r2_l, mre_l = metrics(y_val, yp_lgb)
results.append(('LightGBM (saved)', rmse_l, mae_l, r2_l, mre_l, elapsed))
models_obj['LightGBM (saved)'] = (lgb_model, yp_lgb)
print(f'  LightGBM (saved)       -> MRE={mre_l:.2f}%  ({elapsed:.2f}s)')

# ═══════════════════════════════════════════════════════
#  3. COMPARISON TABLE
# ═══════════════════════════════════════════════════════

print('\n[3] COMPARISON TABLE')
print_table(results)

# ═══════════════════════════════════════════════════════
#  4. PLOTS
# ═══════════════════════════════════════════════════════

plt.rcParams.update({'font.size': 9})

# ── 4a. Metrics bar chart ──
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
names = [r[0] for r in results]
colors = ['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f','#edc948','#af7aa1']

for ax, metric_name, metric_idx, unit in zip(
    axes, ['RMSE', 'MAE', 'R2', 'MRE (%)'],
    [1, 2, 3, 4], ['Wh', 'Wh', '', '%']
):
    vals = [r[metric_idx] for r in results]
    bars = ax.bar(names, vals, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_title(metric_name, fontweight='bold')
    ax.set_ylabel(unit)
    for b, v in zip(bars, vals):
        fmt = f'{v:.2f}' if metric_name in ('R2', 'MRE (%)') else f'{v:.0f}'
        ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                fmt, ha='center', va='bottom', fontsize=7, rotation=45)
    ax.tick_params(axis='x', rotation=35)
    ax.grid(axis='y', alpha=0.3)

fig.tight_layout()
fig.savefig(f'{FIG_DIR}/compare_metrics.png', dpi=150)
print(f'\n  Plot: compare_metrics.png')

# ── 4b. Training time ──
fig, ax = plt.subplots(figsize=(8, 4))
times = [r[5] for r in results]
bars = ax.bar(names, times, color=colors, edgecolor='white')
ax.set_title('Training Time', fontweight='bold')
ax.set_ylabel('Seconds')
for b, v in zip(bars, times):
    ax.text(b.get_x() + b.get_width()/2, b.get_height(),
            f'{v:.1f}s' if v > 1 else f'{v:.2f}s',
            ha='center', va='bottom', fontsize=8)
ax.tick_params(axis='x', rotation=35)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/compare_train_time.png', dpi=150)
print(f'  Plot: compare_train_time.png')

# ── 4c. Scatter subplots ──
n_models = len(results)
cols = min(4, n_models)
rows = int(np.ceil(n_models / cols))
fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
axes = axes.flatten() if n_models > 1 else [axes]

for i, (name, (_, yp)) in enumerate(models_obj.items()):
    ax = axes[i]
    ax.scatter(y_val, yp, s=1, alpha=0.3, c=colors[i % len(colors)])
    lim = [min(y_val.min(), yp.min()), max(y_val.max(), yp.max())]
    ax.plot(lim, lim, 'r--', lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('Actual (Wh)')
    ax.set_ylabel('Predicted (Wh)')
    ax.set_title(f'{name}\nMRE={results[i][4]:.2f}%', fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_aspect('equal')

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.tight_layout()
fig.savefig(f'{FIG_DIR}/compare_scatter.png', dpi=150)
print(f'  Plot: compare_scatter.png')

# ═══════════════════════════════════════════════════════
#  5. SUMMARY
# ═══════════════════════════════════════════════════════

best_mre = min(results, key=lambda r: r[4])
print(f'\n[4] BEST MODEL BY MRE: {best_mre[0]} ({best_mre[4]:.2f}%)')
print(f'    LightGBM baseline:  {results[-1][4]:.2f}%')
print()
