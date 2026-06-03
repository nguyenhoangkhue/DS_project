import pandas as pd
import numpy as np


def load_data(path='Renewable.csv'):
    df = pd.read_csv(path)
    print(f"  Loaded: {len(df)} rows, {len(df.columns)} cols")
    return df


def sanity_check(df):
    print("  Sanity Check:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        print(f"    Missing values: {len(missing)} columns")
        for col, cnt in missing.items():
            print(f"      {col}: {cnt} ({cnt/len(df)*100:.2f}%)")
    else:
        print(f"    Missing values: 0 columns")
    dups = df.duplicated().sum()
    print(f"    Duplicates: {dups}")
    print(f"    Data types:")
    for col, dtype in df.dtypes.items():
        print(f"      {col}: {dtype}")
    print(f"    Unique values:")
    for col, nu in df.nunique().items():
        print(f"      {col}: {nu}")
    print(f"    Summary statistics:")
    print(df.describe().to_string())
    return df


def clean_data(df, name=None):
    # Parse time
    df['Time'] = pd.to_datetime(df['Time'])
    # Sort chronologically
    df = df.sort_values('Time').reset_index(drop=True)
    # Data overview (2.1)
    overview = pd.concat([df.head(5), df.tail(5)])
    if name:
        overview_path = f'results/data_overview_{name}.csv'
        overview.to_csv(overview_path)
        print(f"  Data Overview: {overview_path}")
    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"  Duplicates: {removed}")
    # Handle missing values (simple: drop rows with any NaN)
    nan_count = df.isnull().sum().sum()
    if nan_count:
        df = df.dropna()
        print(f"  Dropped {nan_count} NaN values")
    else:
        print(f"  Missing values: {nan_count}")
    # Check physically impossible values (not IQR — IQR flags normal day/night variation)
    bounds = {
        'Energy delta[Wh]': (0, 5500),
        'GHI': (0, 1500),
        'temp': (-30, 50),
        'pressure': (900, 1100),
        'humidity': (0, 100),
        'wind_speed': (0, 60),
        'rain_1h': (0, 200),
        'snow_1h': (0, 100),
        'clouds_all': (0, 100),
    }
    bad = []
    for col, (lo, hi) in bounds.items():
        if col not in df.columns:
            continue
        n = ((df[col] < lo) | (df[col] > hi)).sum()
        if n > 0:
            bad.append(f"{col}={n}")
    if bad:
        print(f"  Out-of-bounds: {', '.join(bad)} (physical limits, not removed)")
    else:
        print("  Out-of-bounds: 0")
    # Extract time features
    df['hour'] = df['Time'].dt.hour
    df['day'] = df['Time'].dt.day
    df['month'] = df['Time'].dt.month
    df['dayofweek'] = df['Time'].dt.dayofweek
    print(f"  Cleaned: {len(df)} rows")
    if name:
        stats_path = f'results/summary_stats_{name}.csv'
        df.describe().to_csv(stats_path)
        print(f"  Summary statistics: {stats_path}")
    return df
