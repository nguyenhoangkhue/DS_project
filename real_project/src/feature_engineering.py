import warnings
import numpy as np

warnings.filterwarnings('ignore', message='X does not have valid feature names')


TARGET = 'Energy delta[Wh]'


def add_features(df, nighttime_filter=False):
    df = df.copy()

    # Cyclical encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Lag features (autoregressive) — computed on FULL data before any filtering
    df['lag_1'] = df[TARGET].shift(1)
    df['lag_4'] = df[TARGET].shift(4)
    df['lag_96'] = df[TARGET].shift(96)

    # Rolling features
    df['rolling_mean_4'] = df[TARGET].rolling(4).mean()
    df['rolling_std_8'] = df[TARGET].rolling(8).std()

    # Relationship-based features
    df['ghi_cloud_ratio'] = df['GHI'] / (df['clouds_all'] + 1)
    df['temp_cloud'] = df['temp'] * df['clouds_all']
    df['sun_efficiency'] = df[TARGET] / (df['GHI'] + 1)

    # Drop NaN rows from shifting/rolling
    before = len(df)
    df = df.dropna()

    # Optional nighttime filtering (recommended for TRAINING only)
    if nighttime_filter:
        before = len(df)
        df = df[df['isSun'] == 1].copy()
        print(f"  Nighttime filter: kept {len(df)} / {before} daytime samples")

    return df


def get_feature_cols():
    base_weather = ['GHI', 'temp', 'pressure', 'humidity', 'wind_speed',
                    'rain_1h', 'snow_1h', 'clouds_all', 'isSun',
                    'sunlightTime', 'dayLength', 'SunlightTime/daylength',
                    'weather_type']
    time_feats = ['hour', 'day', 'month', 'dayofweek']
    cyclical = ['hour_sin', 'hour_cos']
    lags = ['lag_1', 'lag_4', 'lag_96']
    rolling = ['rolling_mean_4', 'rolling_std_8']
    interactions = ['ghi_cloud_ratio', 'temp_cloud', 'sun_efficiency']
    return base_weather + time_feats + cyclical + lags + rolling + interactions
