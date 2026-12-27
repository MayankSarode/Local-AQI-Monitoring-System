from datetime import timedelta, timezone

import numpy as np
import pandas as pd

from app.ml.quality import clean_pm25_series

IST = timezone(timedelta(hours=5, minutes=30))

FEATURE_COLS: list[str] = [
    "pm25_lag_0h",
    "pm25_lag_1h",
    "pm25_lag_3h",
    "pm25_lag_6h",
    "pm25_lag_24h",
    "pm25_lag_48h",
    "pm25_lag_168h",
    "pm25_roll_mean_6h",
    "pm25_roll_mean_24h",
    "pm25_roll_std_24h",
    "pm25_diff_1h",
    "pm25_diff_24h",
    "wx_origin_wind_kmh",
    "wx_target_temp_c",
    "wx_target_humidity",
    "wx_target_wind_kmh",
    "wx_target_precip_mm",
    "wx_wind_delta",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

REQUIRED_BASE_COLS: list[str] = [
    "pm25_lag_0h",
    "pm25_lag_24h",
    "pm25_roll_mean_24h",
    "wx_target_temp_c",
    "wx_target_humidity",
    "wx_target_wind_kmh",
    "wx_target_precip_mm",
]


def build_feature_matrix(
    df: pd.DataFrame,
    horizon_hours: int = 24,
    min_flatline_hours: int = 6,
    max_ffill_hours: int = 3,
) -> pd.DataFrame:
    """Build origin-anchored features (index = origin_at) predicting target_at = origin_at + h.

    NOTE: Historical weather currently comes from Open-Meteo Archive (reanalysis).
    Swapping historical dates to Open-Meteo's Historical Forecast API removes
    mild weather look-ahead bias during backtesting.
    """
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be >= 1")

    pm25_target, pm25_causal = clean_pm25_series(
        df["pm25"],
        min_flatline_hours=min_flatline_hours,
        max_ffill_hours=max_ffill_hours,
    )

    out = pd.DataFrame(index=df.index)
    out.index.name = "origin_at"

    target_at = out.index + pd.Timedelta(hours=horizon_hours)
    out["target_at"] = target_at

    # Past-only PM2.5 lags & rolling stats (strictly <= origin_at)
    for lag in (0, 1, 3, 6, 24, 48, 168):
        out[f"pm25_lag_{lag}h"] = pm25_causal.shift(lag)

    out["pm25_roll_mean_6h"] = pm25_causal.rolling(window=6, min_periods=4).mean()
    out["pm25_roll_mean_24h"] = pm25_causal.rolling(window=24, min_periods=16).mean()
    out["pm25_roll_std_24h"] = pm25_causal.rolling(window=24, min_periods=16).std()
    out["pm25_diff_1h"] = out["pm25_lag_0h"] - out["pm25_lag_1h"]
    out["pm25_diff_24h"] = out["pm25_lag_0h"] - out["pm25_lag_24h"]

    # Weather at origin (observed) and at target_at (forecast in live serving)
    out["wx_origin_wind_kmh"] = df["wind_speed_kmh"]
    out["wx_target_temp_c"] = df["temperature_c"].shift(-horizon_hours)
    out["wx_target_humidity"] = df["relative_humidity"].shift(-horizon_hours)
    out["wx_target_wind_kmh"] = df["wind_speed_kmh"].shift(-horizon_hours)
    out["wx_target_precip_mm"] = df["precipitation_mm"].shift(-horizon_hours)
    out["wx_wind_delta"] = out["wx_target_wind_kmh"] - out["wx_origin_wind_kmh"]
    out["wx_target_is_forecast"] = df["is_forecast"].shift(-horizon_hours)

    # Cyclical calendar features for target_at in IST (fixed UTC+05:30)
    ist_target = pd.DatetimeIndex(target_at).tz_convert(IST)
    hours = ist_target.hour.to_numpy(dtype=float)
    dows = ist_target.dayofweek.to_numpy(dtype=float)

    out["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dows / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dows / 7.0)
    out["is_weekend"] = (dows >= 5).astype(float)

    # Baseline: most recent observation at the same hour-of-day as target_at
    # (For h=24, 48, 72 this equals lag 0h; for h=6 it equals lag 18h.)
    naive_lag = (24 - (horizon_hours % 24)) % 24
    out["seasonal_naive_pred"] = pm25_causal.shift(naive_lag)

    # Un-filled valid target (strictly NOT part of FEATURE_COLS)
    out["target_pm25"] = pm25_target.shift(-horizon_hours)
    return out


def get_training_frame(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Filter to rows with valid core features and an observed, non-filled target."""
    return feature_df.dropna(subset=[*REQUIRED_BASE_COLS, "target_pm25"]).copy()


def get_latest_inference_row(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Return the most recent origin row ready for live forecasting."""
    candidates = feature_df.dropna(subset=REQUIRED_BASE_COLS)
    if candidates.empty:
        raise ValueError("No origin row has complete required features for inference.")
    return candidates.iloc[[-1]].copy()