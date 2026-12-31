from datetime import datetime, timezone
import math

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ForecastLog, ModelRegistry, Station
from app.ml.conformal import (
    apply_asym_log_conformal_interval,
    apply_conformal_interval,
    apply_log_conformal_interval,
)
from app.ml.data import load_station_series
from app.ml.evaluate import predict_with_mode
from app.ml.features import FEATURE_COLS, build_feature_matrix, get_latest_inference_row
from app.ml.train import load_artifact

# Normal quantile fallback ratios relative to 90% (z=1.6449) if a bundle lacks residuals
_RATIO_50_FROM_90 = 0.6745 / 1.6449
_RATIO_20_FROM_90 = 0.2533 / 1.6449


def pm25_to_cpcb_category(pm25: float) -> str:
    """Map PM2.5 (ug/m3) to India CPCB air quality category."""
    if pm25 <= 30:
        return "Good"
    if pm25 <= 60:
        return "Satisfactory"
    if pm25 <= 90:
        return "Moderate"
    if pm25 <= 120:
        return "Poor"
    if pm25 <= 250:
        return "Very Poor"
    return "Severe"


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute the conformal quantile at level (1 - alpha) from non-negative scores."""
    arr = np.sort(scores[np.isfinite(scores)])
    n = arr.size
    rank_1based = math.ceil(round((n + 1) * (1.0 - alpha), 12))
    idx = min(n - 1, max(0, rank_1based - 1))
    return float(arr[idx])


def _compute_band(
    bundle: dict,
    y_pred: np.ndarray,
    method: str,
    q90: float,
    alpha: float,
    fallback_ratio: float,
) -> tuple[float, float]:
    """Compute (lower, upper) for miscoverage alpha from saved calibration residuals."""
    cal = bundle.get("conformal_calibration") or {}

    if method == "rolling_log_asym":
        signed_log = cal.get("signed_log_errors")
        if signed_log is not None and len(signed_log) > 0:
            arr = np.asarray(signed_log, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                q_lo = float(np.quantile(arr, alpha / 2.0))
                q_hi = float(np.quantile(arr, 1.0 - alpha / 2.0))
                lo, hi = apply_asym_log_conformal_interval(
                    y_pred, max(0.0, -q_lo), max(0.0, q_hi)
                )
                return round(float(lo[0]), 2), round(float(hi[0]), 2)

        q_lo90 = float(bundle.get("conformal_q90_lo", q90))
        q_hi90 = float(bundle.get("conformal_q90_hi", q90))
        lo, hi = apply_asym_log_conformal_interval(
            y_pred, q_lo90 * fallback_ratio, q_hi90 * fallback_ratio
        )
        return round(float(lo[0]), 2), round(float(hi[0]), 2)

    if method == "rolling_log":
        log_errs = cal.get("log_abs_errors")
        if log_errs is not None and len(log_errs) > 0:
            arr = np.asarray(log_errs, dtype=float)
            if np.any(np.isfinite(arr)):
                q_log = _finite_sample_quantile(arr, alpha=alpha)
                lo, hi = apply_log_conformal_interval(y_pred, q_log)
                return round(float(lo[0]), 2), round(float(hi[0]), 2)

        lo, hi = apply_log_conformal_interval(y_pred, q90 * fallback_ratio)
        return round(float(lo[0]), 2), round(float(hi[0]), 2)

    abs_errs = cal.get("abs_errors")
    if abs_errs is not None and len(abs_errs) > 0:
        arr = np.asarray(abs_errs, dtype=float)
        if np.any(np.isfinite(arr)):
            q = _finite_sample_quantile(arr, alpha=alpha)
            lo, hi = apply_conformal_interval(y_pred, q)
            return round(float(lo[0]), 2), round(float(hi[0]), 2)

    lo, hi = apply_conformal_interval(y_pred, q90 * fallback_ratio)
    return round(float(lo[0]), 2), round(float(hi[0]), 2)


def generate_live_forecast(
    db: Session,
    station_id: int,
    horizon_hours: int = 24,
    log_to_db: bool = True,
) -> dict:
    station = db.scalar(
        select(Station).where(Station.id == station_id, Station.is_active.is_(True))
    )
    if not station:
        raise LookupError(f"Active station {station_id} not found.")

    active_model = db.scalar(
        select(ModelRegistry).where(
            ModelRegistry.station_id == station_id,
            ModelRegistry.horizon_hours == horizon_hours,
            ModelRegistry.is_active.is_(True),
        )
    )
    if not active_model:
        raise LookupError(
            f"No active model for station {station_id} (horizon={horizon_hours}h)."
        )

    raw_df = load_station_series(station_id, include_forecast_weather=True)
    feat = build_feature_matrix(raw_df, horizon_hours=horizon_hours)
    latest = get_latest_inference_row(feat)

    bundle = load_artifact(active_model.artifact_path)
    y_pred = predict_with_mode(
        bundle["model"],
        latest[FEATURE_COLS],
        latest["seasonal_naive_pred"].to_numpy(),
        bundle["target_mode"],
    )
    method = bundle.get("conformal_method", "static")
    q90 = float(bundle.get("conformal_q90", active_model.conformal_q90))

    if method == "rolling_log_asym":
        q_lo = float(bundle["conformal_q90_lo"])
        q_hi = float(bundle["conformal_q90_hi"])
        lo, hi = apply_asym_log_conformal_interval(y_pred, q_lo, q_hi)
    elif method == "rolling_log":
        lo, hi = apply_log_conformal_interval(y_pred, q90)
    else:
        lo, hi = apply_conformal_interval(y_pred, q90)

    lo_50, hi_50 = _compute_band(
        bundle, y_pred, method, q90, alpha=0.50, fallback_ratio=_RATIO_50_FROM_90
    )
    lo_20, hi_20 = _compute_band(
        bundle, y_pred, method, q90, alpha=0.80, fallback_ratio=_RATIO_20_FROM_90
    )

    pred_val = round(float(y_pred[0]), 2)
    lo_90_val = round(float(lo[0]), 2)
    hi_90_val = round(float(hi[0]), 2)
    origin_at = latest.index[0].to_pydatetime()
    target_at = latest["target_at"].iloc[0].to_pydatetime()

    logged_id = None
    if log_to_db:
        # Temporarily store 50% bounds in lower_90/upper_90 until the
        # multi-pollutant Alembic migration renames those columns.
        entry = ForecastLog(
            station_id=station_id,
            model_registry_id=active_model.id,
            horizon_hours=horizon_hours,
            issued_at=datetime.now(timezone.utc),
            target_at=target_at,
            predicted_pm25=pred_val,
            lower_90=lo_20,
            upper_90=hi_20,
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)
        logged_id = entry.id

    return {
        "station_id": station.id,
        "city": station.city,
        "horizon_hours": horizon_hours,
        "origin_at": origin_at,
        "target_at": target_at,
        "predicted_pm25": pred_val,
        "lower_90": lo_90_val,
        "upper_90": hi_90_val,
        "lower_50": lo_50,
        "upper_50": hi_50,
        "lower_20": lo_20,
        "upper_20": hi_20,
        "conformal_q90": round(q90, 2),
        "conformal_method": method,
        "aqi_category": pm25_to_cpcb_category(pred_val),
        "model_name": active_model.model_name,
        "model_version": active_model.version,
        "logged_id": logged_id,
    }