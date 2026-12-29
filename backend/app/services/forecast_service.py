from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ForecastLog, ModelRegistry, Station
from app.ml.conformal import apply_conformal_interval
from app.ml.data import load_station_series
from app.ml.evaluate import predict_with_mode
from app.ml.features import FEATURE_COLS, build_feature_matrix, get_latest_inference_row
from app.ml.train import load_artifact 
from app.ml.conformal import apply_conformal_interval, apply_log_conformal_interval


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

    raw_df = load_station_series(station_id)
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
    if method == "rolling_log":
        lo, hi = apply_log_conformal_interval(y_pred, q90)
    else:
        lo, hi = apply_conformal_interval(y_pred, q90)

    pred_val = round(float(y_pred[0]), 2)
    lo_val = round(float(lo[0]), 2)
    hi_val = round(float(hi[0]), 2)
    origin_at = latest.index[0].to_pydatetime()
    target_at = latest["target_at"].iloc[0].to_pydatetime()

    logged_id = None
    if log_to_db:
        entry = ForecastLog(
            station_id=station_id,
            model_registry_id=active_model.id,
            horizon_hours=horizon_hours,
            issued_at=datetime.now(timezone.utc),
            target_at=target_at,
            predicted_pm25=pred_val,
            lower_90=lo_val,
            upper_90=hi_val,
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
        "lower_90": lo_val,
        "upper_90": hi_val,
        "conformal_q90": round(q90, 2),
        "conformal_method": bundle.get("conformal_method", "static"),
        "aqi_category": pm25_to_cpcb_category(pred_val),
        "model_name": active_model.model_name,
        "model_version": active_model.version,
        "logged_id": logged_id,
    }