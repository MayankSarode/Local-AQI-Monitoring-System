from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, select
from app.api.schemas import ForecastPoint, ForecastHistoryItem, ForecastHistoryResponse
from app.db.models import ForecastLog
from app.db.session import get_db
from app.services.cache import cache_get, cache_set
from app.services.forecast_service import generate_live_forecast

router = APIRouter(prefix="/api/v1/forecasts", tags=["forecasts"])


@router.get("/{station_id}", response_model=ForecastPoint)
def get_station_forecast(
    station_id: int,
    horizon_hours: int = Query(default=24, ge=1, le=72),
    log: bool = Query(default=True, description="Save forecast to forecast_logs"),
    db: Session = Depends(get_db),
):
    cache_key = f"forecast:{station_id}:{horizon_hours}"
    if not log:
        cached = cache_get(cache_key)
        if cached is not None:
            return cached

    try:
        result = generate_live_forecast(
            db, station_id=station_id, horizon_hours=horizon_hours, log_to_db=log
        )
        cache_set(cache_key, result, ttl_seconds=300)
        return result
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    
def _pm25_category(val: float) -> str:
    """CPCB PM2.5 24h-equivalent category labels."""
    if val <= 30:
        return "Good"
    if val <= 60:
        return "Satisfactory"
    if val <= 90:
        return "Moderate"
    if val <= 120:
        return "Poor"
    if val <= 250:
        return "Very Poor"
    return "Severe"


@router.get("/{station_id}/history", response_model=ForecastHistoryResponse)
def get_forecast_history(
    station_id: int,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    rows = list(
        db.scalars(
            select(ForecastLog)
            .where(ForecastLog.station_id == station_id)
            .order_by(desc(ForecastLog.target_at))
            .limit(limit)
        ).all()
    )

    items: list[ForecastHistoryItem] = []
    errors: list[float] = []
    hits = 0

    for r in rows:
        pred = float(r.predicted_pm25)
        lo = float(r.lower_90)
        hi = float(r.upper_90)
        actual = float(r.actual_pm25) if r.actual_pm25 is not None else None

        abs_err: float | None = None
        in_band: bool | None = None
        actual_cat: str | None = None

        if actual is not None:
            abs_err = round(abs(actual - pred), 2)
            in_band = bool(lo <= actual <= hi)
            actual_cat = _pm25_category(actual)
            errors.append(abs_err)
            if in_band:
                hits += 1

        items.append(
            ForecastHistoryItem(
                id=r.id,
                station_id=r.station_id,
                horizon_hours=r.horizon_hours,
                origin_at=r.issued_at,
                target_at=r.target_at,
                predicted_pm25=round(pred, 2),
                lower_90=round(lo, 2),
                upper_90=round(hi, 2),
                actual_pm25=round(actual, 2) if actual is not None else None,
                abs_error=abs_err,
                within_band=in_band,
                predicted_aqi_category=_pm25_category(pred),
                actual_aqi_category=actual_cat,
                model_version=getattr(r, "model_version", None),
            )
        )

    matched = len(errors)
    pending = len(items) - matched
    live_mae = round(sum(errors) / matched, 2) if matched > 0 else None
    cov_pct = round(100.0 * hits / matched, 1) if matched > 0 else None

    return ForecastHistoryResponse(
        station_id=station_id,
        total_logged=len(items),
        matched_count=matched,
        pending_count=pending,
        live_mae=live_mae,
        band_coverage_pct=cov_pct,
        items=items,
    )