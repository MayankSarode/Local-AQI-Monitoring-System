from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.schemas import ForecastPoint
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