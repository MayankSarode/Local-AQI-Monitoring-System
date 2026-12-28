from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelRegistry, Station
from app.db.session import get_db
from app.ml.data import load_station_series
from app.ml.drift import check_station_drift
from app.ml.quality import run_quality_report
from app.ml.train import load_artifact

router = APIRouter(prefix="/api/v1/monitoring", tags=["monitoring"])


@router.get("/{station_id}/quality")
def get_station_quality(
    station_id: int,
    db: Session = Depends(get_db),
):
    station = db.scalar(
        select(Station).where(Station.id == station_id, Station.is_active.is_(True))
    )
    if not station:
        raise HTTPException(status_code=404, detail=f"Active station {station_id} not found.")

    raw_df = load_station_series(station_id)
    report = run_quality_report(station_id, raw_df)
    return {"station_id": station_id, "city": station.city, "quality": report}


@router.get("/{station_id}/drift")
def get_station_drift(
    station_id: int,
    horizon_hours: int = Query(default=24, ge=1, le=72),
    recent_days: int = Query(default=14, ge=3, le=90),
    db: Session = Depends(get_db),
):
    station = db.scalar(
        select(Station).where(Station.id == station_id, Station.is_active.is_(True))
    )
    if not station:
        raise HTTPException(status_code=404, detail=f"Active station {station_id} not found.")

    active_model = db.scalar(
        select(ModelRegistry).where(
            ModelRegistry.station_id == station_id,
            ModelRegistry.horizon_hours == horizon_hours,
            ModelRegistry.is_active.is_(True),
        )
    )
    if not active_model:
        raise HTTPException(
            status_code=404,
            detail=f"No active model for station {station_id} (horizon={horizon_hours}h).",
        )

    raw_df = load_station_series(station_id)
    bundle = load_artifact(active_model.artifact_path)
    report = check_station_drift(
        station_id=station_id,
        raw_df=raw_df,
        reference_data=bundle["reference_data"],
        baseline_mae=active_model.mae,
        recent_days=recent_days,
    )
    return {
        "station_id": station_id,
        "city": station.city,
        "model_version": active_model.version,
        "drift": report,
    }