from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import StationOut
from app.db.models import Station
from app.db.session import get_db

from datetime import datetime, timedelta, timezone
from fastapi import Query
from app.db.models import AirQualityReading

router = APIRouter(prefix="/api/v1/stations", tags=["stations"])


@router.get("/", response_model=list[StationOut])
def list_stations(db: Session = Depends(get_db)):
    stmt = (
        select(Station)
        .where(Station.is_active.is_(True))
        .order_by(Station.city, Station.id)
    )
    return list(db.scalars(stmt).all())


@router.get("/{station_id}", response_model=StationOut)
def get_station(station_id: int, db: Session = Depends(get_db)):
    station = db.scalar(
        select(Station).where(Station.id == station_id, Station.is_active.is_(True))
    )
    if not station:
        raise HTTPException(status_code=404, detail=f"Active station {station_id} not found.")
    return station

@router.get("/{station_id}/readings")
def get_station_readings(
    station_id: int,
    hours: int = Query(default=168, ge=24, le=720),
    db: Session = Depends(get_db),
):
    station = db.scalar(
        select(Station).where(Station.id == station_id, Station.is_active.is_(True))
    )
    if not station:
        raise HTTPException(status_code=404, detail=f"Active station {station_id} not found.")

    latest_ts = db.scalar(
        select(AirQualityReading.recorded_at)
        .where(AirQualityReading.station_id == station_id)
        .order_by(AirQualityReading.recorded_at.desc())
        .limit(1)
    )
    if not latest_ts:
        return {"station_id": station_id, "readings": []}

    cutoff = latest_ts - timedelta(hours=hours)
    rows = db.execute(
        select(AirQualityReading.recorded_at, AirQualityReading.pm25)
        .where(
            AirQualityReading.station_id == station_id,
            AirQualityReading.recorded_at >= cutoff,
        )
        .order_by(AirQualityReading.recorded_at.asc())
    ).all()

    return {
        "station_id": station_id,
        "city": station.city,
        "readings": [
            {"recorded_at": ts.isoformat(), "pm25": round(float(val), 2)}
            for ts, val in rows
            if val is not None and val >= 0
        ],
    }