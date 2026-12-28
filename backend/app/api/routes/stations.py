from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import StationOut
from app.db.models import Station
from app.db.session import get_db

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