from datetime import datetime, timedelta, timezone
import hmac

import jwt
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import ModelRegistry
from app.db.session import get_db
from app.ml.train import train_and_gate_station
from app.services.cache import cache_invalidate_prefix

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])
bearer_scheme = HTTPBearer()
ALGORITHM = "HS256"


class LoginRequest(BaseModel):
    username: str
    password: str


def require_admin(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> str:
    try:
        payload = jwt.decode(
            creds.credentials, settings.jwt_secret, algorithms=[ALGORITHM]
        )
        return str(payload["sub"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        ) from exc


@router.post("/login")
def login(body: LoginRequest):
    user_ok = hmac.compare_digest(body.username, settings.admin_username)
    pass_ok = hmac.compare_digest(body.password, settings.admin_password)
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    exp = datetime.now(timezone.utc) + timedelta(hours=12)
    token = jwt.encode(
        {"sub": body.username, "exp": exp}, settings.jwt_secret, algorithm=ALGORITHM
    )
    return {"access_token": token, "token_type": "bearer"}


@router.get("/models/{station_id}")
def list_station_models(
    station_id: int,
    db: Session = Depends(get_db),
    _: str = Depends(require_admin),
):
    rows = list(
        db.scalars(
            select(ModelRegistry)
            .where(ModelRegistry.station_id == station_id)
            .order_by(ModelRegistry.id.desc())
        ).all()
    )
    return [
        {
            "version": r.version,
            "model_name": r.model_name,
            "horizon_hours": r.horizon_hours,
            "mae": r.mae,
            "baseline_mae": r.baseline_mae,
            "conformal_q90": r.conformal_q90,
            "is_active": r.is_active,
        }
        for r in rows
    ]


@router.post("/models/{station_id}/{version}/activate")
def activate_model_version(
    station_id: int,
    version: str,
    db: Session = Depends(get_db),
    _: str = Depends(require_admin),
):
    target = db.scalar(
        select(ModelRegistry).where(
            ModelRegistry.station_id == station_id,
            ModelRegistry.version == version,
        )
    )
    if not target:
        raise HTTPException(status_code=404, detail="Model version not found")

    current_active = db.scalar(
        select(ModelRegistry).where(
            ModelRegistry.station_id == station_id,
            ModelRegistry.horizon_hours == target.horizon_hours,
            ModelRegistry.is_active.is_(True),
        )
    )
    if current_active and current_active.id != target.id:
        current_active.is_active = False
        db.flush()

    target.is_active = True
    db.commit()
    cache_invalidate_prefix(f"forecast:{station_id}:")
    return {"station_id": station_id, "active_version": target.version}


@router.post("/retrain/{station_id}")
def trigger_retrain(
    station_id: int,
    background_tasks: BackgroundTasks,
    horizon_hours: int = 24,
    _: str = Depends(require_admin),
):
    background_tasks.add_task(train_and_gate_station, station_id, horizon_hours)
    return {
        "status": "scheduled",
        "station_id": station_id,
        "horizon_hours": horizon_hours,
    }