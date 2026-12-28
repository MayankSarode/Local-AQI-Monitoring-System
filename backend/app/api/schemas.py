from datetime import datetime
from pydantic import BaseModel, ConfigDict


class StationOut(BaseModel):
    id: int
    pm25_sensor_id: int
    name: str
    city: str
    latitude: float
    longitude: float
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


class ForecastPoint(BaseModel):
    station_id: int
    city: str
    horizon_hours: int
    origin_at: datetime
    target_at: datetime
    predicted_pm25: float
    lower_90: float
    upper_90: float
    conformal_q90: float
    conformal_method: str
    aqi_category: str
    model_name: str
    model_version: str
    logged_id: int | None = None