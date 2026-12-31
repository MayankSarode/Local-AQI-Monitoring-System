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
    lower_50: float | None = None
    upper_50: float | None = None
    lower_20: float | None = None
    upper_20: float | None = None
    lower_90: float
    upper_90: float
    conformal_q90: float
    conformal_method: str
    aqi_category: str
    model_name: str
    model_version: str
    logged_id: int | None = None
    
class ForecastHistoryItem(BaseModel):
    id: int
    station_id: int
    horizon_hours: int
    origin_at: datetime
    target_at: datetime
    predicted_pm25: float
    lower_90: float
    upper_90: float
    actual_pm25: float | None = None
    abs_error: float | None = None
    within_band: bool | None = None
    predicted_aqi_category: str
    actual_aqi_category: str | None = None
    model_version: str | None = None


class ForecastHistoryResponse(BaseModel):
    station_id: int
    total_logged: int
    matched_count: int
    pending_count: int
    live_mae: float | None = None
    band_coverage_pct: float | None = None
    items: list[ForecastHistoryItem]    