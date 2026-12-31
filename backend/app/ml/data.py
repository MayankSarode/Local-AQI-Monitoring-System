import pandas as pd
from sqlalchemy import select

from app.db.models import AirQualityReading, Station, WeatherReading
from app.db.session import engine


def load_active_stations() -> list[dict]:
    stmt = (
        select(
            Station.id,
            Station.pm25_sensor_id,
            Station.name,
            Station.city,
            Station.latitude,
            Station.longitude,
        )
        .where(Station.is_active.is_(True))
        .order_by(Station.city, Station.id)
    )
    df = pd.read_sql(stmt, engine)
    return df.to_dict(orient="records")


def load_station_series(
    station_id: int,
    include_forecast_weather: bool = True,
) -> pd.DataFrame:
    """Return a continuous hourly UTC DataFrame joining PM2.5 and weather."""
    aq_stmt = (
        select(AirQualityReading.recorded_at, AirQualityReading.pm25)
        .where(AirQualityReading.station_id == station_id)
        .order_by(AirQualityReading.recorded_at)
    )
    wx_stmt = select(
        WeatherReading.recorded_at,
        WeatherReading.temperature_c,
        WeatherReading.relative_humidity,
        WeatherReading.wind_speed_kmh,
        WeatherReading.precipitation_mm,
        WeatherReading.is_forecast,
    ).where(WeatherReading.station_id == station_id)

    if not include_forecast_weather:
        wx_stmt = wx_stmt.where(WeatherReading.is_forecast.is_(False))

    wx_stmt = wx_stmt.order_by(WeatherReading.recorded_at)

    aq_df = pd.read_sql(aq_stmt, engine)
    wx_df = pd.read_sql(wx_stmt, engine)

    if aq_df.empty:
        return pd.DataFrame(
            columns=[
                "pm25",
                "temperature_c",
                "relative_humidity",
                "wind_speed_kmh",
                "precipitation_mm",
                "is_forecast",
            ],
            index=pd.DatetimeIndex([], tz="UTC", name="recorded_at"),
        )

    # Normalize to whole-hour UTC at second precision (consistent across pandas 2.x/3.x)
    aq_df["recorded_at"] = (
        pd.to_datetime(aq_df["recorded_at"], utc=True).dt.floor("h").dt.as_unit("s")
    )
    aq_df = aq_df.drop_duplicates(subset=["recorded_at"], keep="last").set_index(
        "recorded_at"
    )

    if wx_df.empty:
        wx_df = pd.DataFrame(
            columns=[
                "temperature_c",
                "relative_humidity",
                "wind_speed_kmh",
                "precipitation_mm",
                "is_forecast",
            ],
            index=pd.DatetimeIndex([], tz="UTC", name="recorded_at").as_unit("s"),
        )
    else:
        wx_df["recorded_at"] = (
            pd.to_datetime(wx_df["recorded_at"], utc=True).dt.floor("h").dt.as_unit("s")
        )
        wx_df = wx_df.drop_duplicates(subset=["recorded_at"], keep="last").set_index(
            "recorded_at"
        )
        wx_df["is_forecast"] = wx_df["is_forecast"].astype("boolean")

    # Start at first PM2.5 reading; extend through future forecast weather when included
    grid_start = aq_df.index.min()
    grid_end = (
        max(aq_df.index.max(), wx_df.index.max())
        if (include_forecast_weather and not wx_df.empty)
        else aq_df.index.max()
    )
    full_idx = pd.date_range(start=grid_start, end=grid_end, freq="h", tz="UTC").as_unit(
        "s"
    )

    out = pd.DataFrame(index=full_idx)
    out.index.name = "recorded_at"
    out = out.join(aq_df, how="left").join(wx_df, how="left")
    return out