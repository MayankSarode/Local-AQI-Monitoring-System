from datetime import datetime
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
    text,
    UniqueConstraint,
)

from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.session import Base

class Station(Base):
    __tablename__ = "stations"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pm25_sensor_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    air_readings: Mapped[list["AirQualityReading"]] = relationship(back_populates="station")
    weather_readings: Mapped[list["WeatherReading"]] = relationship(back_populates="station")
    
class AirQualityReading(Base):
    __tablename__ = "air_quality_readings"

    station_id: Mapped[int] = mapped_column(
        ForeignKey("stations.id", ondelete="CASCADE"), primary_key=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    pm25: Mapped[float] = mapped_column(Float, nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    station: Mapped["Station"] = relationship(back_populates="air_readings")

    __table_args__ = (
        Index("ix_aq_recorded_at", "recorded_at"),
    )


class WeatherReading(Base):
    __tablename__ = "weather_readings"

    station_id: Mapped[int] = mapped_column(
        ForeignKey("stations.id", ondelete="CASCADE"), primary_key=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    temperature_c: Mapped[float | None] = mapped_column(Float)
    relative_humidity: Mapped[float | None] = mapped_column(Float)
    wind_speed_kmh: Mapped[float | None] = mapped_column(Float)
    precipitation_mm: Mapped[float | None] = mapped_column(Float)
    is_forecast: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    station: Mapped["Station"] = relationship(back_populates="weather_readings")

    __table_args__ = (
        Index("ix_weather_recorded_at", "recorded_at"),
    )
    
class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    station_id: Mapped[int] = mapped_column(
        ForeignKey("stations.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    horizon_hours: Mapped[int] = mapped_column(Integer, default=24, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    mase: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_mae: Mapped[float] = mapped_column(Float, nullable=False)
    conformal_q90: Mapped[float] = mapped_column(Float, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notes: Mapped[str | None] = mapped_column(String(500))

    __table_args__ = (
        UniqueConstraint(
            "station_id", "version", name="uq_model_registry_station_version"
        ),
        Index(
            "uq_active_model_per_station_horizon",
            "station_id",
            "horizon_hours",
            unique=True,
            postgresql_where=text("is_active = true"),
        ),
    )


class ForecastLog(Base):
    __tablename__ = "forecast_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    station_id: Mapped[int] = mapped_column(
        ForeignKey("stations.id", ondelete="CASCADE"), nullable=False
    )
    model_registry_id: Mapped[int] = mapped_column(
        ForeignKey("model_registry.id", ondelete="CASCADE"), nullable=False
    )
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    target_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    horizon_hours: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_pm25: Mapped[float] = mapped_column(Float, nullable=False)
    lower_90: Mapped[float] = mapped_column(Float, nullable=False)
    upper_90: Mapped[float] = mapped_column(Float, nullable=False)
    actual_pm25: Mapped[float | None] = mapped_column(Float)
    abs_error: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = ( 
        UniqueConstraint(
            "model_registry_id",
            "issued_at",
            "target_at",
            name="uq_forecast_log_model_origin_target",
        ),
        Index("ix_forecast_logs_station_target", "station_id", "target_at"),
    )