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