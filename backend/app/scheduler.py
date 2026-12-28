import logging
from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import select

from app.db.models import AirQualityReading, ForecastLog, Station
from app.db.session import SessionLocal
from app.ingestion.openaq_client import ingest_all as ingest_openaq
from app.ingestion.weather_client import ingest_all as ingest_weather
from app.services.forecast_service import generate_live_forecast

logger = logging.getLogger(__name__)
scheduler = BackgroundScheduler(timezone="UTC")


def backfill_forecast_actuals() -> int:
    """Fill actual_pm25 and abs_error on matured forecast_logs rows."""
    updated = 0
    with SessionLocal() as db:
        pending = list(
            db.scalars(
                select(ForecastLog).where(ForecastLog.actual_pm25.is_(None))
            ).all()
        )
        for row in pending:
            actual = db.scalar(
                select(AirQualityReading.pm25).where(
                    AirQualityReading.station_id == row.station_id,
                    AirQualityReading.recorded_at == row.target_at,
                )
            )
            if actual is not None and actual >= 0:
                row.actual_pm25 = float(actual)
                row.abs_error = round(abs(float(actual) - row.predicted_pm25), 2)
                updated += 1
        if updated:
            db.commit()
    return updated


def hourly_pipeline_job() -> None:
    logger.info("Running scheduled hourly AQI pipeline...")
    try:
        ingest_openaq(days=2)
    except Exception as exc:
        logger.exception("OpenAQ ingestion failed: %s", exc)

    try:
        ingest_weather(days=2)
    except Exception as exc:
        logger.exception("Weather ingestion failed: %s", exc)

    try:
        matched = backfill_forecast_actuals()
        logger.info("Backfilled %d matured forecast_logs rows.", matched)
    except Exception as exc:
        logger.exception("Forecast actuals backfill failed: %s", exc)

    with SessionLocal() as db:
        station_ids = list(
            db.scalars(select(Station.id).where(Station.is_active.is_(True))).all()
        )
        for sid in station_ids:
            try:
                generate_live_forecast(db, station_id=sid, horizon_hours=24, log_to_db=True)
            except Exception as exc:
                logger.exception("Live forecast failed for station %s: %s", sid, exc)


def start_scheduler() -> None:
    if scheduler.running:
        return
    scheduler.add_job(
        hourly_pipeline_job,
        trigger="interval",
        hours=1,
        id="hourly_aqi_pipeline",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    scheduler.start()
    logger.info("APScheduler started (hourly_aqi_pipeline).")


def stop_scheduler() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("APScheduler stopped.")