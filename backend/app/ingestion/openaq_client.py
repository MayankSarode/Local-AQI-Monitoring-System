import argparse
from datetime import datetime, timedelta, timezone
import math
import time

from openaq import OpenAQ
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.config import settings
from app.db.models import AirQualityReading, Station
from app.db.session import SessionLocal

CHUNK_DAYS = 30
PAGE_LIMIT = 1000
MAX_PAGES_PER_CHUNK = 10
REQUEST_DELAY_S = 0.25
MAX_RETRIES = 3


def _parse_utc(dt_obj) -> datetime | None:
    if dt_obj is None:
        return None
    raw = getattr(dt_obj, "utc", None)
    if raw is None and isinstance(dt_obj, dict):
        raw = dt_obj.get("utc")
    if raw is None and isinstance(dt_obj, str):
        raw = dt_obj
    if not raw:
        return None
    dt = (
        raw
        if isinstance(raw, datetime)
        else datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def _extract_timestamp(measurement) -> datetime | None:
    period = getattr(measurement, "period", None)
    if period is None:
        return None
    dt_to = getattr(period, "datetime_to", None)
    if dt_to is None and isinstance(period, dict):
        dt_to = period.get("datetime_to")
    ts = _parse_utc(dt_to)
    if ts is not None:
        return ts
    dt_from = getattr(period, "datetime_from", None)
    if dt_from is None and isinstance(period, dict):
        dt_from = period.get("datetime_from")
    return _parse_utc(dt_from)


def _fetch_page_with_retry(
    client: OpenAQ,
    sensor_id: int,
    start_iso: str,
    end_iso: str,
    page: int,
):
    for attempt in range(MAX_RETRIES):
        try:
            time.sleep(REQUEST_DELAY_S)
            return client.measurements.list(
                sensors_id=sensor_id,
                data="hours",
                datetime_from=start_iso,
                datetime_to=end_iso,
                limit=PAGE_LIMIT,
                page=page,
            )
        except Exception as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"    [retry] sensor={sensor_id} page={page} ({exc}); sleeping {wait}s")
            time.sleep(wait)


def fetch_hourly_pm25(
    client: OpenAQ,
    sensor_id: int,
    start_dt: datetime,
    end_dt: datetime,
) -> tuple[dict[datetime, float], int, int]:
    readings: dict[datetime, float] = {}
    skipped_invalid = 0
    negative_count = 0

    chunk_start = start_dt
    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), end_dt)
        start_iso = chunk_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ")

        for page in range(1, MAX_PAGES_PER_CHUNK + 1):
            resp = _fetch_page_with_retry(client, sensor_id, start_iso, end_iso, page)
            results = getattr(resp, "results", None) or []
            if not results:
                break

            for m in results:
                val = getattr(m, "value", None)
                ts = _extract_timestamp(m)
                if val is None or ts is None:
                    skipped_invalid += 1
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    skipped_invalid += 1
                    continue
                if not math.isfinite(fval):
                    skipped_invalid += 1
                    continue
                if fval < 0:
                    negative_count += 1
                readings[ts] = fval

            if len(results) < PAGE_LIMIT:
                break

        chunk_start = chunk_end

    return readings, skipped_invalid, negative_count


def upsert_readings(station_id: int, readings: dict[datetime, float]) -> int:
    if not readings:
        return 0
    rows = [
        {"station_id": station_id, "recorded_at": ts, "pm25": val}
        for ts, val in readings.items()
    ]
    inserted = 0
    with SessionLocal() as db:
        for i in range(0, len(rows), 1000):
            batch = rows[i : i + 1000]
            stmt = (
                insert(AirQualityReading)
                .values(batch)
                .on_conflict_do_nothing(index_elements=["station_id", "recorded_at"])
            )
            result = db.execute(stmt)
            if result.rowcount and result.rowcount > 0:
                inserted += result.rowcount
        db.commit()
    return inserted


def ingest_all(days: int) -> None:
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    with SessionLocal() as db:
        stations = list(
            db.scalars(select(Station).where(Station.is_active.is_(True))).all()
        )
    if not stations:
        raise SystemExit("No active stations found. Run seed_stations first.")

    print(
        f"Ingesting OpenAQ hourly PM2.5 ({start_dt:%Y-%m-%d %H:%M}Z "
        f"-> {end_dt:%Y-%m-%d %H:%M}Z) for {len(stations)} stations..."
    )

    with OpenAQ(api_key=settings.openaq_api_key.strip()) as client:
        for st in stations:
            try:
                readings, skipped, neg = fetch_hourly_pm25(
                    client, st.pm25_sensor_id, start_dt, end_dt
                )
                inserted = upsert_readings(st.id, readings)
                print(
                    f"  [{st.id}] {st.name}: fetched={len(readings)} | "
                    f"inserted={inserted} | skipped={skipped} | negative={neg}"
                )
            except Exception as exc:
                print(f"  [error] [{st.id}] {st.name}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=180)
    args = parser.parse_args()
    ingest_all(args.days)