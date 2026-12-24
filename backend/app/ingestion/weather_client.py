import argparse
from datetime import datetime, timedelta, timezone
import time

import httpx
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.db.models import Station, WeatherReading
from app.db.session import SessionLocal

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
MAX_RETRIES = 3


def _get_json_with_retry(client: httpx.Client, url: str, params: dict) -> dict:
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"    [retry] {url} ({exc}); sleeping {wait}s")
            time.sleep(wait)


def _parse_hourly_payload(
    station_id: int,
    payload: dict,
    now_utc: datetime,
    force_observed: bool,
) -> dict[datetime, dict]:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    hums = hourly.get("relative_humidity_2m") or []
    winds = hourly.get("wind_speed_10m") or []
    precs = hourly.get("precipitation") or []

    parsed: dict[datetime, dict] = {}
    for idx, t_str in enumerate(times):
        ts = datetime.fromisoformat(t_str).replace(tzinfo=timezone.utc)
        is_fc = False if force_observed else (ts > now_utc)
        parsed[ts] = {
            "station_id": station_id,
            "recorded_at": ts,
            "temperature_c": temps[idx] if idx < len(temps) else None,
            "relative_humidity": hums[idx] if idx < len(hums) else None,
            "wind_speed_kmh": winds[idx] if idx < len(winds) else None,
            "precipitation_mm": precs[idx] if idx < len(precs) else None,
            "is_forecast": is_fc,
        }
    return parsed


def upsert_weather(rows_by_ts: dict[datetime, dict]) -> int:
    if not rows_by_ts:
        return 0
    rows = list(rows_by_ts.values())
    affected = 0
    with SessionLocal() as db:
        for i in range(0, len(rows), 1000):
            batch = rows[i : i + 1000]
            stmt = insert(WeatherReading).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["station_id", "recorded_at"],
                set_={
                    "temperature_c": stmt.excluded.temperature_c,
                    "relative_humidity": stmt.excluded.relative_humidity,
                    "wind_speed_kmh": stmt.excluded.wind_speed_kmh,
                    "precipitation_mm": stmt.excluded.precipitation_mm,
                    "is_forecast": stmt.excluded.is_forecast,
                },
                where=(
                    WeatherReading.is_forecast.is_(True)
                    | stmt.excluded.is_forecast.is_(False)
                ),
            )
            result = db.execute(stmt)
            if result.rowcount and result.rowcount > 0:
                affected += result.rowcount
        db.commit()
    return affected


def ingest_all(days: int) -> None:
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    archive_end = (now_utc - timedelta(days=5)).date()
    archive_start = (now_utc - timedelta(days=days)).date()

    with SessionLocal() as db:
        stations = list(
            db.scalars(select(Station).where(Station.is_active.is_(True))).all()
        )
    if not stations:
        raise SystemExit("No active stations found. Run seed_stations first.")

    print(
        f"Ingesting Open-Meteo weather (days={days} + 72h forecast) "
        f"for {len(stations)} stations..."
    )

    with httpx.Client(timeout=30.0) as client:
        for st in stations:
            combined: dict[datetime, dict] = {}
            try:
                # 1. Recent observed + 72h future forecast
                fc_payload = _get_json_with_retry(
                    client,
                    FORECAST_URL,
                    {
                        "latitude": st.latitude,
                        "longitude": st.longitude,
                        "hourly": HOURLY_VARS,
                        "past_days": min(days, 10),
                        "forecast_days": 4,
                        "timezone": "UTC",
                    },
                )
                combined.update(
                    _parse_hourly_payload(st.id, fc_payload, now_utc, force_observed=False)
                )

                # 2. Historical archive (overrides overlap with observed/reanalysis data)
                if archive_start <= archive_end:
                    arch_payload = _get_json_with_retry(
                        client,
                        ARCHIVE_URL,
                        {
                            "latitude": st.latitude,
                            "longitude": st.longitude,
                            "start_date": archive_start.isoformat(),
                            "end_date": archive_end.isoformat(),
                            "hourly": HOURLY_VARS,
                            "timezone": "UTC",
                        },
                    )
                    combined.update(
                        _parse_hourly_payload(
                            st.id, arch_payload, now_utc, force_observed=True
                        )
                    )

                affected = upsert_weather(combined)
                fc_count = sum(1 for r in combined.values() if r["is_forecast"])
                print(
                    f"  [{st.id}] {st.name}: fetched={len(combined)} "
                    f"(forecast_hrs={fc_count}) | upserted={affected}"
                )
                time.sleep(0.2)
            except Exception as exc:
                print(f"  [error] [{st.id}] {st.name}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=180)
    args = parser.parse_args()
    ingest_all(args.days)