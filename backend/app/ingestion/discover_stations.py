from datetime import datetime, timezone
import time

from openaq import OpenAQ

from app.config import settings

TARGET_CITIES: dict[str, tuple[float, float]] = {
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946)
}

PM25_PARAMETER_ID = 2
SEARCH_RADIUS_M = 25_000
MAX_AGE_HOURS = 48
MIN_HISTORY_DAYS = 180
MAX_SENSOR_CHECKS = 10

def _parse_utc(dt_obj) -> datetime | None:
    """Safely parse an OpenAQ Datetime object, dict, or ISO string into UTC."""
    if dt_obj is None:
        return None
    raw = getattr(dt_obj, "utc", None)
    if raw is None and isinstance(dt_obj, dict):
        raw = dt_obj.get("utc")
    if raw is None and isinstance(dt_obj, str):
        raw = dt_obj
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))


def _find_pm25_sensor(location):
    for sensor in getattr(location, "sensors", None) or []:
        param = getattr(sensor, "parameter", None)
        if param is not None and getattr(param, "id", None) == PM25_PARAMETER_ID:
            return sensor
    return None

def discover_for_city(
    client: OpenAQ, city: str, coords: tuple[float, float]
) -> list[dict]:
    now = datetime.now(timezone.utc)
    resp = client.locations.list(
        coordinates=coords,
        radius=SEARCH_RADIUS_M,
        parameters_id=PM25_PARAMETER_ID,
        limit=100,
    )

    preliminary = []
    for loc in resp.results:
        # Filter in Python so minor SDK kwarg differences don't break the query
        if not getattr(loc, "is_monitor", False):
            continue
        if getattr(loc, "is_mobile", False):
            continue

        pm25_sensor = _find_pm25_sensor(loc)
        if pm25_sensor is None:
            continue

        last_seen = _parse_utc(getattr(loc, "datetime_last", None))
        if last_seen is None:
            continue

        age_hours = (now - last_seen).total_seconds() / 3600
        if age_hours > MAX_AGE_HOURS:
            continue

        preliminary.append((age_hours, loc, pm25_sensor))

    preliminary.sort(key=lambda item: item[0])
    print(
        f"  Raw locations: {len(resp.results)} | "
        f"Recent stationary PM2.5 monitors: {len(preliminary)}"
    )

    candidates = []
    for _, loc, sensor in preliminary[:MAX_SENSOR_CHECKS]:
        time.sleep(0.25)  # Gentle pacing to reduce the chance of 429 rate limits
        try:
            sensor_resp = client.sensors.get(sensor.id)
            sensor_detail = sensor_resp.results[0] if sensor_resp.results else None
        except Exception as exc:
            print(f"  [warn] Skipping sensor {sensor.id} ({loc.name}): {exc}")
            continue

        if sensor_detail is None:
            continue

        first_dt = _parse_utc(getattr(sensor_detail, "datetime_first", None))
        last_dt = _parse_utc(getattr(sensor_detail, "datetime_last", None))
        if first_dt is None or last_dt is None:
            continue

        sensor_age_hours = (now - last_dt).total_seconds() / 3600
        history_days = (last_dt - first_dt).days
        if sensor_age_hours > MAX_AGE_HOURS or history_days < MIN_HISTORY_DAYS:
            continue

        coverage = getattr(sensor_detail, "coverage", None)
        pct_coverage = (
            getattr(coverage, "percent_coverage", None) if coverage else None
        )
        if pct_coverage is None and coverage is not None:
            pct_coverage = getattr(coverage, "percent_complete", None)

        candidates.append(
            {
                "id": loc.id,
                "pm25_sensor_id": sensor.id,
                "name": loc.name,
                "city": city,
                "latitude": loc.coordinates.latitude,
                "longitude": loc.coordinates.longitude,
                "history_days": history_days,
                "age_hours": round(sensor_age_hours, 1),
                "coverage_pct": pct_coverage,
                "first_utc": first_dt.strftime("%Y-%m-%d"),
                "last_utc": last_dt.strftime("%Y-%m-%d %H:%M"),
            }
        )

    candidates.sort(
        key=lambda c: (
            -(c["coverage_pct"] if c["coverage_pct"] is not None else -1),
            c["age_hours"],
        )
    )
    return candidates
    
def main() -> None:
    key = settings.openaq_api_key.strip()
    if not key or "your_" in key or "paste_" in key:
        raise SystemExit(
            "Put a real OPENAQ_API_KEY in your root .env file before running discovery."
        )

    with OpenAQ(api_key=key) as client:
        for city, coords in TARGET_CITIES.items():
            print(f"\n=== {city} (radius {SEARCH_RADIUS_M // 1000} km) ===")
            try:
                candidates = discover_for_city(client, city, coords)
            except Exception as exc:
                print(f"  [error] Failed querying {city}: {exc}")
                continue

            if not candidates:
                print("  No monitors passed all filters.")
                print("  Tip: try raising MAX_AGE_HOURS or lowering MIN_HISTORY_DAYS.")
                continue

            for c in candidates[:5]:
                cov = (
                    f"{c['coverage_pct']:.1f}%"
                    if c["coverage_pct"] is not None
                    else "n/a"
                )
                print(
                    f"  loc_id={c['id']} | sensor_id={c['pm25_sensor_id']} | "
                    f"age={c['age_hours']}h | days={c['history_days']} | cov={cov} | "
                    f"{c['name']} ({c['latitude']:.4f}, {c['longitude']:.4f})"
                )


if __name__ == "__main__":
    main()