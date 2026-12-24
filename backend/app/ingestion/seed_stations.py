from sqlalchemy.dialects.postgresql import insert

from app.db.models import Station
from app.db.session import SessionLocal

SEED_STATIONS = [
    {
        "id": 8039,
        "pm25_sensor_id": 23320,
        "name": "Mumbai",
        "city": "Mumbai",
        "latitude": 19.0728,
        "longitude": 72.8826,
        "is_active": True,
    },
    # {
    #     "id": 6959,
    #     "pm25_sensor_id": 12236435,
    #     "name": "Siddharth Nagar-Worli, Mumbai - IITM",
    #     "city": "Mumbai",
    #     "latitude": 19.0001,
    #     "longitude": 72.8140,
    #     "is_active": True,
    # },
    {
        "id": 8118,
        "pm25_sensor_id": 23534,
        "name": "New Delhi",
        "city": "Delhi",
        "latitude": 28.6358,
        "longitude": 77.2245,
        "is_active": True,
    },
    # {
    #     "id": 5610,
    #     "pm25_sensor_id": 12234690,
    #     "name": "North Campus, DU, Delhi - IMD",
    #     "city": "Delhi",
    #     "latitude": 28.6574,
    #     "longitude": 77.1585,
    #     "is_active": True,
    # },
    {
        "id": 6983,
        "pm25_sensor_id": 12235258,
        "name": "Hombegowda Nagar, Bengaluru - KSPCB",
        "city": "Bengaluru",
        "latitude": 12.9385,
        "longitude": 77.5901,
        "is_active": True,
    },
]


def seed() -> None:
    with SessionLocal() as db:
        stmt = insert(Station).values(SEED_STATIONS)
        stmt = stmt.on_conflict_do_update(
            index_elements=["id"],
            set_={
                "pm25_sensor_id": stmt.excluded.pm25_sensor_id,
                "name": stmt.excluded.name,
                "city": stmt.excluded.city,
                "latitude": stmt.excluded.latitude,
                "longitude": stmt.excluded.longitude,
                "is_active": stmt.excluded.is_active,
            },
        )
        db.execute(stmt)
        db.commit()
    print(f"Upserted {len(SEED_STATIONS)} stations.")


if __name__ == "__main__":
    seed()