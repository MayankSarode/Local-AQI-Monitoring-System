from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app

client = TestClient(app)


def test_health_endpoint_ok():
    mock_conn = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_conn
    mock_cm.__exit__.return_value = False

    with patch("app.main.engine.connect", return_value=mock_cm):
        res = client.get("/health")

    assert res.status_code == 200
    assert res.json() == {"status": "ok", "database": "connected"}


def test_forecast_rejects_invalid_station_id_type():
    res = client.get("/api/v1/forecasts/not-an-int?horizon_hours=24")
    assert res.status_code == 422


def test_list_stations_with_mocked_db():
    fake_station = MagicMock()
    fake_station.id = 8118
    fake_station.name = "New Delhi"
    fake_station.city = "Delhi"
    fake_station.latitude = 28.6358
    fake_station.longitude = 77.2245
    fake_station.is_active = True

    mock_db = MagicMock()
    mock_db.scalars.return_value.all.return_value = [fake_station]

    def override_get_db():
        yield mock_db

    app.dependency_overrides[get_db] = override_get_db
    try:
        res = client.get("/api/v1/stations")
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["id"] == 8118