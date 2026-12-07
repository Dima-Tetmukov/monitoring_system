from fastapi.testclient import TestClient

from app.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_dashboard():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Панель мониторинга" in response.text


def test_models_page():
    with TestClient(app) as client:
        response = client.get("/models")
        assert response.status_code == 200
        assert "Нейросетевая постобработка" in response.text
