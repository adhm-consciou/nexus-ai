"""Tests for the health and readiness endpoints."""

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_returns_200_and_ok_status():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_ready_returns_200_and_ready_status():
    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["config_loaded"] is True
    assert "environment" in body
    assert "version" in body
