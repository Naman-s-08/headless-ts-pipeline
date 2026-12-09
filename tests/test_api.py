"""
API tests for the headless trust & safety pipeline.

Tests the /health and /moderate endpoints using FastAPI's TestClient.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health():
    """Health endpoint should return ok and model_loaded."""
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_moderate_clean_text():
    """Clean text should return ALLOW."""
    with TestClient(app) as client:
        resp = client.post("/moderate", json={"text": "hello world"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "ALLOW"
        assert data["label"] == "non_toxic"
        assert 0.0 <= data["score"] <= 1.0
        assert data["processing_time_ms"] >= 0
        assert "request_id" in data


def test_moderate_toxic_text():
    """Toxic text should return BLOCK."""
    with TestClient(app) as client:
        resp = client.post("/moderate", json={"text": "you are an idiot"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "BLOCK"
        assert data["label"] == "toxic"
        assert data["score"] > 0.5


def test_moderate_empty_text():
    """Empty text should return 422."""
    with TestClient(app) as client:
        resp = client.post("/moderate", json={"text": ""})
        assert resp.status_code == 422


def test_moderate_missing_text():
    """Missing text field should return 422."""
    with TestClient(app) as client:
        resp = client.post("/moderate", json={})
        assert resp.status_code == 422
