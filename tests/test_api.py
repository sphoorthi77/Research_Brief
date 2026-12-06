"""Tests for FastAPI endpoints, security checks, and API error handling."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_frontend_and_health_endpoints():
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Research Brief Generator" in r_index.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["input_pdf_files"] == 10
    assert "groq_configured" in data
    # Security: never expose API key in health response
    assert "GROQ_API_KEY" not in str(data)
    assert "api_key" not in data


def test_pdf_serving_and_traversal_protection():
    r_ok = client.get("/api/pdfs/April-2026-India-Development-Update.pdf")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "application/pdf"

    r_bad = client.get("/api/pdfs/..%2F..%2FREADME.md")
    assert r_bad.status_code in (400, 404)


def test_research_endpoint_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("app.config.Settings.is_groq_configured", lambda self: False)
    r = client.post(
        "/api/research",
        json={
            "topic": "Indian Banking Sector",
            "geography": "India",
            "period": "Latest",
            "areas_to_cover": ["Credit growth"],
        },
    )
    assert r.status_code == 400
    assert "GROQ_API_KEY" in r.json()["detail"]
