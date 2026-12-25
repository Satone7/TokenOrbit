"""Smoke tests for the TokenOrbit FastAPI server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["schema_version"] == "1.0.0"


def test_schema_endpoint() -> None:
    resp = client.get("/api/v1/schema")
    assert resp.status_code == 200
    schema = resp.json()
    assert "properties" in schema
    assert "tokens" in schema["properties"]
    assert "model" in schema["properties"]


def test_sample_and_mock_endpoints() -> None:
    resp_sample = client.get("/api/v1/traces/sample")
    assert resp_sample.status_code == 200
    sample = resp_sample.json()
    assert sample["model"]["num_layers"] == 40
    assert len(sample["tokens"]) == 12

    resp_dense = client.post(
        "/api/v1/traces/mock",
        json={"adapter": "dense", "num_tokens": 3, "seed": 9},
    )
    assert resp_dense.status_code == 200
    dense = resp_dense.json()
    assert dense["model"]["is_moe"] is False
    assert len(dense["tokens"]) == 3
