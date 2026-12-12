"""Verify the hosted reviewer's normal paths using the baseline and no providers."""

from fastapi.testclient import TestClient

from agent import server


def test_hosted_review(monkeypatch):
    monkeypatch.setattr(server, "PUBLIC_DEMO", True)
    monkeypatch.setenv("GEMINI_API_KEY", "provider-must-stay-disabled")
    monkeypatch.setenv("GROQ_API_KEY", "provider-must-stay-disabled")
    with TestClient(server.app) as client:
        health = client.get("/api/health").json()
        assert client.get("/").status_code == 200
        assert health["public_demo"] and health["catalog_products"] == 20
        assert health["providers"]["active_chain"] == [] and not health["can_rebuild"]
        assert client.get("/api/catalog.xlsx").content == server.OUTPUT_XLSX.read_bytes()
        assert client.get("/api/catalog/EAC-2100").json()["found"]
        assert client.get("/api/eval/metrics").json()["latest_scorecard"]["passed_cases"] == 24
        for path in ("/api/traces", "/api/traces/1", "/api/feedback", "/api/ingest/uploads"):
            assert client.get(path).status_code == 404
        for path in ("/api/ingest/upload", "/api/ingest/rescan", "/api/eval/run"):
            assert client.post(path, json={}).status_code == 404

        first = client.post("/api/chat", json={"message": "I need a computer for a railway application."}).json()
        followup = {"message": "Four GMSL2 cameras, 24 V and yes.", "previous_trace_id": first["trace_id"]}
        assert first["needs_clarification"]
        assert client.post("/api/chat", json=followup).status_code == 409
        followup["previous_trace_token"] = "wrong"
        assert client.post("/api/chat", json=followup).status_code == 409
        followup["previous_trace_token"] = first["trace_token"]
        result = client.post("/api/chat", json=followup).json()
        assert result["matched_products"] == ["EAC-2100"]
        assert result["active_provider"] == "deterministic-offline"
