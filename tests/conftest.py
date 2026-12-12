"""Keep local provider configuration, uploads, scores and traces out of test runs."""

import pytest


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    import sys

    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    server = sys.modules.get("agent.server")
    if server is not None:
        monkeypatch.setattr(server, "WORKSPACE_DIR", tmp_path / "workspace")
        monkeypatch.setattr(server, "TRACE_DB_PATH", tmp_path / "traces.sqlite")
        monkeypatch.setattr(server, "UPLOADS_DIR", tmp_path / "uploads")
        monkeypatch.setattr(server, "orchestrator", None)
