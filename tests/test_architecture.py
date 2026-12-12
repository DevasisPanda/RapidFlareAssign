"""Regression cases from the pre-sales architecture review. All tests run locally."""
import asyncio
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import agent.server as server
from agent.catalog_tools import CatalogToolkit
from agent.guardrails import apply_safety_post_guardrails
from src.models import ExtractedDatasheet, ProseExtraction, RawSpecRow
from src.normalizer import normalize_datasheets

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("query, expected", [
    ("Which Active systems have PoE, CAN, 5G and at least four PoE ports?", []),
    ("Which Active systems have PoE and CAN and eight GMSL2 camera inputs?", []),
    ("Which Active systems have PoE and CAN and four GMSL2 camera inputs?", ["EAC-2100"]),
    ("Recommend an Active railway system with four GMSL2 cameras, EN50155 and 72 V DC input.", []),
    ("Recommend an Active railway system with four GMSL2 cameras, EN50155 and 24 V DC input.", ["EAC-2100"]),
    ("Which developer kit delivers at least 3,000 FP4 TFLOPS?", []),
    ("Which developer kit delivers at least 2070 FP4 TFLOPS?", ["IGX Thor Developer Kit Mini"]),
    ("Which Active systems have 2 PoE ports, CAN, 5G and 12–24 V DC input?", ["AIB-MN33-S1", "EAC-2100"]),
    ("Which Active systems have PoE, CAN, 5G and 24–48 V DC input?", ["EAC-2100"]),
    ("Which Active systems have PoE, CAN, 5G and 24–48 V DC input at -20 to +75 C?", []),
    ("Can the EAC-2100 handle a 72 V DC input?", []),
    ("Which Active systems have 8 GB RAM and 4 GMSL2 cameras?", ["EAC-2100"]),
])
def test_combined_requirements(query, expected):
    with TestClient(server.app) as client:
        result = client.post("/api/chat", json={"message": query}).json()
        assert result["matched_products"] == expected, result["answer"]
        if not expected:
            assert result["is_unanswerable"] and "no confirmed" in result["answer"].lower()


def test_repeated_fields_preserve_evidence_and_withhold_disputed_value():
    filename = "two-variants.pdf"
    doc = ExtractedDatasheet(
        source_file=filename, page_count=2,
        prose=ProseExtraction(source_file=filename, title="Two variants"),
        raw_rows=[
            RawSpecRow(source_file=filename, page_number=i, spec_type="Memory", attribute="Memory", raw_value=value)
            for i, value in enumerate(["8 GB", "16 GB"], 1)
        ],
    )
    products, rows, quality = normalize_datasheets([doc])
    assert products[0].memory_gb is None
    assert [r.raw_value for r in rows] == ["8 GB", "16 GB"]
    assert "conflict" in str(quality[0].layout_warnings).lower()
    doc.raw_rows[1].raw_value = "8 GB"
    products, rows, quality = normalize_datasheets([doc])
    assert products[0].memory_gb == 8 and len(rows) == 2
    assert not quality[0].layout_warnings


def test_ambiguous_variant_requires_clarification():
    toolkit = CatalogToolkit(ROOT / "output/catalog.sqlite")
    lookup = toolkit.get_product_details("T5000")
    assert not lookup["found"] and set(lookup["candidates"]) == {"IGX T5000", "Jetson AGX Thor T5000"}
    assert toolkit.get_product_details("IGX T5000")["found"]
    with TestClient(server.app) as client:
        answer = client.post("/api/chat", json={"message": "How much memory does T5000 have?"}).json()
        assert answer["is_unanswerable"] and not answer["matched_products"]
        assert "IGX T5000" in answer["answer"] and "Jetson AGX Thor T5000" in answer["answer"]


def test_field_evidence_rejects_wrong_page_value_product_and_mode():
    toolkit = CatalogToolkit(ROOT / "output/catalog.sqlite")
    products = [toolkit.get_product_details(n)["product"] for n in ("EAC-2100", "AIB-MN33-S1")]
    vecow, aetina = (p["source_file"] for p in products)
    allowed = {(f, n) for f in (vecow, aetina) for n in (1, 2)}
    for claim, valid in [
        (f"EAC-2100 has 5G [{vecow}, p.1]", False),
        (f"EAC-2100 has 5G [{vecow}, p.2]", True),
        (f"EAC-2100 has 5G [{aetina}, p.2]", False),
        (f"EAC-2100 has 4G [{vecow}, p.2]", False),
        (f"AIB-MN33-S1 delivers 117 TOPS in base mode [{aetina}, p.2]", False),
        (f"AIB-MN33-S1 delivers 117 TOPS in Super mode [{aetina}, p.2]", True),
    ]:
        _, audit = apply_safety_post_guardrails(claim, allowed, products)
        assert audit["passed"] == valid, (claim, audit)


@pytest.mark.parametrize("primary, winner", [("gemini", "groq"), ("groq", "gemini")])
def test_production_provider_chain(tmp_path, monkeypatch, primary, winner):
    """Exercise the real FallbackModel and tool loop. Stub both transports before construction."""
    from pydantic_ai.exceptions import ModelHTTPError
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.models.fallback import FallbackModel
    from agent.orchestrator import PreSalesOrchestrator

    calls = []

    async def request(model, *args, **kwargs):
        provider = "groq" if isinstance(model, GroqModel) else "gemini"
        calls.append((provider, model.model_name))
        if provider == primary:
            raise ModelHTTPError(429, model.model_name)
        if sum(p == winner for p, _ in calls) == 1:
            part = ToolCallPart(tool_name="get_product_details", args={"product_name": "EAC-2100"})
        else:
            part = TextPart('{"answer":"EAC-2100 has 5G [Vecow_EAC_2100_datasheet.pdf, p.2]",'
                            '"matched_products":["EAC-2100"]}')
        return ModelResponse(parts=[part], model_name=model.model_name,
                             provider_name="google-gla" if provider == "gemini" else "groq")

    monkeypatch.setattr(GoogleModel, "request", request)
    monkeypatch.setattr(GroqModel, "request", request)
    monkeypatch.setenv("PRIMARY_LLM_PROVIDER", primary)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-fixture")
    monkeypatch.setenv("GROQ_API_KEY", "offline-test-fixture")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    monkeypatch.setenv("GROQ_MODEL", "custom-model")
    bot = PreSalesOrchestrator(trace_db_path=tmp_path / "traces.sqlite")
    assert isinstance(bot.model, FallbackModel)
    result = asyncio.run(bot.ask("Which page shows 5G for EAC-2100?"))
    assert calls[0][0] == primary and calls[-1][0] == winner
    if primary == "gemini":
        assert calls[1] == ("gemini", "gemini-3.5-flash-lite")
    assert result["active_provider"] == winner and result["failover_triggered"]
    assert result["tools_invoked"] == ["get_product_details"]
    assert result["guardrail_audit"]["field_evidence"][0]["verified"]


def test_unexpected_application_error_is_not_a_provider_outage(tmp_path):
    from agent.orchestrator import PreSalesOrchestrator

    class Broken:
        async def run(self, *args, **kwargs):
            raise ValueError("application failure")

    bot = PreSalesOrchestrator(trace_db_path=tmp_path / "traces.sqlite")
    bot.agent = Broken()
    with pytest.raises(ValueError, match="application failure"):
        asyncio.run(bot.ask("What is EAC-2100?"))


def test_published_revision_is_immutable_and_scorecards_match(tmp_path, monkeypatch):
    import json
    import shutil
    from src.revisions import pin_catalog, verify_exports

    db = ROOT / "output/catalog.sqlite"
    book = ROOT / "output/nvidia_marketplace_catalog.xlsx"
    catalog = ROOT / "output/catalog.json"
    verify_exports(db, book, catalog)
    stale_book = tmp_path / book.name
    stale_book.write_bytes(b"interrupted export")
    with pytest.raises(ValueError, match="different builds"):
        pin_catalog(db, stale_book, catalog, tmp_path / "invalid")

    with TestClient(server.app) as client:
        initial = server.get_orchestrator()
        old_revision = initial.toolkit.revision
        old_rows = initial.toolkit.list_all_products()
        assert client.get("/api/health").json()["catalog_revision"] == old_revision
        # Emulate a later commit marker with a different database identity.
        workspace = server.WORKSPACE_DIR
        for f in (db, book, catalog):
            shutil.copyfile(f, workspace / f.name)
        with sqlite3.connect(workspace / db.name) as conn:
            conn.execute("PRAGMA user_version = 2")
        active = server.refresh_orchestrator()
        assert active.toolkit.revision != old_revision
        assert initial.toolkit.list_all_products() == old_rows
        assert initial.toolkit.sqlite_path != active.toolkit.sqlite_path
        scores = workspace / "scores"
        scores.mkdir(exist_ok=True)
        (scores / f"{active.toolkit.revision}.json").write_text(json.dumps({"catalog_revision": old_revision}))
        assert client.get("/api/eval/metrics").json()["latest_scorecard"] is None
        assert client.get("/api/catalog.xlsx").content == book.read_bytes()
        reply = client.post("/api/chat", json={"message": "Which page shows 5G on EAC-2100?"}).json()
        assert reply["execution_graph"]["catalog_revision"] == active.toolkit.revision
        conn.close()


def test_wrong_page_triggers_correction_in_the_model_loop(tmp_path):
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from agent.orchestrator import PreSalesOrchestrator
    import json
    steps = []

    def model(messages, info):
        steps.append(1)
        if len(steps) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="get_product_details", args={"product_name": "EAC-2100"})])
        page = 1 if len(steps) == 2 else 2
        return ModelResponse(parts=[TextPart(json.dumps({
            "answer": f"EAC-2100 has 5G [Vecow_EAC_2100_datasheet.pdf, p.{page}]",
            "matched_products": ["EAC-2100"],
        }))])

    bot = PreSalesOrchestrator(trace_db_path=tmp_path / "traces.sqlite", model_override=FunctionModel(model))
    reply = asyncio.run(bot.ask("Which page shows 5G on the Vecow EAC-2100?"))
    assert len(steps) == 3 and reply["execution_graph"]["nodes"][2]["validator_retries"] == 1
    assert reply["citations"] == [{"source_file": "Vecow_EAC_2100_datasheet.pdf", "page_number": 2}]


def test_no_unverified_answers_for_unsupported_inputs():
    with TestClient(server.app) as client:
        for query in ("Which Active systems have PoE, CAN and at least 12 USB ports?",
                      "Which Active systems accept 120 VAC input?",
                      "Can Vecow EAC-2100 take a 120 V AC input?",
                      "Can the EAC-2100 operate at 140 F?",
                      "Which Active systems support PoE without 5G?"):
            answer = client.post("/api/chat", json={"message": query}).json()
            assert answer["is_unanswerable"] and not answer["matched_products"], answer


def test_model_cannot_substitute_another_product_for_a_named_device(tmp_path):
    import json
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from agent.orchestrator import PreSalesOrchestrator

    def model(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="filter_products", args={"active_only": True})])
        return ModelResponse(parts=[TextPart(json.dumps({
            "answer": "No confirmed match [Vecow_EAC_2100_datasheet.pdf, p.1].",
            "matched_products": [], "is_unanswerable": True,
        }))])

    bot = PreSalesOrchestrator(trace_db_path=tmp_path / "traces.sqlite", model_override=FunctionModel(model))
    result = asyncio.run(bot.ask("Can the Vecow EAC-2100 operate from -20 to +70 °C?"))
    assert result["is_unanswerable"] and result["matched_products"] == []
    selection = result["execution_graph"]["nodes"][1]["tools"][0]
    assert selection["criteria"]["product_name"] == "EAC-2100"
    assert selection["matched_count"] == 0 and "-20 to +65 °C" in result["answer"]
    assert not result["failover_triggered"]
