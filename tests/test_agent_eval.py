"""
Phase 6 Evaluation & FastAPI Workspace Test Suite.

Covers:
1. Standardized Pydantic Evals 24-case benchmark.
2. Pydantic AI @agent.tool + @agent.output_validator bounded citation retry via FunctionModel.
3. FastAPI 3-View endpoints (/, /api/health, /api/catalog, /api/catalog/{name}, /api/chat, /api/traces, /api/eval/run).
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

import agent.server as server
from agent.evals import run_benchmark_suite
from agent.guardrails import apply_safety_post_guardrails
from agent.orchestrator import AgentDeps, build_catalog_agent
from agent.catalog_tools import CatalogToolkit

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_pydantic_evals_24_case_benchmark(tmp_path: Path) -> None:
    scorecard = asyncio.run(
        run_benchmark_suite(
            sqlite_path=ROOT_DIR / "output" / "catalog.sqlite",
            trace_db_path=tmp_path / "traces.sqlite",
            output_scorecard=tmp_path / "scorecard.json",
            use_live_llm=False,
        )
    )
    assert scorecard["total_cases"] == 24
    assert scorecard["passed_cases"] == 24, f"Failed eval cases: {scorecard['cases']}"
    assert scorecard["overall_pass_rate"] == 1.0
    assert scorecard["citation_precision_avg"] == 1.0
    assert scorecard["abstention_accuracy"] == 1.0
    assert scorecard["guardrail_pass_rate"] == 1.0
    assert scorecard["mode"] == "deterministic-offline"
    assert len(scorecard.get("metric_definitions") or []) == 5


def test_pydantic_ai_tool_loop_and_citation_validator_retry() -> None:
    """Prove Pydantic AI @agent.tool executes SQLite query and @agent.output_validator retries bad citations."""
    call_stage = {"step": 0}

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        call_stage["step"] += 1
        if call_stage["step"] == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_product_details",
                        args={"product_name": "EAC-2100"},
                        tool_call_id="call_1",
                    )
                ]
            )
        if call_stage["step"] == 2:
            # Deliberately emit a fake citation to verify @agent.output_validator rejects & retries!
            bad_json = json.dumps(
                {
                    "answer": "EAC-2100 has 4 GMSL2 inputs [Fake_Sheet.pdf, p.99].",
                    "matched_products": ["EAC-2100"],
                    "excluded_eol_products": [],
                    "is_unanswerable": False,
                }
            )
            return ModelResponse(parts=[TextPart(bad_json)])

        # On retry after ModelRetry feedback, emit valid citation
        good_json = json.dumps(
            {
                "answer": "EAC-2100 has 4 GMSL2 camera inputs [Vecow_EAC_2100_datasheet.pdf, p.1].",
                "matched_products": ["EAC-2100"],
                "excluded_eol_products": [],
                "is_unanswerable": False,
            }
        )
        return ModelResponse(parts=[TextPart(good_json)])

    agent = build_catalog_agent(FunctionModel(scripted_model))
    deps = AgentDeps(toolkit=CatalogToolkit(ROOT_DIR / "output" / "catalog.sqlite"))
    result = asyncio.run(agent.run("How many GMSL cameras does EAC-2100 have?", deps=deps))

    assert call_stage["step"] == 3, "Expected initial tool call + bad citation retry + valid output"
    assert "get_product_details" in deps.tools_invoked
    assert "Vecow_EAC_2100_datasheet.pdf" in result.output.answer


def test_fastapi_3_view_endpoints(tmp_path: Path, monkeypatch) -> None:
    # Isolate trace DB & force deterministic SQLite mode to avoid cross-loop async HTTP teardown races
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(server, "TRACE_DB_PATH", tmp_path / "traces.sqlite")
    server.refresh_orchestrator()

    try:
        with TestClient(server.app) as client:
            r_ui = client.get("/")
            assert r_ui.status_code == 200 and "RapidFlare" in r_ui.text

            r_health = client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["catalog_products"] == 20

            r_cat = client.get("/api/catalog")
            assert r_cat.status_code == 200 and r_cat.json()["count"] == 20

            r_item = client.get("/api/catalog/EAC-2100")
            assert r_item.status_code == 200
            assert r_item.json()["product"]["gmsl_camera_inputs"] == 4

            r_chat = client.post(
                "/api/chat",
                json={"message": "Which Active edge systems support PoE, CAN bus, 5G, and operate down to -20 C?"},
            )
            assert r_chat.status_code == 200
            chat_data = r_chat.json()
            assert sorted(chat_data["matched_products"]) == ["AIB-MN33-S1", "EAC-2100"]

            r_traces = client.get("/api/traces")
            assert r_traces.status_code == 200
            assert r_traces.json()["summary"]["total_traces"] >= 1

            bad_limit = client.get("/api/traces?limit=-1")
            assert bad_limit.status_code == 422

            r_eval = client.post("/api/eval/run", json={"use_live_llm": False})
            assert r_eval.status_code == 200
            eval_data = r_eval.json()
            assert eval_data["total_cases"] >= 24
            assert eval_data["passed_cases"] == eval_data["total_cases"] and eval_data["overall_pass_rate"] == 1.0
            assert client.post("/api/eval/run", json={"use_live_llm": True}).status_code == 409
            assert client.get("/api/eval/metrics").json()["latest_scorecard"] == eval_data
    finally:
        server.orchestrator = None


def test_guardrail_variant_scrubbing_cooling_filter_and_no_dev_imports() -> None:
    """Verify citation whitespace/range scrubbing, cooling_contains filter, and zero dev-only imports in agent/."""
    # 1. Production requirements (--no-dev) compatibility: agent/ must not import dev-only libs
    forbidden_runtime_imports = {"pandas", "pytest", "pymupdf", "fitz"}
    for py_file in sorted((ROOT_DIR / "agent").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_runtime_imports, py_file.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_runtime_imports, py_file.name

    # 2. Post-guardrail must scrub whitespace, case, and unverified range citations
    allowed = {("Vecow_EAC_2100_datasheet.pdf", 1), ("Vecow_EAC_2100_datasheet.pdf", 2)}
    raw_ans = (
        "Confirmed [Vecow_EAC_2100_datasheet.pdf, p. 1] and [Vecow_EAC_2100_datasheet.pdf, p.1–2]. "
        "Hallucinated [Fake.pdf, p. 9] and [Fake.pdf, Page 4] and [Vecow_EAC_2100_datasheet.pdf, p.1-9]."
    )
    safe, audit = apply_safety_post_guardrails(raw_ans, allowed_citations=allowed, retrieved_products=[])
    assert "[Fake.pdf, p. 9]" not in safe
    assert "[Fake.pdf, Page 4]" not in safe
    assert "[Vecow_EAC_2100_datasheet.pdf, p.1-9]" not in safe
    assert "[Vecow_EAC_2100_datasheet.pdf, p. 1]" in safe
    assert "[Vecow_EAC_2100_datasheet.pdf, p.1–2]" in safe
    assert audit["passed"] is False

    # 3. CatalogToolkit cooling_contains filter works deterministically
    toolkit = CatalogToolkit(ROOT_DIR / "output" / "catalog.sqlite")
    fanless = toolkit.filter_products(active_only=True, cooling_contains="fanless")
    assert [m["product_name"] for m in fanless["matches"]] == ["EAC-2100"]


def test_live_answer_page_lists_and_environmental_evidence():
    toolkit = CatalogToolkit(ROOT_DIR / "output" / "catalog.sqlite")
    products = toolkit.compare_products(["EAC-2100", "AIB-MN33-S1"])["products"]
    vecow = next(p for p in products if p["product_name"] == "EAC-2100")
    assert vecow["field_pages"]["certifications"] == 1
    assert vecow["field_pages"]["shock_rating"] == vecow["field_pages"]["vibration_rating"] == 2
    assert "MIL-STD-810G" in vecow["shock_rating"] and "MIL-STD-810G" not in vecow["certifications"]
    pdf = vecow["source_file"]
    text, audit = apply_safety_post_guardrails(
        f"EN50155 and shock testing [{pdf}, p. 1, 2]. Invalid [{pdf}, pp. 1, 9]",
        {(pdf, 1), (pdf, 2)}, products,
    )
    assert f"[{pdf}, p.1] [{pdf}, p.2]" in text
    assert "p.9" not in text and audit["unverified_citations"] == [f"[{pdf}, p.9]"]


def test_offline_answers_follow_the_product_and_page():
    with TestClient(server.app) as client:
        def ask(query):
            return client.post("/api/chat", json={"message": query}).json()

        price = ask("What does Jetson Orin Nano Super Developer Kit cost?")
        assert "$249" in price["answer"] and not price["is_unanswerable"]
        missing = ask("What is the price of IGX T5000?")
        assert missing["is_unanswerable"] and missing["matched_products"] == ["IGX T5000"]
        assert "EAC-2100" not in missing["answer"] and "$249" not in missing["answer"]
        unknown = ask("Price of Mystery Box?")
        assert unknown["is_unanswerable"] and unknown["citations"] == []
        source = ask("Which page shows 5G on the Vecow EAC-2100?")
        assert "Cellular** — 5G [Vecow_EAC_2100_datasheet.pdf, p.2]" in source["answer"]
        assert source["citations"] == [{"source_file": "Vecow_EAC_2100_datasheet.pdf", "page_number": 2}]
        assert ask("Where does the EAC-2100 list IP68?")["is_unanswerable"]
        single = ask("What is the power of Jetson AGX Orin 64GB?")
        assert single["matched_products"] == ["Jetson AGX Orin 64GB"]
        vecow = ask("How many GMSL cameras does EAC-2100 have?")
        assert "GMSL camera inputs** — 4 [Vecow_EAC_2100_datasheet.pdf, p.1]" in vecow["answer"]
        assert "Base INT8 TOPS** — 21.0 [Vecow_EAC_2100_datasheet.pdf, p.2]" in vecow["answer"]
        assert ask("Which Active systems have PoE and CAN at -25 C?")["matched_products"] == ["AIB-MN33-S1"]
        cold = ask("Which Active edge systems support PoE, CAN bus, 5G, and operate down to −25 °C?")
        assert cold["matched_products"] == ["AIB-MN33-S1"] and "Depends on power mode" in cold["answer"]
        assert ask("Recommend a railway system for 8 GMSL cameras.")["matched_products"] == []
        assert "GMSL2" in ask("Recommend a railway system with 4 GMSL2 cameras.")["answer"]
        assert ask("How many CUDA cores does EAC-2100 have?")["is_unanswerable"]
        j2012 = ask("How many CUDA cores does reComputer Industrial J2012 have?")
        assert j2012["matched_products"] == ["reComputer Industrial J2012", "Jetson Xavier NX 16GB"]
        assert "EOL" in j2012["answer"]


def test_ambient_limits_check_both_ends_and_explain_exclusions():
    with TestClient(server.app) as client:
        def ask(query):
            response = client.post("/api/chat", json={"message": query})
            response.raise_for_status()
            return response.json()

        prompt = "Which Active systems with PoE, CAN and 5G operate from "
        for span in ("−20 to +75 °C", "-20°C to +70°C", "-20 to +70", "-25 to +80 C"):
            result = ask(prompt + span + "?")
            assert result["matched_products"] == ["AIB-MN33-S1"]
            assert "Vecow EAC-2100 is rated for -20 to +65 °C" in result["answer"]
            assert "Depends on power mode" in result["answer"]
            assert {"source_file": "Vecow_EAC_2100_datasheet.pdf", "page_number": 1} in result["citations"]
        assert ask(prompt + "-20 to +65 C?")["matched_products"] == ["AIB-MN33-S1", "EAC-2100"]
        assert ask(prompt + "-20 to +80.1 °C?")["matched_products"] == []
        assert ask(prompt + "-26 to +60 °C?")["matched_products"] == []
        assert ask("Can EAC-2100 operate at +65 C?")["matched_products"] == ["EAC-2100"]
        outside = ask("Does Vecow EAC-2100 operate from -20 to +70 °C?")
        assert outside["matched_products"] == [] and "-20 to +65 °C" in outside["answer"]
        rail = ask("Recommend a railway system with 4 GMSL2 cameras for -20 to +70 °C.")
        assert rail["matched_products"] == [] and "-20 to +65 °C" in rail["answer"]


def test_model_filter_cannot_drop_requested_upper_temperature(tmp_path):
    from agent.orchestrator import PreSalesOrchestrator

    steps = []

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        steps.append(len(messages))
        if len(steps) == 1:
            # Deliberately omit the upper limit in the model's tool request.
            return ModelResponse(parts=[ToolCallPart(tool_name="filter_products", args={
                "active_only": True, "require_poe": True, "require_can": True,
                "cellular": "5G", "rated_down_to_temp_c": -20,
            })])
        if len(steps) == 2:
            name, source = "EAC-2100", "Vecow_EAC_2100_datasheet.pdf"
        else:
            name, source = "AIB-MN33-S1", "Aetina_AIB_MN33_S1_datasheet.pdf"
        return ModelResponse(parts=[TextPart(json.dumps({
            "answer": f"{name} fits the requested range [{source}, p.1].",
            "matched_products": [name],
        }))])

    bot = PreSalesOrchestrator(
        sqlite_path=ROOT_DIR / "output" / "catalog.sqlite",
        trace_db_path=tmp_path / "test.sqlite", model_override=FunctionModel(scripted_model),
    )
    result = asyncio.run(bot.ask("Which Active systems support PoE, CAN, 5G and -20 to +75 °C?"))
    assert len(steps) == 3  # Tool call, bad recommendation, then a corrected answer.
    assert result["matched_products"] == ["AIB-MN33-S1"]
    assert "Vecow EAC-2100 is rated for -20 to +65 °C" in result["answer"]
    assert "Vecow_EAC_2100_datasheet.pdf, p.1" in result["answer"]
    assert result["execution_graph"]["nodes"][1]["tools"][0]["matched_count"] == 1
    assert result["execution_graph"]["nodes"][2]["validator_retries"] == 1


def test_live_scorecard_does_not_credit_fallback_or_drop_failed_tasks(tmp_path, monkeypatch):
    from agent.orchestrator import PreSalesOrchestrator
    from agent import evals

    class UnavailableModel:
        async def run(self, *args, **kwargs):
            raise TimeoutError()

    class UnavailableProvider(PreSalesOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.agent = UnavailableModel()

        async def ask(self, query):
            if "power envelope" in query:
                raise ValueError("Simulated task error")
            return await super().ask(query)

    monkeypatch.setattr(evals, "PreSalesOrchestrator", UnavailableProvider)
    score = asyncio.run(run_benchmark_suite(
        sqlite_path=ROOT_DIR / "output" / "catalog.sqlite",
        trace_db_path=tmp_path / "traces.sqlite",
        output_scorecard=tmp_path / "score.json",
        use_live_llm=True,
    ))
    assert score["total_cases"] == 24 and score["task_errors"] == 1
    assert score["offline_fallbacks"] == 21
    assert score["passed_cases"] == 2  # Both intentional pre-model input refusals


def test_single_product_numeric_grounding():
    from agent.guardrails import unsupported_metrics

    toolkit = CatalogToolkit(ROOT_DIR / "output" / "catalog.sqlite")
    prod = toolkit.get_product_details("Jetson Orin NX 16GB")["product"]
    assert not unsupported_metrics("100 TOPS base and 157 INT8 TOPS Super", [prod])
    assert len(unsupported_metrics("999 CUDA cores, 444 TOPS and $499", [prod])) == 3
