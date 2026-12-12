"""
FastAPI Backend for the 3-View RapidFlare × NVIDIA Marketplace Workspace.

Views & Endpoints:
- GET    /                           -> 3-View Web Workspace (Catalog | Pre-Sales Chat | Observability & Evals)
- GET    /api/health                 -> Live catalog counts, configured providers, trace summary
- GET    /api/catalog                -> Filterable SKU catalog & quality telemetry
- GET    /api/catalog/{name}         -> Full product profile + lossless Spec_Provenance rows
- POST   /api/chat                   -> Guarded Pydantic AI (Gemini <-> Groq) or deterministic offline chat
- GET    /api/ingest/uploads         -> List PDFs in datasheets/uploads/catalog/
- POST   /api/ingest/upload          -> Upload a new PDF (base64 JSON) & atomically re-run Zero-LLM ingestion
- POST   /api/ingest/rescan          -> Rebuild the local workspace from baseline + catalog uploads
- DELETE /api/ingest/uploads/{name}  -> Remove a dynamic upload & atomically rebuild catalog
- GET    /api/traces                 -> Embedded SQLite trace history & aggregate metrics
- POST   /api/eval/run               -> Runs standardized Pydantic Evals benchmark suite on demand
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from copy import copy
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from agent.evals import METRIC_DEFINITIONS, run_benchmark_suite
from agent.catalog_tools import CatalogToolkit
from agent.orchestrator import PreSalesOrchestrator
from agent.changes import catalog_changes
from agent.provider_manager import provider_health
from src.ingest import run_ingestion
from src.revisions import pin_catalog

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATASHEETS_DIR = ROOT_DIR / "datasheets"
UPLOADS_DIR = DATASHEETS_DIR / "uploads" / "catalog"
OUTPUT_XLSX = ROOT_DIR / "output" / "nvidia_marketplace_catalog.xlsx"
SQLITE_PATH = ROOT_DIR / "output" / "catalog.sqlite"
OUTPUT_JSON = ROOT_DIR / "output" / "catalog.json"
TRACE_DB_PATH = ROOT_DIR / "output" / "agent_traces.sqlite"
WORKSPACE_DIR = ROOT_DIR / "output" / "workspace"
PUBLIC_DEMO = os.getenv("RAPIDFLARE_PUBLIC_DEMO") == "1"

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per PDF safety limit

orchestrator: Optional[PreSalesOrchestrator] = None
_ingest_lock = threading.Lock()

# Sliding-window chat rate limiter
_ip_timestamps: Dict[str, List[float]] = defaultdict(list)
RATE_LIMIT_WINDOW_S = 60
RATE_LIMIT_MAX_REQ = 120


def _workspace_path(baseline: Path) -> Path:
    return WORKSPACE_DIR / baseline.name


def _published_catalog() -> Path:
    database = _workspace_path(SQLITE_PATH) if _workspace_path(SQLITE_PATH).is_file() else SQLITE_PATH
    return pin_catalog(database, database.with_name(OUTPUT_XLSX.name), database.with_name(OUTPUT_JSON.name),
                       WORKSPACE_DIR / "revisions")


def get_orchestrator() -> PreSalesOrchestrator:
    global orchestrator
    if orchestrator is None:
        return refresh_orchestrator()
    return orchestrator


def refresh_orchestrator() -> PreSalesOrchestrator:
    """Reload SQLite toolkit + agent state immediately after dynamic catalog rebuild."""
    global orchestrator
    orchestrator = PreSalesOrchestrator(sqlite_path=_published_catalog(), trace_db_path=TRACE_DB_PATH)
    return orchestrator


def _sanitize_pdf_filename(raw_name: str) -> str:
    base = Path(raw_name.strip()).name
    if not base or not base.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted for datasheet ingestion.")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-")
    if not stem:
        stem = "uploaded_datasheet"
    return f"{stem}.pdf"


def _list_uploaded_files() -> List[Dict[str, Any]]:
    if not UPLOADS_DIR.exists():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(UPLOADS_DIR.glob("*.pdf"), key=lambda x: x.name.lower()):
        stat = p.stat()
        out.append(
            {
                "filename": p.name,
                "size_bytes": stat.st_size,
                "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return out


def _missing_sources() -> bool:
    baseline = CatalogToolkit(SQLITE_PATH).list_all_products()
    return any(not (DATASHEETS_DIR / product["source_file"]).is_file() for product in baseline)


def _rebuild_catalog_locked() -> Dict[str, Any]:
    global orchestrator
    if _missing_sources():
        raise HTTPException(409, "Restore all baseline PDFs in datasheets/ before rebuilding the catalog.")
    try:
        previous = get_orchestrator()
        summary = run_ingestion(
            input_dir=DATASHEETS_DIR,
            output_xlsx=_workspace_path(OUTPUT_XLSX),
            output_sqlite=_workspace_path(SQLITE_PATH),
            output_json=_workspace_path(OUTPUT_JSON),
            include_uploads=True,
            uploads_dir=UPLOADS_DIR,
            snapshot_dir=WORKSPACE_DIR / "revisions",
        )
        # Switch one reference. Existing requests keep their own toolkit and pinned revision.
        updated = copy(previous)
        updated.toolkit = CatalogToolkit(_published_catalog())
        orchestrator = updated
        summary["catalog_revision"] = updated.toolkit.revision
    except PermissionError as exc:
        raise HTTPException(409, "Close the catalog workbook and retry the rebuild.") from exc
    except Exception as exc:
        raise HTTPException(422, f"Could not rebuild the catalog. Check the PDF format ({type(exc).__name__}).") from exc
    # The catalog has already been committed. A reporting failure must not undo the upload.
    try:
        summary["diff"] = catalog_changes(previous, updated)
    except Exception as exc:
        summary["diff"] = {"error": f"Catalog updated, but change review failed ({type(exc).__name__})."}
    return summary


@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator
    demo_storage = None
    try:
        if PUBLIC_DEMO:
            demo_storage = TemporaryDirectory(prefix="rapidflare-demo-")
            scratch = Path(demo_storage.name)
            database = pin_catalog(SQLITE_PATH, OUTPUT_XLSX, OUTPUT_JSON, scratch / "revisions")
            orchestrator = PreSalesOrchestrator(database, scratch / "chat.sqlite", offline=True)
            app.state.selection_key = secrets.token_bytes(32)
        else:
            get_orchestrator()
        yield
    finally:
        orchestrator = None
        if demo_storage:
            demo_storage.cleanup()


app = FastAPI(
    title="RapidFlare × NVIDIA Marketplace Pre-Sales Agent",
    description="TableRAG-inspired deterministic catalog workspace with Gemini <-> Groq failover and Pydantic Evals.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if PUBLIC_DEMO and request.url.path.rstrip("/") not in {"/api/health", "/api/chat", "/api/catalog.xlsx",
                                                            "/api/catalog", "/api/eval/metrics", ""}:
        if not request.url.path.startswith("/api/catalog/"):
            return JSONResponse(status_code=404, content={"detail": "Unavailable in the hosted demo."})
    if request.url.path == "/api/chat":
        client_ip = request.client.host if request.client else "local"
        now = time.time()
        recent = [ts for ts in _ip_timestamps.get(client_ip, []) if now - ts < RATE_LIMIT_WINDOW_S]
        if len(recent) >= RATE_LIMIT_MAX_REQ:
            _ip_timestamps[client_ip] = recent
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded ({RATE_LIMIT_MAX_REQ} req/min)."},
            )
        recent.append(now)
        _ip_timestamps[client_ip] = recent
        # Periodically evict stale IPs to prevent unbounded memory growth
        if len(_ip_timestamps) > 1024:
            for ip in list(_ip_timestamps.keys()):
                if not any(now - ts < RATE_LIMIT_WINDOW_S for ts in _ip_timestamps[ip]):
                    _ip_timestamps.pop(ip, None)
    return await call_next(request)


class ChatRequest(BaseModel):
    previous_trace_id: Optional[int] = Field(None, gt=0)
    previous_trace_token: Optional[str] = Field(None, max_length=64)
    message: str = Field(..., min_length=1, max_length=2000)


class EvalRunRequest(BaseModel):
    use_live_llm: bool = False


class UploadPdfRequest(BaseModel):
    filename: str = Field(..., min_length=5, max_length=180)
    content_base64: str = Field(..., min_length=8)


class FeedbackReportRequest(BaseModel):
    trace_id: Optional[int] = None
    query: str = Field(..., min_length=1, max_length=2000)
    actual_answer: str = Field(..., min_length=1, max_length=4000)
    expected_answer: str = Field(..., min_length=1, max_length=2000)
    expected_terms: List[str] = Field(default_factory=list)
    issue_category: str = Field(default="Wrong Spec Value", max_length=80)
    notes: str = Field(default="", max_length=1000)


class FeedbackStatusRequest(BaseModel):
    status: str = Field(..., pattern="^(open|promoted|resolved|ignored)$")


@app.get("/", include_in_schema=False)
def serve_workspace():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI bundle not found.")
    return FileResponse(index_file, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> Dict[str, Any]:
    orch = get_orchestrator()
    prods = orch.toolkit.list_all_products()
    trace_summary = {} if PUBLIC_DEMO else orch.trace_store.get_summary_metrics()
    return {
        "status": "online",
        "catalog_products": len(prods),
        "catalog_revision": orch.toolkit.revision,
        "public_demo": PUBLIC_DEMO,
        "can_rebuild": not PUBLIC_DEMO and not _missing_sources(),
        "providers": {**orch.provider_info, "health": provider_health(orch.model)},
        "trace_summary": trace_summary,
    }


@app.get("/api/catalog")
def list_catalog(
    category: Optional[str] = None,
    lifecycle: Optional[str] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    orch = get_orchestrator()
    prods = orch.toolkit.list_all_products()
    quality = orch.toolkit.get_quality_reports()

    filtered = []
    for p in prods:
        if category and category.lower() not in (p.get("product_category") or "").lower():
            continue
        if lifecycle and (p.get("lifecycle_status") or "").lower() != lifecycle.lower():
            continue
        if search:
            blob = " ".join(
                [
                    *(
                        str(p.get(k) or "")
                        for k in ("product_name", "manufacturer", "compute_module_family", "certifications", "summary_text")
                    ),
                    json.dumps(p.get("extra_specs") or {}, ensure_ascii=False),
                ]
            ).lower()
            if search.lower() not in blob:
                continue
        item = {k: v for k, v in p.items() if k != "cell_sources"}
        item["quality"] = quality.get(p["product_name"], {})
        filtered.append(item)

    return {"count": len(filtered), "products": filtered, "catalog_revision": orch.toolkit.revision}


@app.get("/api/catalog.xlsx")
def download_workbook():
    with _ingest_lock:
        workbook = get_orchestrator().toolkit.sqlite_path.with_name(OUTPUT_XLSX.name)
        if not workbook.is_file():
            raise HTTPException(404, "Catalog workbook is unavailable.")
        return FileResponse(workbook, filename=workbook.name, headers={"Cache-Control": "no-store"})


@app.get("/api/catalog/{product_name:path}")
def get_catalog_item(product_name: str) -> Dict[str, Any]:
    orch = get_orchestrator()
    det = orch.toolkit.get_product_details(product_name)
    if det.get("candidates"):
        raise HTTPException(409, detail=det)
    if not det.get("found"):
        raise HTTPException(status_code=404, detail=f"Product '{product_name}' not found.")
    return det


@app.post("/api/chat")
async def chat(request: ChatRequest) -> Dict[str, Any]:
    orch = get_orchestrator()
    previous = None
    if request.previous_trace_id is not None:
        if PUBLIC_DEMO and not hmac.compare_digest(
            _selection_token(request.previous_trace_id), (request.previous_trace_token or "").encode("utf-8")
        ):
            raise HTTPException(409, "Selection expired. Start a new selection.")
        trace = orch.trace_store.get_trace(request.previous_trace_id)
        graph = trace["execution_graph"] if trace else {}
        previous = graph.get("selection")
        if not previous or graph.get("catalog_revision") != orch.toolkit.revision:
            raise HTTPException(409, "Selection expired or catalog changed. Start a new selection.")
    answer = await orch.ask(request.message, previous=previous)
    if PUBLIC_DEMO and answer.get("execution_graph", {}).get("selection"):
        answer["trace_token"] = _selection_token(answer["trace_id"]).decode("ascii")
    return answer


def _selection_token(trace_id: int) -> bytes:
    return hmac.new(app.state.selection_key, str(trace_id).encode("ascii"), "sha256").hexdigest().encode("ascii")


@app.get("/api/ingest/uploads")
def list_dynamic_uploads() -> Dict[str, Any]:
    return {"uploads": _list_uploaded_files()}


@app.post("/api/ingest/upload")
def upload_and_ingest_pdf(request: UploadPdfRequest) -> Dict[str, Any]:
    safe_name = _sanitize_pdf_filename(request.filename)
    if (DATASHEETS_DIR / safe_name).exists():
        raise HTTPException(
            status_code=409,
            detail=f"Filename '{safe_name}' matches a baseline datasheet. Rename the file to ingest it cleanly.",
        )

    b64_payload = request.content_base64.strip()
    if "," in b64_payload and b64_payload.lower().startswith("data:"):
        b64_payload = b64_payload.split(",", 1)[1]
    b64_payload = re.sub(r"\s+", "", b64_payload)

    try:
        raw_bytes = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 PDF payload: {exc}") from exc

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"PDF exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File header does not start with %PDF-; invalid PDF.")

    with _ingest_lock:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest_path = UPLOADS_DIR / safe_name
        if dest_path.exists():
            raise HTTPException(409, "That PDF is already uploaded. Use a different filename.")
        try:
            with dest_path.open("xb") as stream:
                stream.write(raw_bytes)
            summary = _rebuild_catalog_locked()
        except FileExistsError as exc:
            raise HTTPException(409, "That PDF is already uploaded.") from exc
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

    return {
        "status": "ingested",
        "filename": safe_name,
        "summary": summary,
        "uploads": _list_uploaded_files(),
    }


@app.post("/api/ingest/rescan")
def rescan_datasheets() -> Dict[str, Any]:
    with _ingest_lock:
        summary = _rebuild_catalog_locked()
    return {
        "status": "rescanned",
        "summary": summary,
        "uploads": _list_uploaded_files(),
    }


@app.delete("/api/ingest/uploads/{filename}")
def delete_dynamic_upload(filename: str) -> Dict[str, Any]:
    if filename != Path(filename).name or not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Choose a PDF from the uploads list.")
    target = UPLOADS_DIR / filename
    with _ingest_lock:
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Uploaded PDF '{filename}' not found.")
        pending = target.with_name(f".{uuid.uuid4().hex}.pending")
        target.rename(pending)
        try:
            summary = _rebuild_catalog_locked()
        except Exception:
            pending.rename(target)
            raise
        pending.unlink()
    return {
        "status": "deleted",
        "filename": filename,
        "summary": summary,
        "uploads": _list_uploaded_files(),
    }


@app.get("/api/traces")
def get_traces(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
    orch = get_orchestrator()
    return {
        "summary": orch.trace_store.get_summary_metrics(),
        "traces": orch.trace_store.list_traces(limit=limit),
    }


@app.get("/api/traces/{trace_id}")
def get_trace_detail(trace_id: int) -> Dict[str, Any]:
    orch = get_orchestrator()
    tr = orch.trace_store.get_trace(trace_id)
    if tr is None:
        raise HTTPException(status_code=404, detail=f"Trace #{trace_id} not found.")
    return tr


@app.get("/api/eval/metrics")
def get_eval_metrics() -> Dict[str, Any]:
    revision = get_orchestrator().toolkit.revision
    latest = None
    scorecards = [SQLITE_PATH.with_name("eval_scorecard.json")]
    if not PUBLIC_DEMO:
        scorecards.insert(0, WORKSPACE_DIR / "scores" / f"{revision}.json")
    for scorecard_path in scorecards:
        if scorecard_path.is_file():
            score = json.loads(scorecard_path.read_text(encoding="utf-8"))
            if score.get("catalog_revision") == revision:
                latest = score
                break
    return {
        "metric_definitions": METRIC_DEFINITIONS,
        "latest_scorecard": latest,
    }


@app.get("/api/feedback")
def list_feedback(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    orch = get_orchestrator()
    return {
        "reports": orch.trace_store.list_feedback(limit=limit),
        "custom_eval_cases": orch.trace_store.list_custom_eval_cases(),
    }


@app.post("/api/feedback")
def submit_feedback(request: FeedbackReportRequest) -> Dict[str, Any]:
    orch = get_orchestrator()
    fb_id = orch.trace_store.add_feedback(
        trace_id=request.trace_id,
        query=request.query,
        actual_answer=request.actual_answer,
        expected_answer=request.expected_answer,
        expected_terms=request.expected_terms,
        issue_category=request.issue_category,
        notes=request.notes,
    )
    return {"status": "recorded", "feedback_id": fb_id}


@app.patch("/api/feedback/{feedback_id}")
def update_feedback(feedback_id: int, request: FeedbackStatusRequest) -> Dict[str, Any]:
    orch = get_orchestrator()
    updated = orch.trace_store.update_feedback_status(feedback_id, request.status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Feedback #{feedback_id} not found.")
    return updated


@app.post("/api/feedback/{feedback_id}/promote")
def promote_feedback(feedback_id: int) -> Dict[str, Any]:
    orch = get_orchestrator()
    try:
        res = orch.trace_store.promote_feedback_to_eval(feedback_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "promoted", **res}


@app.post("/api/eval/run")
async def run_eval(request: Optional[EvalRunRequest] = None) -> Dict[str, Any]:
    use_live = request.use_live_llm if request else False
    orch = get_orchestrator()
    if use_live and orch.agent is None:
        raise HTTPException(409, "Configure a live provider before running live evaluations.")
    return await run_benchmark_suite(
        sqlite_path=orch.toolkit.sqlite_path,
        trace_db_path=TRACE_DB_PATH,
        output_scorecard=WORKSPACE_DIR / "scores" / f"{orch.toolkit.revision}.json",
        use_live_llm=use_live,
    )


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the RapidFlare workspace locally.")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--offline", action="store_true", help="Use SQLite only, even with configured providers")
    args = parser.parse_args()
    if args.offline:
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
            os.environ.pop(key, None)
        TRACE_DB_PATH = WORKSPACE_DIR / "offline_traces.sqlite"
    uvicorn.run(app, host="127.0.0.1" if args.offline else os.getenv("HOST", "127.0.0.1"), port=args.port)
