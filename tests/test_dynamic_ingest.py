"""
Phase 7 Dynamic PDF Loading & Schema-Flexible Ingestion Verification.

Tests:
1. Dynamic addition of 21st/22nd PDFs (3-col unseen attribute, 2-col table, borderless prose page)
   into datasheets/uploads/ without crashing or modifying core 20-PDF pipeline rules.
2. Preservation of unseen attributes in Extra_Specs_JSON, Spec_Provenance, Excel hover comments,
   SQLite products/data_quality tables, and View-1 catalog search.
3. End-to-end FastAPI dynamic lifecycle:
   POST /api/ingest/upload (and security rejections) -> AIB-MN33-S1 CUDA core cross-reference
   automatically unlocks once NVIDIA Jetson Orin NX 8GB is uploaded -> DELETE cleanup restores
   exact 20-SKU baseline.
"""

from __future__ import annotations

import base64
import shutil
from pathlib import Path
from typing import List, Optional

import openpyxl
import pymupdf
import pytest
from fastapi.testclient import TestClient

import agent.server as server
from agent.catalog_tools import CatalogToolkit
from src.ingest import run_ingestion

ROOT_DIR = Path(__file__).resolve().parent.parent
BASELINE_DATASHEETS = ROOT_DIR / "datasheets"


def _draw_table_pdf_bytes(
    header: List[str],
    rows: List[List[str]],
    prose_lines: Optional[List[str]] = None,
    extra_prose_only_page: Optional[List[str]] = None,
) -> bytes:
    """Synthesize a crisp vector-table + prose PDF readable deterministically by pdfplumber."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    y = 36
    for line in prose_lines or []:
        page.insert_text((36, y), line, fontsize=10)
        y += 14

    y_top = max(y + 12, 84)
    row_h = 22
    num_cols = len(header)
    if num_cols == 2:
        col_widths = [200, 340]
    else:
        col_widths = [120, 170, 250]

    all_rows = [header] + rows
    for r_idx, r_vals in enumerate(all_rows):
        x = 36
        y0 = y_top + r_idx * row_h
        for c_idx in range(num_cols):
            w = col_widths[c_idx]
            rect = pymupdf.Rect(x, y0, x + w, y0 + row_h)
            page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=0.8)
            val = str(r_vals[c_idx]) if c_idx < len(r_vals) else ""
            page.insert_text((x + 6, y0 + 14), val[:68], fontsize=8.5)
            x += w

    if extra_prose_only_page:
        p2 = doc.new_page(width=612, height=792)
        py = 44
        for line in extra_prose_only_page:
            p2.insert_text((36, py), line, fontsize=10)
            py += 16

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _copy_baseline_datasheets(dest_dir: Path) -> None:
    if not any(BASELINE_DATASHEETS.glob("*.pdf")):
        pytest.skip("Requires the source datasheets")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for pdf in BASELINE_DATASHEETS.glob("*.pdf"):
        shutil.copy2(pdf, dest_dir / pdf.name)


def test_dynamic_pdf_with_unseen_attributes_and_two_columns(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasheets"
    uploads_dir = ds_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    _copy_baseline_datasheets(ds_dir)

    # 21st PDF: Missing standalone Orin NX 8GB module + unseen attribute + borderless Page 2
    orin_nx_pdf = _draw_table_pdf_bytes(
        header=["Spec type", "Attribute", "Value"],
        rows=[
            ["Product Line", "Product Line", "Jetson Orin"],
            ["Compute", "GPU Architecture", "NVIDIA Ampere"],
            ["Compute", "CUDA Cores", "1,024"],
            ["Compute", "Tensor Cores", "32"],
            ["Performance", "AI Performance", "117 INT8 TOPS"],
            ["Memory", "Memory", "8 GB 128-bit LPDDR5"],
            ["Memory", "L2 Cache Size", "2 MB"],  # Unseen attribute outside RAW_ATTRIBUTE_MAP
            ["Power", "Power", "10W - 25W"],
            ["Lifecycle", "Lifecycle Horizon", "Available through 2032"],
        ],
        prose_lines=[
            "Jetson Orin NX 8GB",
            "NVIDIA Jetson Orin NX 8GB delivers up to 117 INT8 TOPS for compact edge AI systems.",
        ],
        extra_prose_only_page=[
            "Thermal design note: Ensure module heatsink maintains case below 85C under sustained load.",
        ],
    )
    (uploads_dir / "NVIDIA_Jetson_Orin_NX_8GB_datasheet.pdf").write_bytes(orin_nx_pdf)

    # 22nd PDF: 2-column Partner table (Attribute | Value) + unseen attribute
    two_col_pdf = _draw_table_pdf_bytes(
        header=["Attribute", "Value"],
        rows=[
            ["Manufacturer", "CustomRobotics"],
            ["Product", "EdgeBox-Pro-X1"],
            ["Memory", "16 GB LPDDR5"],
            ["Lifecycle Status", "Active"],
            ["MTBF Rating", "120,000 hours"],
        ],
        prose_lines=[
            "CustomRobotics EdgeBox-Pro-X1 industrial edge computer built on NVIDIA Jetson.",
        ],
    )
    (uploads_dir / "CustomRobotics_EdgeBox_Pro_X1_datasheet.pdf").write_bytes(two_col_pdf)

    out_xlsx = tmp_path / "output" / "catalog.xlsx"
    out_sqlite = tmp_path / "output" / "catalog.sqlite"
    out_json = tmp_path / "output" / "catalog.json"

    summary = run_ingestion(
        input_dir=ds_dir,
        include_uploads=True,
        output_xlsx=out_xlsx,
        output_sqlite=out_sqlite,
        output_json=out_json,
    )
    assert summary["pdfs_processed"] == 22
    assert summary["products_written"] == 22
    assert summary["unmapped_attributes_count"] >= 2
    assert summary["layout_warnings_count"] >= 1

    toolkit = CatalogToolkit(out_sqlite)
    nx_det = toolkit.get_product_details("Jetson Orin NX 8GB")
    assert nx_det["found"] is True
    nx_prod = nx_det["product"]
    assert nx_prod["cuda_cores"] == 1024
    assert nx_prod["tensor_cores"] == 32
    assert nx_prod["memory_gb"] == 8.0
    assert nx_prod["power_min_w"] == 10.0
    assert nx_prod["power_max_w"] == 25.0
    assert nx_prod["perf_int8_base_tops"] == 117.0
    assert nx_prod["extra_specs"].get("Memory | L2 Cache Size") == "2 MB"
    assert "Unstructured Page | Page 2 Text" in nx_prod["extra_specs"]
    assert "heatsink" in nx_prod["extra_specs"]["Unstructured Page | Page 2 Text"].lower()

    edge_det = toolkit.get_product_details("EdgeBox-Pro-X1")
    assert edge_det["found"] is True
    edge_prod = edge_det["product"]
    assert edge_prod["manufacturer"] == "CustomRobotics"
    assert edge_prod["memory_gb"] == 16.0
    assert edge_prod["lifecycle_status"] == "Active"
    assert edge_prod["extra_specs"].get("General | MTBF Rating") == "120,000 hours"

    q_reports = toolkit.get_quality_reports()
    assert not any("Orin NX 8GB" in c for c in q_reports["AIB-MN33-S1"]["caveats_detected"])
    assert q_reports["Jetson Orin NX 8GB"]["table_rows_extracted"] == 9
    assert "Memory | L2 Cache Size" in q_reports["Jetson Orin NX 8GB"]["unmapped_attributes"]
    assert len(q_reports["Jetson Orin NX 8GB"]["layout_warnings"]) >= 1
    assert "General | MTBF Rating" in q_reports["EdgeBox-Pro-X1"]["unmapped_attributes"]

    wb = openpyxl.load_workbook(out_xlsx, data_only=True)
    ws_cat = wb["Catalog"]
    headers = [ws_cat.cell(row=1, column=c).value for c in range(1, ws_cat.max_column + 1)]
    assert "Extra_Specs_JSON" in headers
    extra_col = headers.index("Extra_Specs_JSON") + 1
    name_col = headers.index("Product_Name") + 1

    nx_row = next(r for r in range(2, ws_cat.max_row + 1) if ws_cat.cell(row=r, column=name_col).value == "Jetson Orin NX 8GB")
    extra_cell = ws_cat.cell(row=nx_row, column=extra_col)
    assert "2 MB" in str(extra_cell.value)
    assert extra_cell.comment is not None and "NVIDIA_Jetson_Orin_NX_8GB_datasheet.pdf" in extra_cell.comment.text

    ws_qual = wb["Data_Quality_&_Coverage"]
    q_headers = [ws_qual.cell(row=1, column=c).value for c in range(1, ws_qual.max_column + 1)]
    assert "Unmapped_Attributes" in q_headers
    assert "Layout_Warnings" in q_headers


def test_duplicate_product_name_disambiguation(tmp_path: Path) -> None:
    """Two PDFs sharing an identical Page-1 title must disambiguate instead of crashing SQLite PK."""
    ds_dir = tmp_path / "datasheets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for idx in (1, 2):
        pdf_bytes = _draw_table_pdf_bytes(
            header=["Spec type", "Attribute", "Value"],
            rows=[
                ["Identity", "Manufacturer", "CustomVendor"],
                ["Identity", "Lifecycle Status", "Active"],
                ["Power", "Power Envelope", "10W - 25W"],
            ],
            prose_lines=["CustomEdge Box", "Shared marketing heading across two revisions."],
        )
        (ds_dir / f"CustomEdge_Rev{idx}.pdf").write_bytes(pdf_bytes)

    out_sqlite = tmp_path / "catalog.sqlite"
    summary = run_ingestion(
        input_dir=ds_dir,
        output_xlsx=tmp_path / "catalog.xlsx",
        output_sqlite=out_sqlite,
        output_json=tmp_path / "catalog.json",
    )
    assert summary["products_written"] == 2
    names = sorted(summary["product_names"])
    assert names == ["CustomEdge Box (CustomEdge_Rev1.pdf)", "CustomEdge Box (CustomEdge_Rev2.pdf)"]

    toolkit = CatalogToolkit(out_sqlite)
    assert toolkit.get_product_details("CustomEdge Box")["candidates"] == names
    assert all(toolkit.get_product_details(name)["found"] for name in names)
    q_reports = toolkit.get_quality_reports()
    assert any("Duplicate product_name" in w for w in q_reports["CustomEdge Box (CustomEdge_Rev2.pdf)"]["layout_warnings"])


def test_dynamic_upload_endpoint_cross_reference_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    ds_dir = tmp_path / "datasheets"
    uploads_dir = ds_dir / "uploads"
    out_dir = tmp_path / "output"
    _copy_baseline_datasheets(ds_dir)

    out_xlsx = out_dir / "catalog.xlsx"
    out_sqlite = out_dir / "catalog.sqlite"
    out_json = out_dir / "catalog.json"
    trace_db = out_dir / "agent_traces.sqlite"

    run_ingestion(input_dir=ds_dir, output_xlsx=out_xlsx, output_sqlite=out_sqlite, output_json=out_json)

    # Isolate test workspace & force deterministic SQLite mode for fast API validation
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(server, "DATASHEETS_DIR", ds_dir)
    monkeypatch.setattr(server, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(server, "OUTPUT_XLSX", out_xlsx)
    monkeypatch.setattr(server, "SQLITE_PATH", out_sqlite)
    monkeypatch.setattr(server, "OUTPUT_JSON", out_json)
    monkeypatch.setattr(server, "TRACE_DB_PATH", trace_db)
    server.refresh_orchestrator()

    orin_nx_pdf = _draw_table_pdf_bytes(
        header=["Spec type", "Attribute", "Value"],
        rows=[
            ["Product Line", "Product Line", "Jetson Orin"],
            ["Compute", "GPU Architecture", "NVIDIA Ampere"],
            ["Compute", "CUDA Cores", "1,024"],
            ["Compute", "Tensor Cores", "32"],
            ["Memory", "Memory", "8 GB 128-bit LPDDR5"],
            ["Memory", "L2 Cache Size", "2 MB"],
        ],
        prose_lines=[
            "Jetson Orin NX 8GB",
            "NVIDIA Jetson Orin NX 8GB system-on-module datasheet.",
        ],
    )

    try:
        with TestClient(server.app) as client:
            assert client.get("/api/health").json()["catalog_products"] == 20

            # Baseline: AIB-MN33-S1 CUDA core count is unanswerable without Jetson Orin NX 8GB PDF
            pre_chat = client.post("/api/chat", json={"message": "How many CUDA cores does the Aetina AIB-MN33-S1 have?"})
            assert pre_chat.status_code == 200
            assert pre_chat.json()["is_unanswerable"] is True

            # Guardrail: reject non-PDF / invalid magic header / baseline filename overwrite
            bad_ext = client.post(
                "/api/ingest/upload",
                json={"filename": "notes.txt", "content_base64": base64.b64encode(b"hello").decode()},
            )
            assert bad_ext.status_code == 400

            bad_magic = client.post(
                "/api/ingest/upload",
                json={"filename": "fake.pdf", "content_base64": base64.b64encode(b"NOT_A_PDF").decode()},
            )
            assert bad_magic.status_code == 400

            conflict = client.post(
                "/api/ingest/upload",
                json={
                    "filename": "Vecow_EAC_2100_datasheet.pdf",
                    "content_base64": base64.b64encode(orin_nx_pdf).decode(),
                },
            )
            assert conflict.status_code == 409

            # Valid dynamic upload of 21st PDF
            up_res = client.post(
                "/api/ingest/upload",
                json={
                    "filename": "NVIDIA_Jetson_Orin_NX_8GB_datasheet.pdf",
                    "content_base64": base64.b64encode(orin_nx_pdf).decode(),
                },
            )
            assert up_res.status_code == 200, up_res.text
            up_data = up_res.json()
            assert up_data["summary"]["products_written"] == 21
            diff = up_data["summary"]["diff"]
            assert diff["replayed"] > 0 and any(c["priority"] == "added" for c in diff["changes"])
            assert any("CUDA" in c["query"] for c in diff["affected"])
            assert len(up_data["uploads"]) == 1
            assert len(CatalogToolkit(out_sqlite).list_all_products()) == 20
            assert client.get("/api/catalog.xlsx").content == (server.WORKSPACE_DIR / out_xlsx.name).read_bytes()
            duplicate = client.post(
                "/api/ingest/upload",
                json={"filename": up_data["filename"], "content_base64": base64.b64encode(b"%PDF-invalid").decode()},
            )
            assert duplicate.status_code == 409
            assert (uploads_dir / up_data["filename"]).read_bytes() == orin_nx_pdf
            with monkeypatch.context() as m:
                def locked_workbook(**kwargs):
                    raise PermissionError("Workbook open")

                m.setattr(server, "run_ingestion", locked_workbook)
                assert client.delete("/api/ingest/uploads/" + up_data["filename"]).status_code == 409
                assert (uploads_dir / up_data["filename"]).read_bytes() == orin_nx_pdf
                assert client.post("/api/ingest/rescan").status_code == 409

            assert client.get("/api/health").json()["catalog_products"] == 21
            search_res = client.get("/api/catalog", params={"search": "L2 Cache"})
            assert search_res.status_code == 200
            assert search_res.json()["count"] == 1
            assert search_res.json()["products"][0]["product_name"] == "Jetson Orin NX 8GB"

            # Now AIB-MN33-S1 CUDA core query resolves deterministically across both PDFs!
            post_chat = client.post("/api/chat", json={"message": "How many CUDA cores does the Aetina AIB-MN33-S1 have?"})
            assert post_chat.status_code == 200
            post_data = post_chat.json()
            assert post_data["is_unanswerable"] is False
            assert "1024" in post_data["answer"]
            assert post_data["guardrail_audit"]["passed"] is True
            cite_files = {c["source_file"] for c in post_data["citations"]}
            assert "NVIDIA_Jetson_Orin_NX_8GB_datasheet.pdf" in cite_files

            # Direct unseen extra-spec lookup on uploaded PDF
            extra_chat = client.post("/api/chat", json={"message": "What is the L2 Cache Size of Jetson Orin NX 8GB?"})
            assert extra_chat.status_code == 200
            assert "2 MB" in extra_chat.json()["answer"]

            # Delete uploaded PDF -> cleanly reverts catalog & agent back to 20 SKUs
            del_res = client.delete("/api/ingest/uploads/NVIDIA_Jetson_Orin_NX_8GB_datasheet.pdf")
            assert del_res.status_code == 200
            assert del_res.json()["summary"]["products_written"] == 20
            assert del_res.json()["uploads"] == []
            assert client.get("/api/health").json()["catalog_products"] == 20
    finally:
        server.orchestrator = None
