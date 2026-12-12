"""
Phase 4 deterministic pipeline verification and pandas-backed empirical catalog audit.

Tests:
1. Strict zero-LLM / zero-ML AST and runtime isolation inside src/.
2. Single-run ingestion integrity across all 20 datasheet PDFs.
3. Three-tab Excel round-trip verification with pandas + openpyxl hover comments.
4. Hardware semantic rules (thermal separation, Base/Super & INT8/FP4 separation).
5. Honest missingness, EOL detection, prose enrichments, and SQLite mirror parity.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import sys
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from src.ingest import run_ingestion

ROOT_DIR = Path(__file__).resolve().parent.parent
requires_pdfs = pytest.mark.skipif(
    not any((ROOT_DIR / "datasheets").glob("*.pdf")), reason="Requires the source datasheets"
)

FORBIDDEN_INGESTION_IMPORTS = {
    "groq",
    "google",
    "google.genai",
    "google.generativeai",
    "openai",
    "anthropic",
    "langchain",
    "llama_index",
    "pydantic_ai",
    "pydantic_evals",
    "pandas",
    "httpx",
    "requests",
    "urllib.request",
    "transformers",
    "torch",
    "onnxruntime",
    "pymupdf",
    "fitz",
    "pymupdf_layout",
    "pymupdf4llm",
}


def test_zero_llm_or_ml_imports_in_src() -> None:
    src_files = sorted((ROOT_DIR / "src").rglob("*.py"))
    assert len(src_files) >= 5
    violations = []
    for py_file in src_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if alias.name in FORBIDDEN_INGESTION_IMPORTS or top in FORBIDDEN_INGESTION_IMPORTS:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if node.module in FORBIDDEN_INGESTION_IMPORTS or top in FORBIDDEN_INGESTION_IMPORTS:
                    violations.append(f"{py_file.name}: from {node.module}")
    assert not violations, f"Forbidden imports detected in src/: {violations}"


@requires_pdfs
def test_single_run_ingestion_isolated_tmp(tmp_path: Path) -> None:
    xlsx_out = tmp_path / "catalog.xlsx"
    sqlite_out = tmp_path / "catalog.sqlite"
    json_out = tmp_path / "catalog.json"

    stats = run_ingestion(
        input_dir=ROOT_DIR / "datasheets",
        output_xlsx=xlsx_out,
        output_sqlite=sqlite_out,
        output_json=json_out,
    )
    assert stats["pdfs_processed"] == 20
    assert stats["products_written"] == 20
    assert stats["provenance_rows"] >= 486
    assert stats["quality_reports"] == 20
    assert xlsx_out.exists() and sqlite_out.exists() and json_out.exists()


@requires_pdfs
def test_staged_exports_roll_back_on_publish_error(tmp_path, monkeypatch):
    from src import ingest

    source = tmp_path / "datasheets"
    source.mkdir()
    pdf = next((ROOT_DIR / "datasheets").glob("*.pdf"))
    (source / pdf.name).write_bytes(pdf.read_bytes())
    # A non-datasheet in the legacy upload folder must never even be opened.
    (source / "uploads").mkdir()
    (source / "uploads" / "personal.pdf").write_bytes(b"unrelated")
    paths = [tmp_path / f"catalog.{ext}" for ext in ("xlsx", "sqlite", "json")]
    for path in paths:
        path.write_bytes(b"original")
    replace = Path.replace

    def locked_database(self, target):
        if target == paths[1]:
            raise PermissionError("Database busy")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", locked_database)
    with pytest.raises(PermissionError):
        ingest.run_ingestion(source, *paths)
    assert all(path.read_bytes() == b"original" for path in paths)
    assert not list(tmp_path.glob(".ingest-*"))


def test_excel_roundtrip_pandas_and_hover_comments() -> None:
    xlsx_path = ROOT_DIR / "output" / "nvidia_marketplace_catalog.xlsx"
    assert xlsx_path.exists(), "Run src.ingest before running pipeline tests"

    df_cat = pd.read_excel(xlsx_path, sheet_name="Catalog")
    df_prov = pd.read_excel(xlsx_path, sheet_name="Spec_Provenance")
    df_qual = pd.read_excel(xlsx_path, sheet_name="Data_Quality_&_Coverage")

    assert len(df_cat) == 20
    assert len(df_qual) == 20
    table_prov = df_prov[df_prov["Extraction_Kind"] == "table"]
    assert len(table_prov) == 466
    unique_pairs = set(zip(table_prov["Spec_Type"], table_prov["Attribute"]))
    assert len(unique_pairs) == 77

    # Check page provenance ranges across single-page (15) and two-page (5) PDFs
    assert set(df_prov["Page_Number"].unique()).issubset({1, 2})
    assert (table_prov["Page_Number"] == 2).sum() > 0

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb["Catalog"]
    evidence_pages = set(zip(df_prov["Source_File"], df_prov["Page_Number"]))
    headers = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        source = row[headers.index("Source_File")].value
        for cell in row:
            if cell.value is not None:
                assert cell.comment is not None, cell.coordinate
                note = cell.comment.text
                pages = re.findall(rf"Source: {re.escape(source)}, Page (\d+)(?:–(\d+))?", note)
                assert pages, cell.coordinate
                for start, end in pages:
                    for page in range(int(start), int(end or start) + 1):
                        assert (source, page) in evidence_pages, cell.coordinate
    assert set(df_prov["Source_File"]) == set(df_cat["Source_File"])
    inputs = {p.name for p in (ROOT_DIR / "datasheets").glob("*.pdf")}
    if inputs:
        assert set(df_prov["Source_File"]) == inputs


def test_thermal_and_performance_domain_separation() -> None:
    xlsx_path = ROOT_DIR / "output" / "nvidia_marketplace_catalog.xlsx"
    df = pd.read_excel(xlsx_path, sheet_name="Catalog").set_index("Product_Name")

    # Module TTP & Junction stay strictly separate from ambient device temperature
    thor = df.loc["Jetson AGX Thor T5000"]
    assert thor["Module_Max_TTP_C"] == 80.0
    assert thor["Module_Max_Junction_C"] == 115.0
    assert pd.isna(thor["Device_Temp_Min_C"]) and pd.isna(thor["Device_Temp_Max_C"])
    assert thor["Perf_FP4_TFLOPS"] == 2070.0
    assert thor["Perf_INT8_Base_TOPS"] == 1035.0
    assert thor["PCIe_Max_Gen"] == "Gen5"
    assert thor["MIG_Capable"] == "Yes"

    # Partner ambient device temp stays separate from module limits
    aetina = df.loc["AIB-MN33-S1"]
    assert aetina["Device_Temp_Min_C"] == -25.0
    assert aetina["Device_Temp_Max_C"] == 80.0
    assert pd.isna(aetina["Module_Max_TTP_C"]) and pd.isna(aetina["Module_Max_Junction_C"])

    # Base vs Super mode separation
    orin_nx = df.loc["Jetson Orin NX 16GB"]
    assert orin_nx["Perf_INT8_Base_TOPS"] == 100.0
    assert orin_nx["Perf_INT8_Super_TOPS"] == 157.0
    assert orin_nx["Power_Max_W"] == 25.0
    assert orin_nx["Power_Super_Max_W"] == 40.0

    # IGX T5000 reports FP4 TFLOPS only (no INT8 TOPS row)
    igx_t5000 = df.loc["IGX T5000"]
    assert igx_t5000["Perf_FP4_TFLOPS"] == 2070.0
    assert pd.isna(igx_t5000["Perf_INT8_Base_TOPS"])
    assert igx_t5000["Part_Number"] == "900-23834-0080-000"
    assert igx_t5000["dGPU_Support"] == "No (use IGX T7000)"


def test_honest_missingness_eol_and_prose_enrichments() -> None:
    xlsx_path = ROOT_DIR / "output" / "nvidia_marketplace_catalog.xlsx"
    df = pd.read_excel(xlsx_path, sheet_name="Catalog").set_index("Product_Name")
    df_qual = pd.read_excel(xlsx_path, sheet_name="Data_Quality_&_Coverage").set_index("Product_Name")

    assert sorted(df[df["Lifecycle_Status"] == "EOL"].index.tolist()) == [
        "Jetson TX2",
        "NRU-120S",
        "reComputer Industrial J2012",
    ]
    assert sorted(df[df["Lifecycle_Status"] == "Active"].index.tolist()) == [
        "AIB-MN33-S1",
        "EAC-2100",
    ]
    assert (df["Lifecycle_Status"] == "Not Specified").sum() == 15

    # AI Blox omits Memory & PoE Port Count while listing PoE=Yes
    blox = df.loc["Blox - MX1010-1"]
    assert pd.isna(blox["Memory_GB"])
    assert blox["PoE_Supported"] == "Yes"
    assert pd.isna(blox["PoE_Ports"])
    assert blox["IP_Rating"] == "IP67"

    # Dev kit prose price & IGX Orin 700 dGPU / lifecycle prose
    dev_kit = df.loc["Jetson Orin Nano Super Developer Kit"]
    assert dev_kit["Price_USD"] == 249.0

    igx_700 = df.loc["IGX Orin 700"]
    assert "2033" in str(igx_700["Lifecycle_Horizon"])
    assert "dgpu" in str(igx_700["Perf_Caveat"]).lower()

    # Audit flags missing Orin NX 8GB module PDF for Aetina
    assert "Orin NX 8GB" in str(df_qual.loc["AIB-MN33-S1", "Caveats_Detected"])


def test_sqlite_mirror_matches_excel_and_supports_symbolic_filter() -> None:
    sqlite_path = ROOT_DIR / "output" / "catalog.sqlite"
    assert sqlite_path.exists()

    conn = sqlite3.connect(sqlite_path)
    try:
        rows = conn.execute(
            """
            SELECT product_name
            FROM products
            WHERE lifecycle_status = 'Active'
              AND poe_supported = 1
              AND can_ports >= 1
              AND cellular LIKE '%5G%'
              AND device_temp_min_c <= -20.0
            ORDER BY product_name
            """
        ).fetchall()
        assert [r[0] for r in rows] == ["AIB-MN33-S1", "EAC-2100"]

        # Verify JSON audit snapshot also exists and aligns
        cat_json = json.loads((ROOT_DIR / "output" / "catalog.json").read_text(encoding="utf-8"))
        assert cat_json["product_count"] == 20
    finally:
        conn.close()
