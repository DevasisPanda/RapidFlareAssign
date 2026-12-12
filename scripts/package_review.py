"""Package the verified release from an explicit list of distributable files."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import load_workbook
import pymupdf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.revisions import digest, verify_exports

FILES = [
    ".env.example", ".gitignore", "README.md", "IMPLEMENTATION.md", "render.yaml", ".python-version", "pyproject.toml", "uv.lock", "requirements.txt",
    "agent/__init__.py", "agent/catalog_tools.py", "agent/evals.py", "agent/guardrails.py",
    "agent/orchestrator.py", "agent/provider_manager.py", "agent/server.py", "agent/trace_store.py",
    "agent/static/index.html", "agent/requirements.py", "agent/selection.py", "agent/changes.py",
    "src/__init__.py", "src/models.py", "src/pdf_extractor.py", "src/normalizer.py",
    "src/excel_writer.py", "src/ingest.py", "src/revisions.py",
    "scripts/verify_phase.py", "scripts/package_review.py", "scripts/record_demo.py",
    "tests/reference_fields.json", "tests/test_reference.py", "tests/test_selection.py", "tests/test_public_demo.py",
    "tests/__init__.py", "tests/conftest.py", "tests/test_pipeline.py", "tests/test_agent_eval.py",
    "tests/test_dynamic_ingest.py", "tests/test_security_telemetry_feedback.py", "tests/test_architecture.py",
    "output/catalog.json", "output/catalog.sqlite", "output/nvidia_marketplace_catalog.xlsx",
    "output/verification_report.json", "output/eval_scorecard.json",
]


def check_outputs(root: Path) -> None:
    output = root / "output"
    verify_exports(output / "catalog.sqlite", output / "nvidia_marketplace_catalog.xlsx", output / "catalog.json")
    report = json.loads((output / "verification_report.json").read_text(encoding="utf-8"))
    if not report["all_passed"] or [p["phase"] for p in report["phases"] if p["passed"]] != list(range(9)):
        raise ValueError("Run the full verification suite successfully before packaging.")
    score = json.loads((output / "eval_scorecard.json").read_text(encoding="utf-8"))
    if score.get("catalog_revision") != digest(output / "catalog.sqlite"):
        raise ValueError("The scorecard belongs to a different catalog revision.")
    if (score["mode"], score["custom_case_count"], score["total_cases"], score["passed_cases"]) != (
        "deterministic-offline", 0, 24, 24
    ):
        raise ValueError("Expected the 24-case built-in offline scorecard.")
    catalog = json.loads((output / "catalog.json").read_text(encoding="utf-8"))
    sources = {p["source_file"] for p in catalog["products"]}
    if len(sources) != 20 or len(catalog["products"]) != 20 or not all(s.endswith("_datasheet.pdf") for s in sources):
        raise ValueError("The release requires exactly the 20 baseline datasheets.")
    originals = {p.name for p in (root / "datasheets").glob("*.pdf")}
    if originals and originals != sources:
        raise ValueError("Release sources differ from the original PDFs.")
    with closing(sqlite3.connect((output / "catalog.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Catalog database integrity check failed.")
        for table in ("products", "spec_provenance", "data_quality"):
            if {row[0] for row in db.execute(f"SELECT DISTINCT source_file FROM {table}")} != sources:
                raise ValueError(f"Unexpected sources in {table}.")
    book = load_workbook(output / "nvidia_marketplace_catalog.xlsx", read_only=True)
    try:
        for sheet in book:
            rows = sheet.values
            column = next(rows).index("Source_File")
            if {row[column] for row in rows} != sources:
                raise ValueError(f"Unexpected sources in {sheet.title}.")
    finally:
        book.close()


def check_sales_pdf(document: pymupdf.Document, workbook: Path) -> None:
    if len(document) != 2 or document.embfile_names() != [workbook.name]:
        raise ValueError("Expected the two-page Sales handoff with exactly one workbook.")
    if not any(link.get("file") == "../" + workbook.name for link in document[0].get_links()):
        raise ValueError("The Sales handoff is missing its relative workbook link.")


def sync_sales_workbook(output: Path, staging: Path) -> None:
    """Keep the attachment and the published Excel download byte-for-byte identical."""
    workbook = output / "nvidia_marketplace_catalog.xlsx"
    target = output / "pdf" / "RapidFlare-demo-pack.pdf"
    staged = staging / target.name
    contents = workbook.read_bytes()
    with pymupdf.open(target) as pdf:
        check_sales_pdf(pdf, workbook)
        if pdf.embfile_get(workbook.name) == contents:
            return
        metadata = pdf.embfile_info(workbook.name)
        pdf.embfile_del(workbook.name)
        pdf.embfile_add(workbook.name, contents, filename=workbook.name, desc=metadata.get("description"))
        pdf.save(staged, garbage=4, deflate=True)
    with pymupdf.open(staged) as pdf:
        check_sales_pdf(pdf, workbook)
        if pdf.embfile_get(workbook.name) != contents:
            raise ValueError("The embedded workbook failed verification.")
    staged.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run pytest in an extracted PDF-free copy.")
    parser.add_argument("--sync-sales-pack", action="store_true", help="Refresh the separate local Sales PDF.")
    args = parser.parse_args()
    dest = ROOT / "output" / "RapidFlare-review.zip"
    with TemporaryDirectory(dir=dest.parent) as temp:
        check_outputs(ROOT)
        if args.sync_sales_pack:
            sync_sales_workbook(dest.parent, Path(temp))
        staged = Path(temp) / dest.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name in FILES:
                archive.write(ROOT / name, name)
        with ZipFile(staged) as archive:
            if archive.testzip() is not None or sorted(archive.namelist()) != sorted(FILES):
                raise ValueError("Archive contents failed verification.")
            with TemporaryDirectory() as unpacked:
                archive.extractall(unpacked)
                check_outputs(Path(unpacked))
                if args.test:
                    subprocess.run(
                        [sys.executable, "-m", "pytest", "-q", "--tb=short"],
                        cwd=unpacked, check=True, env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
                    )
        staged.replace(dest)
    print(f"Checked {len(FILES)} files and created {dest}")


if __name__ == "__main__":
    main()
