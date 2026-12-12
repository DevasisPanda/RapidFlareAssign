"""
Single-run CLI entrypoint for deterministic PDF datasheet ingestion (Zero-LLM / Zero-ML).

Usage:
    uv run --no-sync python -m src.ingest
    uv run --no-sync python -m src.ingest --input datasheets --output output/nvidia_marketplace_catalog.xlsx
"""

from __future__ import annotations

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict

from src.excel_writer import write_excel_catalog, write_json_catalog, write_sqlite_mirror
from src.normalizer import normalize_datasheets
from src.pdf_extractor import extract_all_datasheets
from src.revisions import pin_catalog, record_exports


def run_ingestion(
    input_dir: Path = Path("datasheets"),
    output_xlsx: Path = Path("output/nvidia_marketplace_catalog.xlsx"),
    output_sqlite: Path = Path("output/catalog.sqlite"),
    output_json: Path = Path("output/catalog.json"),
    *,
    include_uploads: bool = False,
    uploads_dir: Path | None = None,
    snapshot_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run end-to-end deterministic ingestion from PDFs to Excel, SQLite, and JSON."""
    extracted = extract_all_datasheets(input_dir, include_uploads, uploads_dir=uploads_dir)
    products, provenance, quality_reports = normalize_datasheets(extracted)
    # Stage next to each target so replacements stay on the same filesystem.
    # Publish SQLite last. A failed writer or locked workbook leaves the old catalog usable.
    outputs = [
        (output_xlsx, write_excel_catalog),
        (output_json, write_json_catalog),
        (output_sqlite, write_sqlite_mirror),
    ]
    if len({path.resolve() for path, _ in outputs}) != len(outputs):
        raise ValueError("Excel, SQLite and JSON require distinct output paths.")
    with ExitStack() as stack:
        staged = {}
        backups = {}
        for target, write in outputs:
            target.parent.mkdir(parents=True, exist_ok=True)
            folder = Path(stack.enter_context(TemporaryDirectory(dir=target.parent, prefix=".ingest-")))
            staged[target] = folder / target.name
            write(products, provenance, quality_reports, staged[target])
            if target.exists():
                backups[target] = folder / (target.name + ".previous")
                shutil.copyfile(target, backups[target])
        record_exports(staged[output_sqlite], staged[output_xlsx], staged[output_json])
        if snapshot_dir is not None:
            # Prepare the complete revision before switching the SQLite commit marker.
            pin_catalog(staged[output_sqlite], staged[output_xlsx], staged[output_json], snapshot_dir)
        published = []
        try:
            for target, pending in staged.items():
                pending.replace(target)
                published.append(target)
        except OSError:
            for target in reversed(published):
                if target in backups:
                    backups[target].replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise
    return {
        "pdfs_processed": len(extracted),
        "products_written": len(products),
        "provenance_rows": len(provenance),
        "quality_reports": len(quality_reports),
        "unmapped_attributes_count": sum(len(q.unmapped_attributes) for q in quality_reports),
        "layout_warnings_count": sum(len(q.layout_warnings) for q in quality_reports),
        "product_names": [p.product_name for p in products],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically ingest NVIDIA Marketplace datasheet PDFs into one Excel catalog."
    )
    parser.add_argument("--input", type=Path, default=Path("datasheets"), help="Folder containing PDF datasheets")
    parser.add_argument("--uploads-dir", type=Path, help="Optional additional folder of approved datasheet PDFs")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/nvidia_marketplace_catalog.xlsx"),
        help="Path to output Excel workbook",
    )
    parser.add_argument(
        "--sqlite",
        type=Path,
        default=Path("output/catalog.sqlite"),
        help="Path to SQLite runtime mirror",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("output/catalog.json"),
        help="Path to JSON snapshot",
    )
    args = parser.parse_args()

    stats = run_ingestion(
        input_dir=args.input,
        output_xlsx=args.output,
        output_sqlite=args.sqlite,
        output_json=args.json,
        include_uploads=args.uploads_dir is not None,
        uploads_dir=args.uploads_dir,
    )
    print(
        f"Ingestion complete: {stats['pdfs_processed']} PDFs -> "
        f"{stats['products_written']} catalog rows, "
        f"{stats['provenance_rows']} provenance records -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
