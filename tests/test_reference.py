"""Fixed values transcribed from the original supplier PDFs, independent of the parser outputs."""
import json
import re
from pathlib import Path

from openpyxl import load_workbook

from agent.catalog_tools import CatalogToolkit
from src.excel_writer import CATALOG_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def check_reference():
    reference = json.loads(Path(__file__).with_name("reference_fields.json").read_text(encoding="utf8"))
    products = {p["source_file"]: p for p in CatalogToolkit(ROOT / "output/catalog.sqlite").list_all_products()}
    assert set(reference) == set(products) and len(reference) == 20
    book = load_workbook(ROOT / "output/nvidia_marketplace_catalog.xlsx")
    failures = []
    values = pages = total = 0
    try:
        rows = book["Catalog"].iter_rows()
        headers = [cell.value for cell in next(rows)]
        columns = {key: headers.index(label) for label, key in CATALOG_COLUMNS}
        for row in rows:
            source = row[columns["source_file"]].value
            product = products[source]
            for page, facts in reference[source].items():
                for field, expected in facts.items():
                    total += 1
                    cell = row[columns[field]]
                    value_ok = cell.value == product[field] == expected
                    note = cell.comment.text if cell.comment else ""
                    page_ok = (product["field_pages"].get(field) == int(page) and
                               re.search(rf"{re.escape(source)}, Page {page}\b", note) is not None)
                    values += value_ok
                    pages += page_ok
                    if not value_ok or not page_ok:
                        failures.append((source, field, expected, cell.value, product[field], page, note))
    finally:
        book.close()
    report = f"{values}/{total} field values and {pages}/{total} source pages match the fixed PDF reference in Excel and SQLite"
    assert total == 100 and not failures, (report, failures)
    return report


def test_reference_values_and_pages():
    check_reference()
