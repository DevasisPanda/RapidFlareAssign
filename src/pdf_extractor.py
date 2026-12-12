"""
Deterministic PDF datasheet table and Page-1 summary prose extractor.

Uses pdfplumber (pure Python pdfminer.six coordinate/line geometry) with ZERO
LLM, AI, or ONNX layout models. Cross-checked against PyMuPDF in verify_phase.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import pdfplumber

from src.models import ExtractedDatasheet, ProseExtraction, RawSpecRow


_PRICE_RE = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
_PN_RE = re.compile(r"\bP/N\s+([A-Za-z0-9-]+)")
_CPU_ARCH_RE = re.compile(
    r"(dual-Denver\s*\+\s*\d+-core\s+Cortex-A\d+|\d+-core\s+(?:Cortex-A[0-9A-Za-z]+|Neoverse-[0-9A-Za-z]+|Carmel))"
)
_LIFECYCLE_RE = re.compile(r"(\d+-year\s+lifecycle(?:\s*\([^)]+\))?)", re.IGNORECASE)
_PCIE_RE = re.compile(r"\bPCIe\s+(Gen\s*\d+)", re.IGNORECASE)
_POWER_NO_DGPU_RE = re.compile(r"(up to\s+\d+\s*W\s+without\s+dGPU)", re.IGNORECASE)
_COMPAT_RE = re.compile(r"\bcompatible\s+with\s+([^.;]+)", re.IGNORECASE)


def _clean_text(value: Optional[str]) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def _parse_prose_fields(title: str, summary: str, source_file: str) -> ProseExtraction:
    """Mine deterministic non-table facts from the Page-1 summary prose."""
    extracted: Dict[str, str] = {}

    price_usd: Optional[float] = None
    m_price = _PRICE_RE.search(summary)
    if m_price:
        parsed_price = float(m_price.group(1).replace(",", ""))
        if parsed_price > 0:
            price_usd = parsed_price
            extracted["Price (USD)"] = f"${m_price.group(1)}"

    pns = _PN_RE.findall(summary)
    part_number = pns[0] if pns else None
    secondary_pns = pns[1:] if len(pns) > 1 else []
    if part_number:
        extracted["Part Number"] = part_number

    cpu_arch: Optional[str] = None
    m_cpu = _CPU_ARCH_RE.search(summary)
    if m_cpu:
        cpu_arch = _clean_text(m_cpu.group(1))
        extracted["CPU Microarchitecture"] = cpu_arch

    dgpu_support: Optional[str] = None
    if re.search(r"\bno\s+dGPU\s+support\s*\(use\s+IGX\s+T7000\)", summary, re.IGNORECASE):
        dgpu_support = "No (use IGX T7000)"
        extracted["dGPU Support"] = dgpu_support
    elif re.search(r"\bno\s+dGPU\s+support", summary, re.IGNORECASE):
        dgpu_support = "No"
        extracted["dGPU Support"] = dgpu_support
    elif re.search(r"\bwith\s+dGPU\s+support\b", summary, re.IGNORECASE):
        dgpu_support = "Yes"
        extracted["dGPU Support"] = dgpu_support

    lifecycle_horizon: Optional[str] = None
    m_life = _LIFECYCLE_RE.search(summary)
    if m_life:
        lifecycle_horizon = _clean_text(m_life.group(1))
        extracted["Lifecycle Horizon"] = lifecycle_horizon

    pcie_gen: Optional[str] = None
    m_pcie = _PCIE_RE.search(summary)
    if m_pcie:
        pcie_gen = m_pcie.group(1).replace(" ", "")
        extracted["PCIe Generation (Prose)"] = pcie_gen

    mig_capable: Optional[bool] = None
    if re.search(r"\bMIG-capable\b", summary, re.IGNORECASE):
        mig_capable = True
        extracted["MIG Capable"] = "Yes"

    pin_compatible_with: Optional[str] = None
    if re.search(r"separate\s+SKU\s+from\s+Jetson\s+T5000.*pin-compatible\s+with\s+it", summary, re.IGNORECASE):
        pin_compatible_with = "Jetson T5000 (P/N 900-13834-0080-001)"
    else:
        m_pin = re.search(r"pin-compatible\s+with\s+([^.;]+)", summary, re.IGNORECASE)
        if m_pin:
            pin_compatible_with = _clean_text(m_pin.group(1))
        else:
            m_compat = _COMPAT_RE.search(summary)
            if m_compat:
                pin_compatible_with = _clean_text(m_compat.group(1))
    if pin_compatible_with:
        extracted["Pin / Carrier Compatibility"] = pin_compatible_with

    power_caveat: Optional[str] = None
    m_pwr = _POWER_NO_DGPU_RE.search(summary)
    if m_pwr:
        power_caveat = _clean_text(m_pwr.group(1))
        extracted["Power Caveat"] = power_caveat

    media_engines: Optional[str] = None
    m_media = re.search(r"\b(dual\s+NVDEC/NVENC)\b", summary, re.IGNORECASE)
    if m_media:
        media_engines = _clean_text(m_media.group(1))
        extracted["Media Engines"] = media_engines

    safety_features: Optional[str] = None
    safety_hits = re.findall(r"(optional\s+functional\s+safety|functional\s+safety|safety\s+MCU)", summary, re.IGNORECASE)
    if safety_hits:
        safety_features = ", ".join(dict.fromkeys(_clean_text(h) for h in safety_hits))
        extracted["Safety Features"] = safety_features

    net_hits: List[str] = []
    for pat in (
        r"integrated\s+dual\s+100Gb/s\s+ConnectX-7\s+and\s+BMC",
        r"QSFP28\s+4x25GbE,\s+5GbE\s+RJ45,\s+Wi-Fi\s+6E",
        r"\b4x\s+25GbE\b",
        r"\b25GbE\b",
        r"1x\s+GbE\s+\+\s+2x\s+GbE\s+PoE\s+PSE\s*\([^)]+\)",
        r"4\s+GigE\s+LAN\s+w/\s+2\s+PoE\+",
    ):
        m_net = re.search(pat, summary, re.IGNORECASE)
        if m_net:
            val = _clean_text(m_net.group(0))
            if not any(val in existing for existing in net_hits):
                net_hits.append(val)
    networking_highlights = "; ".join(net_hits) if net_hits else None
    if networking_highlights:
        extracted["Networking Highlights"] = networking_highlights

    return ProseExtraction(
        title=title,
        summary_text=summary,
        source_file=source_file,
        page_number=1,
        price_usd=price_usd,
        part_number=part_number,
        secondary_part_numbers=secondary_pns,
        cpu_architecture=cpu_arch,
        dgpu_support=dgpu_support,
        lifecycle_horizon=lifecycle_horizon,
        pcie_gen=pcie_gen,
        mig_capable=mig_capable,
        pin_compatible_with=pin_compatible_with,
        networking_highlights=networking_highlights,
        media_engines=media_engines,
        safety_features=safety_features,
        power_caveat=power_caveat,
        extracted_fields=extracted,
    )


def extract_datasheet(pdf_path: Path, max_pages: int = 60) -> ExtractedDatasheet:
    """
    Extract Page-1 prose block and all table rows across all pages of a PDF.

    Supports standard 3-column (Spec type | Attribute | Value) tables and gracefully
    adapts 2-column (Attribute | Value) or unstructured/prose-only layouts for dynamic uploads.
    Calls page.flush_cache() per page to keep memory bounded on multi-page PDFs.
    """
    raw_rows: List[RawSpecRow] = []
    layout_warnings: List[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            raise ValueError(f"PDF has 0 pages: {pdf_path}")
        if len(pdf.pages) > max_pages:
            raise ValueError(
                f"PDF '{pdf_path.name}' has {len(pdf.pages)} pages (max {max_pages} supported for synchronous ingestion)."
            )

        page1 = pdf.pages[0]
        found_tables = page1.find_tables()
        table_top_y = min(t.bbox[1] for t in found_tables) if found_tables else page1.height
        if table_top_y > 1.0:
            header_crop = page1.crop((0, 0, page1.width, min(page1.height, table_top_y)))
            header_text = header_crop.extract_text() or ""
        else:
            header_text = ""

        header_lines = [_clean_text(line) for line in header_text.splitlines() if _clean_text(line)]
        title = header_lines[0] if header_lines else pdf_path.stem
        summary_lines = [ln for ln in header_lines[1:] if ln.lower() != "specifications"]
        summary_text = " ".join(summary_lines)
        prose = _parse_prose_fields(title=title, summary=summary_text, source_file=pdf_path.name)

        for page_num, page in enumerate(pdf.pages, start=1):
            # Reuse the geometry already found to delimit the first-page summary.
            tables = found_tables if page_num == 1 else page.find_tables()
            page_rows_added = 0
            for tbl in tables:
                for row in tbl.extract():
                    if not row:
                        continue
                    cleaned = [_clean_text(cell) for cell in row]
                    if not any(cleaned):
                        continue
                    if len(cleaned) == 3:
                        spec_type, attr, val = cleaned
                        if spec_type.lower() == "spec type" and attr.lower() in {"attribute", "parameter"}:
                            continue
                    elif len(cleaned) == 2:
                        attr, val = cleaned
                        if attr.lower() in {"attribute", "parameter", "spec"} and val.lower() in {"value", "detail", "spec"}:
                            continue
                        spec_type = "General"
                        msg = "2-column table fallback used (mapped to Spec type='General')"
                        if msg not in layout_warnings:
                            layout_warnings.append(msg)
                    else:
                        non_empty = [c for c in cleaned if c]
                        if len(non_empty) >= 2:
                            spec_type = "General"
                            attr = non_empty[0]
                            val = " | ".join(non_empty[1:])
                            msg = f"Multi-column ({len(cleaned)}-col) fallback on p.{page_num}"
                            if msg not in layout_warnings:
                                layout_warnings.append(msg)
                        else:
                            continue

                    if not attr and not val:
                        continue
                    raw_rows.append(
                        RawSpecRow(
                            spec_type=spec_type or "General",
                            attribute=attr or "Note",
                            raw_value=val,
                            source_file=pdf_path.name,
                            page_number=page_num,
                        )
                    )
                    page_rows_added += 1

            # If a dynamic PDF page has no ruled tables (borderless/prose-only), capture text cleanly
            if page_rows_added == 0:
                page_txt = _clean_text(page.extract_text())
                if page_txt:
                    raw_rows.append(
                        RawSpecRow(
                            spec_type="Unstructured Page",
                            attribute=f"Page {page_num} Text",
                            raw_value=page_txt,
                            source_file=pdf_path.name,
                            page_number=page_num,
                        )
                    )
                    msg = f"No ruled table found on p.{page_num}; captured raw page text"
                    if msg not in layout_warnings:
                        layout_warnings.append(msg)
                elif not page_txt:
                    msg = f"No extractable text or table on p.{page_num} (scanned/image-only PDF requires OCR)"
                    if msg not in layout_warnings:
                        layout_warnings.append(msg)

            # Release pdfminer.six layout object cache after every page to prevent RSS growth
            page.flush_cache()

        page_count = len(pdf.pages)

    return ExtractedDatasheet(
        source_file=pdf_path.name,
        page_count=page_count,
        prose=prose,
        raw_rows=raw_rows,
        layout_warnings=layout_warnings,
    )


def extract_all_datasheets(
    input_dir: Path, include_uploads: bool = False, *, uploads_dir: Optional[Path] = None
) -> List[ExtractedDatasheet]:
    """
    Deterministically extract all PDF datasheets inside input_dir (and optional input_dir/uploads/)
    sorted by filename.
    """
    base_dir = Path(input_dir)
    seen_names = set()
    pdf_files: List[Path] = []

    for p in sorted(base_dir.glob("*.pdf")):
        seen_names.add(p.name.lower())
        pdf_files.append(p)

    uploads_dir = uploads_dir or base_dir / "uploads"
    if include_uploads and uploads_dir.is_dir():
        for p in sorted(uploads_dir.glob("*.pdf")):
            if p.name.lower() not in seen_names:
                seen_names.add(p.name.lower())
                pdf_files.append(p)

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")
    return [extract_datasheet(pdf_path) for pdf_path in pdf_files]
