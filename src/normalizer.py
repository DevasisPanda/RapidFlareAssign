"""
Deterministic semantic attribute normalizer and quality auditor (Zero-LLM).

Maps all 77 raw (Spec type, Attribute) pairs + Page-1 prose extractions into
typed NormalizedProduct records, lossless ProvenanceRecord lists, and
ProductQualityReport telemetry.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.models import (
    ExtractedDatasheet,
    NormalizedProduct,
    ProductQualityReport,
    ProvenanceRecord,
    RawSpecRow,
)

_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_RANGE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:[a-zA-Z°%]*)\s*[–-]\s*(-?\d+(?:\.\d+)?)")

# Every raw (spec_type, attribute) is explicitly mapped or handled below so 0/77 are silently dropped.
RAW_ATTRIBUTE_MAP: Dict[Tuple[str, str], str] = {
    ("Identity", "Manufacturer"): "manufacturer",
    ("Identity", "Product Line"): "product_line",
    ("Identity", "Device Type"): "device_type",
    ("Identity", "Lifecycle Status"): "lifecycle_status",
    ("Compatibility", "Compute Platforms"): "compute_platform",
    ("Compatibility", "Compute Module Families"): "compute_module_family",
    ("Compatibility", "Compute Modules"): "compatible_compute_modules",
    ("Compute", "GPU Architecture"): "gpu_architecture",
    ("Compute", "CPU Cores"): "cpu_cores",
    ("Compute", "GPU CUDA Cores"): "cuda_cores",
    ("Compute", "Tensor Cores"): "tensor_cores",
    ("Compute", "NVDLA Engines"): "nvdla_engines",
    ("Performance", "Max AI Performance (TOPS)"): "perf_int8_base_tops",
    ("Performance", "Max AI Performance, Super mode (TOPS)"): "perf_int8_super_tops",
    ("Performance", "Max FP4 AI Performance (TFLOPS)"): "perf_fp4_tflops",
    ("Performance", "Max FP32 TFLOPS"): "perf_fp32_base_tflops",
    ("Performance", "Max FP32 TFLOPS, Super mode"): "perf_fp32_super_tflops",
    ("Performance", "AI Performance Basis"): "perf_caveat",
    ("Memory", "Memory"): "memory_gb",
    ("Memory", "Memory Type"): "memory_type",
    ("Memory", "Memory Bandwidth (GB/s)"): "memory_bw_base_gbps",
    ("Memory", "Memory Bandwidth, Super mode (GB/s)"): "memory_bw_super_gbps",
    ("Storage", "Onboard Storage"): "onboard_storage_gb",
    ("Storage", '2.5" Drive Bays'): "drive_bays_2_5",
    ("Power", "Power Envelope"): "power_base_raw",
    ("Power", "Power Envelope, Super mode"): "power_super_raw",
    ("Power", "Power Input"): "power_input_v",
    ("Power", "Max Power Consumption"): "max_power_consumption_w",
    ("Power", "PoE Standard"): "poe_standard",
    ("Power", "PoE Total Power Budget (W)"): "poe_budget_w",
    ("Thermal", "Cooling"): "cooling_type",
    ("Thermal", "Min Operating Temp (device)"): "device_temp_min_c",
    ("Thermal", "Max Operating Temp (device)"): "device_temp_max_c",
    ("Thermal", "Operating Temp Condition"): "thermal_condition",
    ("Thermal", "Module Max TTP Temperature"): "module_max_ttp_c",
    ("Thermal", "Module Max Junction Temperature"): "module_max_junction_c",
    ("I/O", "Ethernet Ports"): "ethernet_ports",
    ("I/O", "Max Ethernet Speed"): "max_ethernet_speed",
    ("I/O", "PoE"): "poe_supported",
    ("I/O", "PoE Port Count"): "poe_ports",
    ("I/O", "SFP/QSFP Ports"): "sfp_qsfp_ports",
    ("I/O", "USB Ports"): "usb_ports",
    ("I/O", "CAN Bus"): "can_ports",
    ("I/O", "CAN Port Count"): "can_ports",
    ("I/O", "Serial COM"): "serial_ports",
    ("I/O", "Serial Port Count"): "serial_ports",
    ("I/O", "Digital IO"): "dio_total_channels",
    ("I/O", "Digital I/O Channels (Total)"): "dio_total_channels",
    ("I/O", "Digital Input Channels"): "dio_in_channels",
    ("I/O", "Digital Output Channels"): "dio_out_channels",
    ("I/O", "MIPI Camera Inputs"): "mipi_camera_inputs",
    ("I/O", "GMSL Camera Inputs"): "gmsl_camera_inputs",
    ("I/O", "HDMI"): "hdmi",
    ("I/O", "DisplayPort"): "displayport",
    ("I/O", "M.2 Slot"): "m2_supported",
    ("I/O", "M.2 Slot Count"): "m2_slots",
    ("I/O", "M.2 Slots (Key / Size)"): "m2_keys_sizes",
    ("I/O", "mPCIe"): "mini_pcie_slots",
    ("I/O", "Mini-PCIe Slot Count"): "mini_pcie_slots",
    ("I/O", "SIM Slot"): "sim_slot",
    ("I/O", "SD/TF Card"): "sd_tf_card",
    ("I/O", "PCIe Max Generation"): "pcie_max_gen",
    ("Connectivity", "WiFi/Bluetooth"): "wifi_bluetooth",
    ("Connectivity", "Cellular"): "cellular",
    ("Mechanical", "Form Factor"): "form_factor",
    ("Mechanical", "Dimensions"): "dimensions_mm",
    ("Mechanical", "Weight"): "weight_g",
    ("Mechanical", "Mounting Type"): "mounting_type",
    ("Mechanical", "IP Rating"): "ip_rating",
    ("Mechanical", "Shock Rating"): "shock_rating",
    ("Mechanical", "Vibration Rating"): "vibration_rating",
    ("Environmental", "Humidity Rating"): "humidity_rating",
    ("Software", "SDK Support"): "sdk_support",
    ("Compliance", "Certifications"): "certifications",
    ("Application", "Application Domains"): "application_domains",
    ("Ecosystem", "Marketplace Listings"): "marketplace_listings",
    ("Ecosystem", "Partner Programs"): "partner_programs",
}

# Case-insensitive fallback map + common OEM synonyms used only for dynamically uploaded
# datasheets (strict_attributes=False) when a 2-column or custom vendor layout is encountered.
_ATTR_BY_LOWER_NAME: Dict[str, Tuple[str, str]] = {
    attr.lower(): (spec_type, attr) for (spec_type, attr) in RAW_ATTRIBUTE_MAP
}
_DYNAMIC_ATTR_ALIASES: Dict[str, Tuple[str, str]] = {
    **_ATTR_BY_LOWER_NAME,
    "cuda cores": ("Compute", "GPU CUDA Cores"),
    "ai performance": ("Performance", "Max AI Performance (TOPS)"),
    "max ai performance": ("Performance", "Max AI Performance (TOPS)"),
    "power": ("Power", "Power Envelope"),
    "power consumption": ("Power", "Max Power Consumption"),
    "storage": ("Storage", "Onboard Storage"),
}
_PRODUCT_NAME_ATTRS = {"product", "product name", "model", "model name", "sku"}


def _resolve_dynamic_attribute_key(attribute: str) -> Optional[Tuple[str, str]]:
    return _DYNAMIC_ATTR_ALIASES.get(attribute.strip().lower())


def _parse_first_float(text: str) -> Optional[float]:
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


def _parse_first_int(text: str) -> Optional[int]:
    val = _parse_first_float(text)
    return int(round(val)) if val is not None else None


def _parse_watt_range(text: str) -> Tuple[Optional[float], Optional[float]]:
    m = _RANGE_RE.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    single = _parse_first_float(text)
    return single, single


def _normalize_single_datasheet(
    doc: ExtractedDatasheet,
    strict_attributes: bool = False,
) -> Tuple[NormalizedProduct, List[ProvenanceRecord], ProductQualityReport]:
    prose = doc.prose
    product_name = prose.title
    if not strict_attributes:
        explicit_prod = next(
            (r.raw_value.strip() for r in doc.raw_rows if r.attribute.strip().lower() in _PRODUCT_NAME_ATTRS and r.raw_value.strip()),
            None,
        )
        if explicit_prod and (len(product_name) > 65 or product_name.endswith(".") or explicit_prod.lower() in product_name.lower()):
            product_name = explicit_prod
        elif len(product_name) > 75 or product_name.endswith("."):
            product_name = Path(doc.source_file).stem.replace("_datasheet", "").replace("_", " ").strip()

    fields: Dict[str, object] = {
        "product_name": product_name,
        "source_file": doc.source_file,
        "page_count": doc.page_count,
        "summary_text": prose.summary_text,
    }
    page_span = "Page 1" if doc.page_count == 1 else f"Page 1–{doc.page_count}"
    document = f"Source: {doc.source_file}, {page_span}"
    cell_sources: Dict[str, str] = {
        "product_name": (
            f"Source: {doc.source_file}, Page 1 | Product title"
            if product_name == prose.title and product_name != Path(doc.source_file).stem
            else f"Derived: Product name from filename | {document}"
        ),
        "source_file": f"Derived: Input PDF filename | {document}",
        "page_count": f"Derived: PDF page count | {document}",
        "pages_extracted": f"Derived: Pages with extracted evidence | {document}",
    }
    if not strict_attributes and doc.raw_rows:
        for row in doc.raw_rows:
            if row.attribute.strip().lower() in _PRODUCT_NAME_ATTRS and row.raw_value.strip() == product_name:
                cell_sources["product_name"] = f"Source: {row.source_file}, Page {row.page_number} | {row.spec_type}: {row.attribute}"
                break
    provenance_records: List[ProvenanceRecord] = []
    pages_seen = set()
    unmapped_attrs: List[str] = []

    # 1. Record lossless summary prose provenance + deterministic prose enrichments
    if prose.summary_text:
        pages_seen.add(1)
        provenance_records.append(
            ProvenanceRecord(
                product_name=product_name,
                spec_type="Prose Summary",
                attribute="Summary Text",
                raw_value=prose.summary_text,
                extraction_kind="prose_summary",
                source_file=doc.source_file,
                page_number=1,
            )
        )
        cell_sources["summary_text"] = f"Source: {doc.source_file}, Page 1 | Prose Summary"

    prose_field_mapping = [
        ("price_usd", prose.price_usd, "Price (USD)"),
        ("part_number", prose.part_number, "Part Number"),
        ("cpu_architecture", prose.cpu_architecture, "CPU Microarchitecture"),
        ("dgpu_support", prose.dgpu_support, "dGPU Support"),
        ("lifecycle_horizon", prose.lifecycle_horizon, "Lifecycle Horizon"),
        ("mig_capable", prose.mig_capable, "MIG Capable"),
        ("pin_compatible_with", prose.pin_compatible_with, "Pin / Carrier Compatibility"),
    ]
    prose_enriched_fields: List[str] = []
    for target_col, val, attr_label in prose_field_mapping:
        if val is not None:
            fields[target_col] = val
            prose_enriched_fields.append(target_col)
            cell_sources[target_col] = f"Source: {doc.source_file}, Page 1 | Prose Regex ({attr_label})"
            provenance_records.append(
                ProvenanceRecord(
                    product_name=product_name,
                    spec_type="Prose Enrichment",
                    attribute=attr_label,
                    raw_value=str(val),
                    extraction_kind="prose_regex",
                    source_file=doc.source_file,
                    page_number=1,
                )
            )
    if prose.pcie_gen:
        fields["pcie_max_gen"] = prose.pcie_gen
        prose_enriched_fields.append("pcie_max_gen")
        cell_sources["pcie_max_gen"] = f"Source: {doc.source_file}, Page 1 | Prose Regex (PCIe)"
        provenance_records.append(
            ProvenanceRecord(
                product_name=product_name,
                spec_type="Prose Enrichment",
                attribute="PCIe Generation",
                raw_value=prose.pcie_gen,
                extraction_kind="prose_regex",
                source_file=doc.source_file,
                page_number=1,
            )
        )

    # 2. Process every raw table row losslessly
    raw_by_key: Dict[Tuple[str, str], RawSpecRow] = {}
    conflicts: set[Tuple[str, str]] = set()
    layout_warnings = list(doc.layout_warnings)
    extra_specs: Dict[str, str] = {}
    for row in doc.raw_rows:
        pages_seen.add(row.page_number)
        key = (row.spec_type, row.attribute)
        provenance_records.append(
            ProvenanceRecord(
                product_name=product_name,
                spec_type=row.spec_type,
                attribute=row.attribute,
                raw_value=row.raw_value,
                extraction_kind="unstructured" if row.spec_type == "Unstructured Page" else "table",
                source_file=row.source_file,
                page_number=row.page_number,
            )
        )
        canonical = key if key in RAW_ATTRIBUTE_MAP else (
            None if strict_attributes else _resolve_dynamic_attribute_key(row.attribute)
        )
        if canonical:
            if canonical in conflicts:
                continue
            previous = raw_by_key.get(canonical)
            if previous is None:
                raw_by_key[canonical] = row
            elif previous.raw_value != row.raw_value:
                del raw_by_key[canonical]
                conflicts.add(canonical)
                layout_warnings.append(
                    f"Conflicting {canonical[0]} / {canonical[1]} values on pages "
                    f"{previous.page_number} and {row.page_number}. Withheld pending variant review."
                )
        elif not strict_attributes and row.attribute.strip().lower() in _PRODUCT_NAME_ATTRS:
            # Explicit Product/Model row already normalized product_name cleanly
            cell_sources.setdefault(
                "product_name",
                f"Source: {row.source_file}, Page {row.page_number} | {row.spec_type}: {row.attribute}",
            )
        else:
            label = f"{row.spec_type} | {row.attribute}"
            if label in extra_specs and extra_specs[label] != row.raw_value:
                layout_warnings.append(f"Conflicting extra field {label}. Review all source rows.")
                label += f" (page {row.page_number}, row {len(provenance_records)})"
            unmapped_attrs.append(label)
            extra_specs[label] = row.raw_value
            cell_sources[f"extra:{label}"] = (
                f"Source: {row.source_file}, Page {row.page_number} | Unmapped Attribute"
            )

    if unmapped_attrs and strict_attributes:
        raise ValueError(f"Unmapped raw attributes in {doc.source_file}: {unmapped_attrs}")

    # 3. Populate curated typed columns deterministically
    int_fields = {
        "cpu_cores",
        "cuda_cores",
        "tensor_cores",
        "nvdla_engines",
        "drive_bays_2_5",
        "ethernet_ports",
        "poe_ports",
        "sfp_qsfp_ports",
        "usb_ports",
        "dio_total_channels",
        "dio_in_channels",
        "dio_out_channels",
        "mipi_camera_inputs",
        "gmsl_camera_inputs",
        "m2_slots",
        "mini_pcie_slots",
        "can_ports",
        "serial_ports",
    }
    float_fields = {
        "perf_int8_base_tops",
        "perf_int8_super_tops",
        "perf_fp4_tflops",
        "perf_fp32_base_tflops",
        "perf_fp32_super_tflops",
        "memory_gb",
        "memory_bw_base_gbps",
        "memory_bw_super_gbps",
        "onboard_storage_gb",
        "max_power_consumption_w",
        "poe_budget_w",
        "device_temp_min_c",
        "device_temp_max_c",
        "module_max_ttp_c",
        "module_max_junction_c",
        "weight_g",
    }

    # Apply boolean indicators first so explicit count rows cleanly take precedence
    boolean_only_attrs = {
        ("I/O", "CAN Bus"),
        ("I/O", "Serial COM"),
        ("I/O", "Digital IO"),
        ("I/O", "mPCIe"),
    }

    for key, row in raw_by_key.items():
        target = RAW_ATTRIBUTE_MAP[key]
        src_note = f"Source: {row.source_file}, Page {row.page_number} | {row.spec_type}: {row.attribute}"

        if key in boolean_only_attrs:
            # Only note if count column wasn't present; integer counts override below
            continue

        if target == "poe_supported":
            fields["poe_supported"] = row.raw_value.lower() == "yes"
            cell_sources["poe_supported"] = src_note
            continue
        if target == "m2_supported":
            fields["m2_supported"] = row.raw_value.lower() == "yes"
            cell_sources["m2_supported"] = src_note
            continue

        if target in int_fields:
            parsed_int = _parse_first_int(row.raw_value)
            if parsed_int is not None:
                fields[target] = parsed_int
                cell_sources[target] = src_note
        elif target in float_fields:
            parsed_float = _parse_first_float(row.raw_value)
            if parsed_float is not None:
                fields[target] = parsed_float
                cell_sources[target] = src_note
        elif target == "power_base_raw":
            fields["power_base_raw"] = row.raw_value
            p_min, p_max = _parse_watt_range(row.raw_value)
            fields["power_min_w"] = p_min
            fields["power_max_w"] = p_max
            cell_sources["power_base_raw"] = src_note
            cell_sources["power_min_w"] = src_note
            cell_sources["power_max_w"] = src_note
        elif target == "power_super_raw":
            fields["power_super_raw"] = row.raw_value
            _, p_smax = _parse_watt_range(row.raw_value)
            fields["power_super_max_w"] = p_smax
            cell_sources["power_super_raw"] = src_note
            cell_sources["power_super_max_w"] = src_note
        else:
            fields[target] = row.raw_value
            cell_sources[target] = src_note

    # Fallback if a boolean flag existed without an explicit count row (e.g. Digital IO without Total)
    for (spec_type, attr), target in (
        (("I/O", "CAN Bus"), "can_ports"),
        (("I/O", "Serial COM"), "serial_ports"),
        (("I/O", "mPCIe"), "mini_pcie_slots"),
        (("I/O", "Digital IO"), "dio_total_channels"),
    ):
        if target not in fields and (spec_type, attr) in raw_by_key:
            row = raw_by_key[(spec_type, attr)]
            if row.raw_value.lower() == "yes":
                # Keep numeric count unknown rather than inventing a count
                cell_sources.setdefault(
                    target,
                    f"Source: {row.source_file}, Page {row.page_number} | {attr}=Yes (count unspecified)",
                )

    # 4. Deterministic derivations & hardware caveats (explicitly tracked!)
    derived_fields: List[str] = []

    if not fields.get("manufacturer"):
        platform = str(fields.get("compute_platform") or "")
        if doc.source_file.startswith("NVIDIA_") or platform.startswith("NVIDIA"):
            fields["manufacturer"] = "NVIDIA"
            fields["manufacturer_is_derived"] = True
            derived_fields.append("manufacturer")
            if platform.startswith("NVIDIA"):
                cell_sources["manufacturer"] = "Derived: Inferred from platform | " + cell_sources["compute_platform"]
            else:
                cell_sources["manufacturer"] = f"Derived: Inferred from filename | {document}"

    dev_type = str(fields.get("device_type") or "")
    if dev_type == "System-on-Module":
        fields["product_category"] = "NVIDIA Module (SoM)"
    elif dev_type in {"Developer Kit", "Board Kit"}:
        fields["product_category"] = f"NVIDIA {dev_type}"
    elif fields.get("manufacturer") and not fields.get("manufacturer_is_derived"):
        fields["product_category"] = "Partner Edge System"
    derived_fields.append("product_category")
    category_key = "manufacturer" if fields.get("product_category") == "Partner Edge System" else "device_type"
    cell_sources["product_category"] = "Derived: Product classification | " + cell_sources.get(category_key, document)

    # Enrich perf_caveat with critical prose constraints (e.g., IGX Orin 700 dGPU TOPS)
    caveat_parts: List[str] = []
    if fields.get("perf_caveat"):
        caveat_parts.append(str(fields["perf_caveat"]))
    if prose.power_caveat and "without dgpu" in prose.power_caveat.lower():
        caveat_parts.append("Confirm the dGPU configuration for peak performance")
    if prose.power_caveat and prose.power_caveat not in " ".join(caveat_parts):
        caveat_parts.append(prose.power_caveat)
    if caveat_parts:
        fields["perf_caveat"] = "; ".join(caveat_parts)
        if prose.power_caveat:
            existing = cell_sources.get("perf_caveat", "")
            cell_sources["perf_caveat"] = (
                f"Derived: Configuration warning from power conditions | Source: {doc.source_file}, Page 1"
                + (f" | {existing}" if existing else "")
            )

    if not fields.get("lifecycle_status"):
        fields["lifecycle_status"] = "Not Specified"
        cell_sources["lifecycle_status"] = f"Derived: No lifecycle status found in extracted fields | {document}"
        derived_fields.append("lifecycle_status")
    fields["pages_extracted"] = ", ".join(str(p) for p in sorted(pages_seen))
    fields["extra_specs"] = extra_specs
    if extra_specs:
        cell_sources["extra_specs"] = "\n".join(
            f"{label}: {cell_sources['extra:' + label]}" for label in extra_specs
        )
    fields["cell_sources"] = cell_sources

    product = NormalizedProduct(**fields)

    # 5. Build Data Quality & Caveat Telemetry
    missing_key_fields: List[str] = []
    if product.lifecycle_status == "Not Specified":
        missing_key_fields.append("lifecycle_status")
    if product.memory_gb is None:
        missing_key_fields.append("memory_gb")
    if product.device_type is None:
        missing_key_fields.append("device_type")
    if product.cuda_cores is None:
        missing_key_fields.append("cuda_cores (partner chassis omits SoM core counts)")
    if product.device_temp_min_c is None and product.module_max_ttp_c is None and product.module_max_junction_c is None:
        missing_key_fields.append("thermal_ratings")

    caveats_detected: List[str] = []
    if product.lifecycle_status == "EOL":
        caveats_detected.append("EOL (End-of-Life)")
    if product.perf_caveat:
        caveats_detected.append(product.perf_caveat)
    if product.dgpu_support and "no" in product.dgpu_support.lower():
        caveats_detected.append(f"dGPU: {product.dgpu_support}")
    if product.perf_int8_super_tops is not None or product.power_super_max_w is not None:
        caveats_detected.append("Has Super Mode (separate Base vs Super ratings)")
    if product.thermal_condition:
        caveats_detected.append(f"Thermal condition: {product.thermal_condition}")

    populated_count = sum(
        1
        for k, v in product.model_dump(exclude={"cell_sources", "manufacturer_is_derived", "extra_specs"}).items()
        if v is not None and v != "" and v != "Not Specified"
    ) + len(extra_specs)

    quality = ProductQualityReport(
        product_name=product.product_name,
        source_file=product.source_file,
        page_count=product.page_count,
        table_rows_extracted=sum(row.spec_type != "Unstructured Page" for row in doc.raw_rows),
        populated_catalog_fields=populated_count,
        derived_fields=derived_fields,
        prose_enriched_fields=prose_enriched_fields,
        missing_key_fields=missing_key_fields,
        caveats_detected=caveats_detected,
        unmapped_attributes=unmapped_attrs,
        layout_warnings=layout_warnings,
    )

    return product, provenance_records, quality


def normalize_datasheets(
    docs: List[ExtractedDatasheet],
    strict_attributes: bool = False,
) -> Tuple[List[NormalizedProduct], List[ProvenanceRecord], List[ProductQualityReport]]:
    """Normalize all extracted datasheets into catalog rows, provenance, and audit telemetry."""
    products: List[NormalizedProduct] = []
    all_provenance: List[ProvenanceRecord] = []
    quality_reports: List[ProductQualityReport] = []
    seen_names: Dict[str, str] = {}

    normalized = [_normalize_single_datasheet(doc, strict_attributes=strict_attributes) for doc in docs]
    counts = Counter(prod.product_name.casefold() for prod, _, _ in normalized)
    for doc, (prod, prov, qual) in zip(docs, normalized):
        lower_name = prod.product_name.casefold()
        if counts[lower_name] > 1 or lower_name in seen_names:
            old_name = prod.product_name
            unique_name = f"{old_name} ({doc.source_file})"
            suffix_idx = 2
            while unique_name.lower() in seen_names:
                unique_name = f"{old_name} ({doc.source_file} #{suffix_idx})"
                suffix_idx += 1
            notes = dict(prod.cell_sources)
            notes["product_name"] = "Derived: Appended source filename to distinguish revisions | " + notes["product_name"]
            prod = prod.model_copy(update={"product_name": unique_name, "cell_sources": notes})
            prov = [r.model_copy(update={"product_name": unique_name}) for r in prov]
            qual = qual.model_copy(
                update={
                    "product_name": unique_name,
                    "layout_warnings": [
                        *qual.layout_warnings,
                        f"Duplicate product_name '{old_name}' requires a source filename. Displayed as '{unique_name}'",
                    ],
                }
            )
            lower_name = unique_name.lower()

        seen_names[lower_name] = doc.source_file
        products.append(prod)
        all_provenance.extend(prov)
        quality_reports.append(qual)

    for product, quality in zip(products, quality_reports):
        module = product.compatible_compute_modules
        if module and module.lower() not in seen_names:
            quality.caveats_detected.append(f"References {module} (no exact standalone datasheet in this catalog)")

    return products, all_provenance, quality_reports
