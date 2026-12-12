"""
Production 3-tab Excel catalog, SQLite runtime mirror, and JSON exporter (Zero-LLM).

Writes:
  1. output/nvidia_marketplace_catalog.xlsx
     - Tab 1: Catalog (20 curated rows + Excel hover provenance comments + EOL highlights)
     - Tab 2: Spec_Provenance (lossless audit of all 466 table rows + prose summaries)
     - Tab 3: Data_Quality_&_Coverage (per-SKU completeness, derived tags, caveats)
  2. output/catalog.sqlite (relational runtime database for symbolic TableRAG queries)
  3. output/catalog.json (canonical machine-readable export + quality telemetry)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, List, Tuple

import openpyxl
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.models import NormalizedProduct, ProductQualityReport, ProvenanceRecord


# Ordered tuple of (Excel Column Header, NormalizedProduct attribute name)
CATALOG_COLUMNS: List[Tuple[str, str]] = [
    ("Product_Name", "product_name"),
    ("Category", "product_category"),
    ("Manufacturer", "manufacturer"),
    ("Product_Line", "product_line"),
    ("Device_Type", "device_type"),
    ("Lifecycle_Status", "lifecycle_status"),
    ("Compute_Platform", "compute_platform"),
    ("Compute_Module_Family", "compute_module_family"),
    ("Compatible_Compute_Modules", "compatible_compute_modules"),
    ("Part_Number", "part_number"),
    ("Price_USD", "price_usd"),
    ("Lifecycle_Horizon", "lifecycle_horizon"),
    ("GPU_Architecture", "gpu_architecture"),
    ("CPU_Cores", "cpu_cores"),
    ("CPU_Architecture", "cpu_architecture"),
    ("CUDA_Cores", "cuda_cores"),
    ("Tensor_Cores", "tensor_cores"),
    ("NVDLA_Engines", "nvdla_engines"),
    ("Perf_INT8_Base_TOPS", "perf_int8_base_tops"),
    ("Perf_INT8_Super_TOPS", "perf_int8_super_tops"),
    ("Perf_FP4_TFLOPS", "perf_fp4_tflops"),
    ("Perf_FP32_Base_TFLOPS", "perf_fp32_base_tflops"),
    ("Perf_FP32_Super_TFLOPS", "perf_fp32_super_tflops"),
    ("Perf_Caveat", "perf_caveat"),
    ("Memory_GB", "memory_gb"),
    ("Memory_Type", "memory_type"),
    ("Memory_BW_Base_GBps", "memory_bw_base_gbps"),
    ("Memory_BW_Super_GBps", "memory_bw_super_gbps"),
    ("Onboard_Storage_GB", "onboard_storage_gb"),
    ("Drive_Bays_2_5", "drive_bays_2_5"),
    ("Power_Base_Envelope", "power_base_raw"),
    ("Power_Min_W", "power_min_w"),
    ("Power_Max_W", "power_max_w"),
    ("Power_Super_Envelope", "power_super_raw"),
    ("Power_Super_Max_W", "power_super_max_w"),
    ("Power_Input_V", "power_input_v"),
    ("Max_Power_Consumption_W", "max_power_consumption_w"),
    ("Cooling_Type", "cooling_type"),
    ("Device_Temp_Min_C", "device_temp_min_c"),
    ("Device_Temp_Max_C", "device_temp_max_c"),
    ("Thermal_Condition", "thermal_condition"),
    ("Module_Max_TTP_C", "module_max_ttp_c"),
    ("Module_Max_Junction_C", "module_max_junction_c"),
    ("Ethernet_Ports", "ethernet_ports"),
    ("Max_Ethernet_Speed", "max_ethernet_speed"),
    ("PoE_Supported", "poe_supported"),
    ("PoE_Ports", "poe_ports"),
    ("PoE_Standard", "poe_standard"),
    ("PoE_Budget_W", "poe_budget_w"),
    ("SFP_QSFP_Ports", "sfp_qsfp_ports"),
    ("USB_Ports", "usb_ports"),
    ("CAN_Ports", "can_ports"),
    ("Serial_Ports", "serial_ports"),
    ("DIO_Total_Channels", "dio_total_channels"),
    ("DIO_In_Channels", "dio_in_channels"),
    ("DIO_Out_Channels", "dio_out_channels"),
    ("MIPI_Camera_Inputs", "mipi_camera_inputs"),
    ("GMSL_Camera_Inputs", "gmsl_camera_inputs"),
    ("HDMI", "hdmi"),
    ("DisplayPort", "displayport"),
    ("M2_Supported", "m2_supported"),
    ("M2_Slots", "m2_slots"),
    ("M2_Keys_Sizes", "m2_keys_sizes"),
    ("Mini_PCIe_Slots", "mini_pcie_slots"),
    ("SIM_Slot", "sim_slot"),
    ("SD_TF_Card", "sd_tf_card"),
    ("PCIe_Max_Gen", "pcie_max_gen"),
    ("WiFi_Bluetooth", "wifi_bluetooth"),
    ("Cellular", "cellular"),
    ("Form_Factor", "form_factor"),
    ("Dimensions_mm", "dimensions_mm"),
    ("Weight_g", "weight_g"),
    ("Mounting_Type", "mounting_type"),
    ("IP_Rating", "ip_rating"),
    ("Shock_Rating", "shock_rating"),
    ("Vibration_Rating", "vibration_rating"),
    ("Humidity_Rating", "humidity_rating"),
    ("SDK_Support", "sdk_support"),
    ("Certifications", "certifications"),
    ("Application_Domains", "application_domains"),
    ("Marketplace_Listings", "marketplace_listings"),
    ("Partner_Programs", "partner_programs"),
    ("dGPU_Support", "dgpu_support"),
    ("Pin_Compatible_With", "pin_compatible_with"),
    ("MIG_Capable", "mig_capable"),
    ("Extra_Specs_JSON", "extra_specs"),
    ("Summary_Prose", "summary_text"),
    ("Source_File", "source_file"),
    ("Page_Count", "page_count"),
    ("Pages_Extracted", "pages_extracted"),
]


_HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_BODY_FONT = Font(name="Calibri", size=10, color="0F172A")
_EOL_FILL = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
_EOL_FONT = Font(name="Calibri", size=10, bold=True, color="92400E")
_ACTIVE_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
_ACTIVE_FONT = Font(name="Calibri", size=10, bold=True, color="166534")
_ZEBRA_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
_THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _format_excel_value(val: Any) -> Any:
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False) if val else None
    return val


def _style_header_and_widths(ws, headers: List[str], max_col_width: int = 44) -> None:
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"

    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _THIN_BORDER

    ws.row_dimensions[1].height = 28

    for col_idx in range(1, len(headers) + 1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(headers[col_idx - 1]))
        for row_idx in range(2, ws.max_row + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            v = cell.value
            # Datasheet text (including values starting with '=') is literal evidence.
            if isinstance(v, str):
                cell.data_type = "s"
            if v is not None:
                max_len = max(max_len, min(len(str(v)), max_col_width))
        ws.column_dimensions[col_letter].width = max(12, min(max_len + 4, max_col_width))


def write_excel_catalog(
    products: List[NormalizedProduct],
    provenance: List[ProvenanceRecord],
    quality_reports: List[ProductQualityReport],
    output_xlsx: Path,
) -> None:
    """Write the styled 3-tab Excel workbook with cell-level hover provenance comments."""
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # Tab 1: Catalog (Curated wide sheet with hover source comments)
    # ------------------------------------------------------------------
    ws_cat = wb.active
    ws_cat.title = "Catalog"
    cat_headers = [h for h, _ in CATALOG_COLUMNS]
    ws_cat.append(cat_headers)

    for row_idx, prod in enumerate(products, start=2):
        row_values = [_format_excel_value(getattr(prod, attr)) for _, attr in CATALOG_COLUMNS]
        ws_cat.append(row_values)

        is_eol = prod.lifecycle_status == "EOL"
        for col_idx, (_, attr) in enumerate(CATALOG_COLUMNS, start=1):
            cell = ws_cat.cell(row=row_idx, column=col_idx)
            cell.border = _THIN_BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)

            if is_eol and attr == "lifecycle_status":
                cell.fill = _EOL_FILL
                cell.font = _EOL_FONT
            elif prod.lifecycle_status == "Active" and attr == "lifecycle_status":
                cell.fill = _ACTIVE_FILL
                cell.font = _ACTIVE_FONT
            else:
                cell.font = _BODY_FONT
                if row_idx % 2 == 1:
                    cell.fill = _ZEBRA_FILL

            src_text = prod.cell_sources.get(attr)
            if cell.value not in (None, ""):
                if not src_text:
                    raise ValueError(f"Missing provenance for {prod.product_name} / {attr}")
                comment = Comment(src_text, "RapidFlare Ingest")
                comment.width = 330
                comment.height = 85 if len(src_text) <= 160 else 125
                cell.comment = comment

    _style_header_and_widths(ws_cat, cat_headers, max_col_width=42)

    # ------------------------------------------------------------------
    # Tab 2: Spec_Provenance (Lossless long audit table)
    # ------------------------------------------------------------------
    ws_prov = wb.create_sheet("Spec_Provenance")
    prov_headers = [
        "Product_Name",
        "Spec_Type",
        "Attribute",
        "Raw_Value",
        "Extraction_Kind",
        "Source_File",
        "Page_Number",
    ]
    ws_prov.append(prov_headers)
    for row_idx, rec in enumerate(provenance, start=2):
        ws_prov.append(
            [
                rec.product_name,
                rec.spec_type,
                rec.attribute,
                rec.raw_value,
                rec.extraction_kind,
                rec.source_file,
                rec.page_number,
            ]
        )
        for col_idx in range(1, len(prov_headers) + 1):
            c = ws_prov.cell(row=row_idx, column=col_idx)
            c.font = _BODY_FONT
            c.border = _THIN_BORDER
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if row_idx % 2 == 1:
                c.fill = _ZEBRA_FILL

    _style_header_and_widths(ws_prov, prov_headers, max_col_width=55)

    # ------------------------------------------------------------------
    # Tab 3: Data_Quality_&_Coverage (Telemetry & derivation audit)
    # ------------------------------------------------------------------
    ws_qual = wb.create_sheet("Data_Quality_&_Coverage")
    qual_headers = [
        "Product_Name",
        "Source_File",
        "Page_Count",
        "Table_Rows_Extracted",
        "Populated_Catalog_Fields",
        "Derived_Fields",
        "Prose_Enriched_Fields",
        "Missing_Key_Fields",
        "Caveats_Detected",
        "Unmapped_Attributes",
        "Layout_Warnings",
    ]
    ws_qual.append(qual_headers)
    for row_idx, q in enumerate(quality_reports, start=2):
        ws_qual.append(
            [
                q.product_name,
                q.source_file,
                q.page_count,
                q.table_rows_extracted,
                q.populated_catalog_fields,
                ", ".join(q.derived_fields) or "None",
                ", ".join(q.prose_enriched_fields) or "None",
                ", ".join(q.missing_key_fields) or "None",
                "; ".join(q.caveats_detected) or "None",
                ", ".join(q.unmapped_attributes) or "None",
                "; ".join(q.layout_warnings) or "None",
            ]
        )
        for col_idx in range(1, len(qual_headers) + 1):
            c = ws_qual.cell(row=row_idx, column=col_idx)
            c.font = _BODY_FONT
            c.border = _THIN_BORDER
            c.alignment = Alignment(vertical="top", wrap_text=True)
            if "EOL" in (c.value if isinstance(c.value, str) else ""):
                c.fill = _EOL_FILL
                c.font = _EOL_FONT
            elif row_idx % 2 == 1:
                c.fill = _ZEBRA_FILL

    _style_header_and_widths(ws_qual, qual_headers, max_col_width=52)
    wb.save(output_xlsx)


def write_sqlite_mirror(
    products: List[NormalizedProduct],
    provenance: List[ProvenanceRecord],
    quality_reports: List[ProductQualityReport],
    output_sqlite: Path,
) -> None:
    """Create a fresh SQLite catalog mirror for symbolic TableRAG queries."""
    output_sqlite.parent.mkdir(parents=True, exist_ok=True)
    tmp_sqlite = output_sqlite.with_suffix(".sqlite.tmp")
    if tmp_sqlite.exists():
        tmp_sqlite.unlink()

    conn = sqlite3.connect(tmp_sqlite)
    try:
        conn.execute(
            """
            CREATE TABLE products (
                product_name TEXT PRIMARY KEY,
                product_category TEXT,
                manufacturer TEXT,
                manufacturer_is_derived INTEGER,
                product_line TEXT,
                device_type TEXT,
                lifecycle_status TEXT,
                compute_platform TEXT,
                compute_module_family TEXT,
                compatible_compute_modules TEXT,
                part_number TEXT,
                price_usd REAL,
                lifecycle_horizon TEXT,
                gpu_architecture TEXT,
                cpu_cores INTEGER,
                cpu_architecture TEXT,
                cuda_cores INTEGER,
                tensor_cores INTEGER,
                nvdla_engines INTEGER,
                perf_int8_base_tops REAL,
                perf_int8_super_tops REAL,
                perf_fp4_tflops REAL,
                perf_fp32_base_tflops REAL,
                perf_fp32_super_tflops REAL,
                perf_caveat TEXT,
                memory_gb REAL,
                memory_type TEXT,
                memory_bw_base_gbps REAL,
                memory_bw_super_gbps REAL,
                onboard_storage_gb REAL,
                drive_bays_2_5 INTEGER,
                power_base_raw TEXT,
                power_min_w REAL,
                power_max_w REAL,
                power_super_raw TEXT,
                power_super_max_w REAL,
                power_input_v TEXT,
                max_power_consumption_w REAL,
                cooling_type TEXT,
                device_temp_min_c REAL,
                device_temp_max_c REAL,
                thermal_condition TEXT,
                module_max_ttp_c REAL,
                module_max_junction_c REAL,
                ethernet_ports INTEGER,
                max_ethernet_speed TEXT,
                poe_supported INTEGER,
                poe_ports INTEGER,
                poe_standard TEXT,
                poe_budget_w REAL,
                sfp_qsfp_ports INTEGER,
                usb_ports INTEGER,
                can_ports INTEGER,
                serial_ports INTEGER,
                dio_total_channels INTEGER,
                dio_in_channels INTEGER,
                dio_out_channels INTEGER,
                mipi_camera_inputs INTEGER,
                gmsl_camera_inputs INTEGER,
                hdmi TEXT,
                displayport TEXT,
                m2_supported INTEGER,
                m2_slots INTEGER,
                m2_keys_sizes TEXT,
                mini_pcie_slots INTEGER,
                sim_slot TEXT,
                sd_tf_card TEXT,
                pcie_max_gen TEXT,
                wifi_bluetooth TEXT,
                cellular TEXT,
                form_factor TEXT,
                dimensions_mm TEXT,
                weight_g REAL,
                mounting_type TEXT,
                ip_rating TEXT,
                shock_rating TEXT,
                vibration_rating TEXT,
                humidity_rating TEXT,
                sdk_support TEXT,
                certifications TEXT,
                application_domains TEXT,
                marketplace_listings TEXT,
                partner_programs TEXT,
                dgpu_support TEXT,
                pin_compatible_with TEXT,
                mig_capable INTEGER,
                extra_specs_json TEXT NOT NULL,
                summary_text TEXT,
                source_file TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                pages_extracted TEXT NOT NULL,
                cell_sources_json TEXT NOT NULL
            )
            """
        )

        col_names = [
            "product_name", "product_category", "manufacturer", "manufacturer_is_derived",
            "product_line", "device_type", "lifecycle_status", "compute_platform",
            "compute_module_family", "compatible_compute_modules", "part_number", "price_usd",
            "lifecycle_horizon", "gpu_architecture", "cpu_cores", "cpu_architecture",
            "cuda_cores", "tensor_cores", "nvdla_engines", "perf_int8_base_tops",
            "perf_int8_super_tops", "perf_fp4_tflops", "perf_fp32_base_tflops",
            "perf_fp32_super_tflops", "perf_caveat", "memory_gb", "memory_type",
            "memory_bw_base_gbps", "memory_bw_super_gbps", "onboard_storage_gb",
            "drive_bays_2_5", "power_base_raw", "power_min_w", "power_max_w",
            "power_super_raw", "power_super_max_w", "power_input_v", "max_power_consumption_w",
            "cooling_type", "device_temp_min_c", "device_temp_max_c", "thermal_condition",
            "module_max_ttp_c", "module_max_junction_c", "ethernet_ports", "max_ethernet_speed",
            "poe_supported", "poe_ports", "poe_standard", "poe_budget_w", "sfp_qsfp_ports",
            "usb_ports", "can_ports", "serial_ports", "dio_total_channels", "dio_in_channels",
            "dio_out_channels", "mipi_camera_inputs", "gmsl_camera_inputs", "hdmi",
            "displayport", "m2_supported", "m2_slots", "m2_keys_sizes", "mini_pcie_slots",
            "sim_slot", "sd_tf_card", "pcie_max_gen", "wifi_bluetooth", "cellular",
            "form_factor", "dimensions_mm", "weight_g", "mounting_type", "ip_rating",
            "shock_rating", "vibration_rating", "humidity_rating", "sdk_support",
            "certifications", "application_domains", "marketplace_listings", "partner_programs",
            "dgpu_support", "pin_compatible_with", "mig_capable", "extra_specs_json",
            "summary_text", "source_file", "page_count", "pages_extracted", "cell_sources_json",
        ]
        placeholders = ", ".join(["?"] * len(col_names))
        insert_sql = f"INSERT INTO products ({', '.join(col_names)}) VALUES ({placeholders})"

        for p in products:
            d = p.model_dump()
            vals = []
            for c in col_names:
                if c == "cell_sources_json":
                    vals.append(json.dumps(p.cell_sources, ensure_ascii=False))
                elif c == "extra_specs_json":
                    vals.append(json.dumps(p.extra_specs, ensure_ascii=False))
                else:
                    v = d[c]
                    if isinstance(v, bool):
                        v = int(v)
                    vals.append(v)
            conn.execute(insert_sql, vals)

        conn.execute(
            """
            CREATE TABLE spec_provenance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT NOT NULL,
                spec_type TEXT NOT NULL,
                attribute TEXT NOT NULL,
                raw_value TEXT NOT NULL,
                extraction_kind TEXT NOT NULL,
                source_file TEXT NOT NULL,
                page_number INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO spec_provenance (
                product_name, spec_type, attribute, raw_value, extraction_kind, source_file, page_number
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.product_name,
                    r.spec_type,
                    r.attribute,
                    r.raw_value,
                    r.extraction_kind,
                    r.source_file,
                    r.page_number,
                )
                for r in provenance
            ],
        )

        conn.execute(
            """
            CREATE TABLE data_quality (
                product_name TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                table_rows_extracted INTEGER NOT NULL,
                populated_catalog_fields INTEGER NOT NULL,
                derived_fields_json TEXT NOT NULL,
                prose_enriched_fields_json TEXT NOT NULL,
                missing_key_fields_json TEXT NOT NULL,
                caveats_detected_json TEXT NOT NULL,
                unmapped_attributes_json TEXT NOT NULL,
                layout_warnings_json TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO data_quality (
                product_name, source_file, page_count, table_rows_extracted,
                populated_catalog_fields, derived_fields_json, prose_enriched_fields_json,
                missing_key_fields_json, caveats_detected_json,
                unmapped_attributes_json, layout_warnings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    q.product_name,
                    q.source_file,
                    q.page_count,
                    q.table_rows_extracted,
                    q.populated_catalog_fields,
                    json.dumps(q.derived_fields),
                    json.dumps(q.prose_enriched_fields),
                    json.dumps(q.missing_key_fields),
                    json.dumps(q.caveats_detected),
                    json.dumps(q.unmapped_attributes),
                    json.dumps(q.layout_warnings),
                )
                for q in quality_reports
            ],
        )
        conn.commit()
    finally:
        conn.close()
    tmp_sqlite.replace(output_sqlite)


def write_json_catalog(
    products: List[NormalizedProduct],
    provenance: List[ProvenanceRecord],
    quality_reports: List[ProductQualityReport],
    output_json: Path,
) -> None:
    """Write canonical JSON catalog snapshot alongside Excel and SQLite."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product_count": len(products),
        "provenance_count": len(provenance),
        "products": [p.model_dump() for p in products],
        "quality_reports": [q.model_dump() for q in quality_reports],
    }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
