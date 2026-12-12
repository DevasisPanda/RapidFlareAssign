"""
Strict Pydantic domain contracts and hardware invariants for deterministic ingestion.

All models enforce strict provenance (source_file, page_number >= 1) and hardware
domain boundaries (e.g., ambient vs. TTP vs. junction thermal separation, Base vs.
Super mode performance separation, min <= max range validation).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


ExtractionKind = Literal["table", "prose_summary", "prose_regex", "unstructured", "derived"]


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


class RawSpecRow(BaseModel):
    """Single row extracted verbatim from a datasheet specification table."""

    spec_type: str
    attribute: str
    raw_value: str
    source_file: str
    page_number: int = Field(..., ge=1)

    @field_validator("spec_type", "attribute", "source_file")
    @classmethod
    def validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("raw_value")
    @classmethod
    def clean_value(cls, v: str) -> str:
        return " ".join(v.split())


class ProseExtraction(BaseModel):
    """Deterministic facts mined from the Page-1 title and summary paragraph above the table."""

    title: str
    summary_text: str = ""
    source_file: str
    page_number: int = Field(default=1, ge=1)

    price_usd: Optional[float] = Field(default=None, gt=0)
    part_number: Optional[str] = None
    secondary_part_numbers: List[str] = Field(default_factory=list)
    cpu_architecture: Optional[str] = None
    dgpu_support: Optional[str] = None
    lifecycle_horizon: Optional[str] = None
    pcie_gen: Optional[str] = None
    mig_capable: Optional[bool] = None
    pin_compatible_with: Optional[str] = None
    networking_highlights: Optional[str] = None
    media_engines: Optional[str] = None
    safety_features: Optional[str] = None
    power_caveat: Optional[str] = None
    extracted_fields: Dict[str, str] = Field(default_factory=dict)

    @field_validator("title", "source_file")
    @classmethod
    def validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)


class ExtractedDatasheet(BaseModel):
    """Complete deterministic output of extracting a single PDF datasheet."""

    source_file: str
    page_count: int = Field(..., ge=1)
    prose: ProseExtraction
    raw_rows: List[RawSpecRow] = Field(default_factory=list)
    layout_warnings: List[str] = Field(default_factory=list)


class ProvenanceRecord(BaseModel):
    """Lossless audit record mapping any extracted or prose value to its PDF and page."""

    product_name: str
    spec_type: str
    attribute: str
    raw_value: str
    extraction_kind: ExtractionKind
    source_file: str
    page_number: int = Field(..., ge=1)

    @field_validator("product_name", "spec_type", "attribute", "source_file")
    @classmethod
    def validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)


class NormalizedProduct(BaseModel):
    """
    Canonical 1-row-per-product catalog record with typed fields and semantic separation.

    Domain invariants:
    - Thermal domains remain strictly separate (ambient device temp vs. TTP vs. junction).
    - AI performance metrics remain separated by mode (Base vs. Super) and precision (INT8, FP4, FP32).
    - Min/Max bounds are strictly validated (min <= max).
    """

    # Identity & Platform
    product_name: str
    product_category: str = "Unknown"
    manufacturer: Optional[str] = None
    manufacturer_is_derived: bool = False
    product_line: Optional[str] = None
    device_type: Optional[str] = None
    lifecycle_status: str = "Not Specified"
    compute_platform: Optional[str] = None
    compute_module_family: Optional[str] = None
    compatible_compute_modules: Optional[str] = None
    part_number: Optional[str] = None
    price_usd: Optional[float] = Field(default=None, gt=0)
    lifecycle_horizon: Optional[str] = None

    # Compute & AI Performance (mode + precision separated)
    gpu_architecture: Optional[str] = None
    cpu_cores: Optional[int] = Field(default=None, ge=0)
    cpu_architecture: Optional[str] = None
    cuda_cores: Optional[int] = Field(default=None, ge=0)
    tensor_cores: Optional[int] = Field(default=None, ge=0)
    nvdla_engines: Optional[int] = Field(default=None, ge=0)
    perf_int8_base_tops: Optional[float] = Field(default=None, ge=0)
    perf_int8_super_tops: Optional[float] = Field(default=None, ge=0)
    perf_fp4_tflops: Optional[float] = Field(default=None, ge=0)
    perf_fp32_base_tflops: Optional[float] = Field(default=None, ge=0)
    perf_fp32_super_tflops: Optional[float] = Field(default=None, ge=0)
    perf_caveat: Optional[str] = None

    # Memory & Storage
    memory_gb: Optional[float] = Field(default=None, ge=0)
    memory_type: Optional[str] = None
    memory_bw_base_gbps: Optional[float] = Field(default=None, ge=0)
    memory_bw_super_gbps: Optional[float] = Field(default=None, ge=0)
    onboard_storage_gb: Optional[float] = Field(default=None, ge=0)
    drive_bays_2_5: Optional[int] = Field(default=None, ge=0)

    # Power & Thermal (ambient vs. module TTP vs. module junction kept distinct)
    power_base_raw: Optional[str] = None
    power_min_w: Optional[float] = Field(default=None, ge=0)
    power_max_w: Optional[float] = Field(default=None, ge=0)
    power_super_raw: Optional[str] = None
    power_super_max_w: Optional[float] = Field(default=None, ge=0)
    power_input_v: Optional[str] = None
    max_power_consumption_w: Optional[float] = Field(default=None, ge=0)
    cooling_type: Optional[str] = None
    device_temp_min_c: Optional[float] = None
    device_temp_max_c: Optional[float] = None
    thermal_condition: Optional[str] = None
    module_max_ttp_c: Optional[float] = None
    module_max_junction_c: Optional[float] = None

    # I/O, Expansion & Connectivity
    ethernet_ports: Optional[int] = Field(default=None, ge=0)
    max_ethernet_speed: Optional[str] = None
    poe_supported: Optional[bool] = None
    poe_ports: Optional[int] = Field(default=None, ge=0)
    poe_standard: Optional[str] = None
    poe_budget_w: Optional[float] = Field(default=None, ge=0)
    sfp_qsfp_ports: Optional[int] = Field(default=None, ge=0)
    usb_ports: Optional[int] = Field(default=None, ge=0)
    can_ports: Optional[int] = Field(default=None, ge=0)
    serial_ports: Optional[int] = Field(default=None, ge=0)
    dio_total_channels: Optional[int] = Field(default=None, ge=0)
    dio_in_channels: Optional[int] = Field(default=None, ge=0)
    dio_out_channels: Optional[int] = Field(default=None, ge=0)
    mipi_camera_inputs: Optional[int] = Field(default=None, ge=0)
    gmsl_camera_inputs: Optional[int] = Field(default=None, ge=0)
    hdmi: Optional[str] = None
    displayport: Optional[str] = None
    m2_supported: Optional[bool] = None
    m2_slots: Optional[int] = Field(default=None, ge=0)
    m2_keys_sizes: Optional[str] = None
    mini_pcie_slots: Optional[int] = Field(default=None, ge=0)
    sim_slot: Optional[str] = None
    sd_tf_card: Optional[str] = None
    pcie_max_gen: Optional[str] = None
    wifi_bluetooth: Optional[str] = None
    cellular: Optional[str] = None

    # Mechanical, Environmental, Software & Compliance
    form_factor: Optional[str] = None
    dimensions_mm: Optional[str] = None
    weight_g: Optional[float] = Field(default=None, ge=0)
    mounting_type: Optional[str] = None
    ip_rating: Optional[str] = None
    shock_rating: Optional[str] = None
    vibration_rating: Optional[str] = None
    humidity_rating: Optional[str] = None
    sdk_support: Optional[str] = None
    certifications: Optional[str] = None
    application_domains: Optional[str] = None
    marketplace_listings: Optional[str] = None
    partner_programs: Optional[str] = None

    # Prose Enrichments & Provenance Summary
    dgpu_support: Optional[str] = None
    pin_compatible_with: Optional[str] = None
    mig_capable: Optional[bool] = None
    summary_text: Optional[str] = None
    source_file: str
    page_count: int = Field(..., ge=1)
    pages_extracted: str = "1"
    extra_specs: Dict[str, str] = Field(default_factory=dict)
    cell_sources: Dict[str, str] = Field(default_factory=dict)

    @field_validator("product_name", "source_file")
    @classmethod
    def validate_non_empty(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @model_validator(mode="after")
    def validate_numeric_ranges(self) -> "NormalizedProduct":
        if self.device_temp_min_c is not None and self.device_temp_max_c is not None:
            if self.device_temp_min_c > self.device_temp_max_c:
                raise ValueError(
                    f"device_temp_min_c ({self.device_temp_min_c}) > device_temp_max_c ({self.device_temp_max_c})"
                )
        if self.power_min_w is not None and self.power_max_w is not None:
            if self.power_min_w > self.power_max_w:
                raise ValueError(f"power_min_w ({self.power_min_w}) > power_max_w ({self.power_max_w})")
        if self.power_max_w is not None and self.power_super_max_w is not None:
            if self.power_super_max_w < self.power_max_w:
                raise ValueError(
                    f"power_super_max_w ({self.power_super_max_w}) < power_max_w ({self.power_max_w})"
                )
        return self


class ProductQualityReport(BaseModel):
    """Per-product data quality, derivation, and caveat telemetry record."""

    product_name: str
    source_file: str
    page_count: int = Field(..., ge=1)
    table_rows_extracted: int = Field(..., ge=0)
    populated_catalog_fields: int = Field(..., ge=0)
    derived_fields: List[str] = Field(default_factory=list)
    prose_enriched_fields: List[str] = Field(default_factory=list)
    missing_key_fields: List[str] = Field(default_factory=list)
    caveats_detected: List[str] = Field(default_factory=list)
    unmapped_attributes: List[str] = Field(default_factory=list)
    layout_warnings: List[str] = Field(default_factory=list)
