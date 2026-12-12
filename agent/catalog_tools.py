"""
Symbolic SQLite / Python Catalog Query Engine (TableRAG Pattern).

All filtering, numeric comparisons, EOL exclusions, partner-to-module joins,
and provenance citation lookups execute deterministically against output/catalog.sqlite
before any LLM synthesis occurs.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from agent.requirements import voltage_covers, voltage_span
from src.revisions import digest


def _decision_cell(product, field, label, unit, result):
    """Keep missing evidence distinct from a known incompatibility."""
    if field == "int8":
        field = "perf_int8_super_tops" if product.get("perf_int8_super_tops") is not None else "perf_int8_base_tops"
        unit += " · Super" if "super" in field else " · base"
    if field == "poe_supported" and product.get("poe_ports") is not None:
        field, unit = "poe_ports", " ports"
    value, page = product.get(field), product["field_pages"].get(field)
    if field == "gmsl2":
        value, page = ("Listed", int(result)) if result else (None, None)
    unknown = (value in (None, "", "Not Specified") or
               (field == "power_input_v" and not voltage_span(str(value))))
    status = "pass" if result else "unknown" if unknown else "fail"
    if isinstance(value, bool):
        value = "Yes" if value else "No"
    if isinstance(value, float):
        value = f"{value:g}"
    return {"field": field, "label": label, "status": status, "page": page,
            "value": "Unspecified" if value is None else f"{value}{unit}"}


class CatalogToolkit:
    """Deterministic query layer over the ingested NVIDIA Marketplace SQLite catalog."""

    def __init__(self, sqlite_path: Path = Path("output/catalog.sqlite")) -> None:
        self.sqlite_path = Path(sqlite_path)
        if not self.sqlite_path.exists():
            raise FileNotFoundError(
                f"SQLite catalog not found at {self.sqlite_path}. Run `uv run python -m src.ingest` first."
            )
        self.revision = digest(self.sqlite_path)

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.sqlite_path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.create_function("voltage_covers", 3, voltage_covers, deterministic=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        if "cell_sources_json" in d and isinstance(d["cell_sources_json"], str):
            d["cell_sources"] = json.loads(d.pop("cell_sources_json"))
        if "extra_specs_json" in d and isinstance(d["extra_specs_json"], str):
            d["extra_specs"] = json.loads(d.pop("extra_specs_json"))
        if d.get("cell_sources"):
            d["field_pages"] = CatalogToolkit.field_pages(d, tuple(d["cell_sources"]))
        for bool_col in ("manufacturer_is_derived", "poe_supported", "m2_supported", "mig_capable"):
            if bool_col in d and d[bool_col] is not None:
                d[bool_col] = bool(d[bool_col])
        return d

    def list_all_products(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM products ORDER BY product_name").fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def field_pages(product: Dict[str, Any], fields: List[str] | tuple[str, ...]) -> Dict[str, int]:
        """Give the model page numbers for individual fields, not just the list of PDF pages."""
        sources = product.get("cell_sources", {})
        return {
            key: int(match[1]) for key in fields
            if product.get(key) is not None and (match := re.search(r"Page (\d+)", sources.get(key, "")))
        }

    def get_quality_reports(self) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM data_quality").fetchall()
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            for jf in (
                "derived_fields_json",
                "prose_enriched_fields_json",
                "missing_key_fields_json",
                "caveats_detected_json",
                "unmapped_attributes_json",
                "layout_warnings_json",
            ):
                if jf in d and isinstance(d[jf], str):
                    d[jf.replace("_json", "")] = json.loads(d.pop(jf))
            out[d["product_name"]] = d
        return out

    def get_provenance_for_product(
        self, product_name: str, attribute_query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if attribute_query:
                like_q = f"%{attribute_query.strip().lower().replace(chr(92), chr(92)*2).replace('%', chr(92)+'%').replace('_', chr(92)+'_')}%"
                rows = conn.execute(
                    """
                    SELECT product_name, spec_type, attribute, raw_value, extraction_kind, source_file, page_number
                    FROM spec_provenance
                    WHERE LOWER(product_name) = LOWER(?)
                      AND (
                        LOWER(attribute) LIKE ? ESCAPE '\\'
                        OR LOWER(spec_type) LIKE ? ESCAPE '\\'
                        OR LOWER(raw_value) LIKE ? ESCAPE '\\'
                      )
                    ORDER BY page_number, id
                    """,
                    (product_name, like_q, like_q, like_q),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT product_name, spec_type, attribute, raw_value, extraction_kind, source_file, page_number
                    FROM spec_provenance
                    WHERE LOWER(product_name) = LOWER(?)
                    ORDER BY page_number, id
                    """,
                    (product_name,),
                ).fetchall()
        return [dict(r) for r in rows]

    def search_catalog_text(self, keyword: str, limit: int = 20) -> Dict[str, Any]:
        """
        Full-text substring search across all ingested PDF provenance rows, unstructured
        page prose, extra_specs, and filenames (essential for dynamically uploaded PDFs).
        """
        kw = keyword.strip()
        if not kw:
            all_prods = self.list_all_products()
            return {
                "query": keyword,
                "product_count": len(all_prods),
                "products": [{"product_name": p["product_name"], "source_file": p["source_file"], "lifecycle_status": p["lifecycle_status"]} for p in all_prods],
                "matches": [],
                "citations": [],
            }

        esc = kw.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_q = f"%{esc}%"
        safe_limit = max(1, min(int(limit), 50))
        with self._connect() as conn:
            prov_rows = conn.execute(
                """
                SELECT product_name, spec_type, attribute, raw_value, extraction_kind, source_file, page_number
                FROM spec_provenance
                WHERE LOWER(product_name) LIKE ? ESCAPE '\\'
                   OR LOWER(attribute) LIKE ? ESCAPE '\\'
                   OR LOWER(raw_value) LIKE ? ESCAPE '\\'
                   OR LOWER(source_file) LIKE ? ESCAPE '\\'
                ORDER BY source_file, page_number, id
                LIMIT ?
                """,
                (like_q, like_q, like_q, like_q, safe_limit),
            ).fetchall()

        matches = []
        matched_names = set()
        citations_seen = set()
        citations = []
        for r in prov_rows:
            d = dict(r)
            if isinstance(d.get("raw_value"), str) and len(d["raw_value"]) > 3500:
                d["raw_value"] = d["raw_value"][:3500] + " ...[truncated]"
            matches.append(d)
            matched_names.add(d["product_name"])
            ck = (d["product_name"], d["source_file"], d["page_number"])
            if ck not in citations_seen:
                citations_seen.add(ck)
                citations.append(
                    {"product_name": d["product_name"], "source_file": d["source_file"], "page_number": d["page_number"]}
                )

        matched_prods, _ = self.resolve_product_names(sorted(matched_names)) if matched_names else ([], [])
        return {
            "query": keyword,
            "match_count": len(matches),
            "matches": matches,
            "products": matched_prods,
            "citations": citations,
        }

    def resolve_product_names(self, query_names: List[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Resolve exact, partial, or alias product names deterministically."""
        all_prods = self.list_all_products()
        matched: List[Dict[str, Any]] = []
        seen = set()
        unresolved: List[str] = []

        for q in query_names:
            q_norm = " ".join(q.strip().lower().split())
            if not q_norm:
                continue
            exact = [p for p in all_prods if p["product_name"].lower() == q_norm
                     or (p.get("part_number") or "").lower() == q_norm
                     or p["product_name"].lower().startswith(q_norm + " (")]
            if not exact:
                # Try substring matching cleanly (e.g. "Vecow EAC-2100" -> "EAC-2100", "Jetson T5000" -> "Jetson AGX Thor T5000")
                tokens = [t for t in q_norm.replace("-", " ").split() if t not in {"nvidia", "seeed", "studio", "aetina", "neousys", "vecow", "ai", "blox"}]
                exact = [
                    p
                    for p in all_prods
                    if q_norm in p["product_name"].lower()
                    or q_norm in p["source_file"].lower().replace("_", " ")
                    or (tokens and all(tok in (p["product_name"] + " " + p["source_file"]).lower().replace("_", " ") for tok in tokens))
                ]
            if exact:
                for item in exact:
                    if item["product_name"] not in seen:
                        seen.add(item["product_name"])
                        matched.append(item)
            else:
                unresolved.append(q)
        return matched, unresolved

    def _collect_citations_for_products(self, products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        citations: List[Dict[str, Any]] = []
        seen = set()
        with self._connect() as conn:
            for p in products:
                rows = conn.execute(
                    """
                    SELECT DISTINCT source_file, page_number
                    FROM spec_provenance
                    WHERE product_name = ?
                    ORDER BY page_number
                    """,
                    (p["product_name"],),
                ).fetchall()
                for r in rows:
                    key = (p["product_name"], r["source_file"], r["page_number"])
                    if key not in seen:
                        seen.add(key)
                        citations.append(
                            {
                                "product_name": p["product_name"],
                                "source_file": r["source_file"],
                                "page_number": r["page_number"],
                            }
                        )
        return citations

    def filter_products(
        self,
        *,
        active_only: bool = False,
        exclude_eol: bool = False,
        product_category: Optional[str] = None,
        manufacturer: Optional[str] = None,
        compute_platform: Optional[str] = None,
        compute_module_family: Optional[str] = None,
        min_memory_gb: Optional[float] = None,
        min_int8_tops: Optional[float] = None,
        int8_mode: Optional[str] = None,
        min_fp4_tflops: Optional[float] = None,
        require_poe: bool = False,
        min_poe_ports: Optional[int] = None,
        require_can: bool = False,
        min_can_ports: Optional[int] = None,
        require_gmsl: bool = False,
        require_gmsl2: bool = False,
        min_gmsl_inputs: Optional[int] = None,
        min_ethernet_ports: Optional[int] = None,
        cellular_contains: Optional[str] = None,
        ip_rating: Optional[str] = None,
        cooling_contains: Optional[str] = None,
        max_operating_temp_min_c: Optional[float] = None,
        min_operating_temp_max_c: Optional[float] = None,
        certifications_contains: Optional[str] = None,
        application_domain_contains: Optional[str] = None,
        power_input_contains: Optional[str] = None,
        input_voltage: Optional[Tuple[float, float]] = None,
        product_name: Optional[str] = None,
        max_price_usd: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Filter catalog products deterministically using technical SQL predicates.
        Also tracks technically-matching products that were excluded due to EOL status!
        """
        # Project the very same SQL predicates used for selection as explainable cells.
        # Restrict product identity first. A different SKU is never a near match for a named one.
        scope, scope_args = [], []
        if product_name:
            scope.append("product_name = ? COLLATE NOCASE")
            scope_args.append(product_name)
        for key, value in (("product_category", product_category), ("manufacturer", manufacturer),
                           ("compute_platform", compute_platform), ("compute_module_family", compute_module_family)):
            if value:
                scope.append(f"instr(lower({key}), lower(?)) > 0")
                scope_args.append(value.strip())

        checks, params = [], []

        def check(field, label, expression, *args, unit=""):
            checks.append((field, label, expression, unit))
            params.extend(args)

        if active_only or exclude_eol:
            check("lifecycle_status", "Active only" if active_only else "Exclude EOL",
                  "lifecycle_status = 'Active'" if active_only else "lifecycle_status != 'EOL'")
        if min_poe_ports is not None:
            check("poe_ports", f"PoE ≥ {min_poe_ports}", "poe_ports >= ?", min_poe_ports, unit=" ports")
        elif require_poe:
            check("poe_supported", "PoE", "(poe_supported = 1 OR poe_ports >= 1)")
        if require_can or min_can_ports is not None:
            count = max(1, min_can_ports or 0)
            check("can_ports", f"CAN ≥ {count}", "can_ports >= ?", count)
        if require_gmsl or require_gmsl2 or min_gmsl_inputs is not None:
            count = max(1, min_gmsl_inputs or 0)
            check("gmsl_camera_inputs", f"Camera inputs ≥ {count}", "gmsl_camera_inputs >= ?", count)
        if require_gmsl2:
            check("gmsl2", "GMSL2", "(SELECT min(page_number) FROM spec_provenance s "
                  "WHERE s.product_name = products.product_name AND upper(s.raw_value) LIKE '%GMSL2%')")
        if min_ethernet_ports is not None:
            check("ethernet_ports", f"Ethernet ≥ {min_ethernet_ports}", "ethernet_ports >= ?", min_ethernet_ports)
        if min_memory_gb is not None:
            check("memory_gb", f"RAM ≥ {min_memory_gb:g} GB", "memory_gb >= ?", min_memory_gb, unit=" GB")
        if min_fp4_tflops is not None:
            check("perf_fp4_tflops", f"FP4 ≥ {min_fp4_tflops:g} TFLOPS", "perf_fp4_tflops >= ?",
                  min_fp4_tflops, unit=" TFLOPS")
        if min_int8_tops is not None:
            column = {"base": "perf_int8_base_tops", "super": "perf_int8_super_tops"}.get(int8_mode)
            expr = column or "COALESCE(perf_int8_super_tops, perf_int8_base_tops)"
            check(column or "int8", f"INT8 {int8_mode or 'peak'} ≥ {min_int8_tops:g} TOPS",
                  f"{expr} >= ?", min_int8_tops, unit=" TOPS")
        for key, value in (("cellular", cellular_contains), ("cooling_type", cooling_contains),
                           ("application_domains", application_domain_contains)):
            if value:
                check(key, value, f"instr(lower({key}), lower(?)) > 0", value.strip())
        if ip_rating:
            check("ip_rating", ip_rating, "ip_rating = ? COLLATE NOCASE", ip_rating.strip())
        if certifications_contains:
            check("certifications", certifications_contains, "instr(',' || replace(lower(certifications), ' ', '') || ',', ?) > 0",
                  "," + certifications_contains.lower().replace(" ", "") + ",")
        if input_voltage is not None:
            low, high = input_voltage
            supply = f"{low:g}" if low == high else f"{low:g}–{high:g}"
            check("power_input_v", f"{supply} V DC", "voltage_covers(power_input_v, ?, ?)", low, high)
        elif power_input_contains:
            check("power_input_v", power_input_contains, "instr(lower(power_input_v), lower(?)) > 0", power_input_contains)
        if max_price_usd is not None:
            check("price_usd", f"Price ≤ ${max_price_usd:g}", "price_usd <= ?", max_price_usd, unit=" USD")
        if max_operating_temp_min_c is not None:
            check("device_temp_min_c", f"Minimum ≤ {max_operating_temp_min_c:g} °C",
                  "device_temp_min_c <= ?", max_operating_temp_min_c, unit=" °C")
        if min_operating_temp_max_c is not None:
            check("device_temp_max_c", f"Maximum ≥ {min_operating_temp_max_c:g} °C",
                  "device_temp_max_c >= ?", min_operating_temp_max_c, unit=" °C")

        projections = "".join(f", ({expr}) AS test_{i}" for i, (_, _, expr, _) in enumerate(checks))
        where_sql = " AND ".join(scope + [c[2] for c in checks]) or "1=1"
        sql = f"SELECT *{projections} FROM products WHERE {' AND '.join(scope) or '1=1'} ORDER BY product_name"
        with self._connect() as conn:
            rows = [self._row_to_dict(r) for r in conn.execute(sql, params + scope_args)]

        matches, excluded_temperature, excluded_eol, excluded_unspecified_lifecycle = [], [], [], []
        matrix = []
        for prod in rows:
            cells = [_decision_cell(prod, field, label, unit, prod.pop(f"test_{i}"))
                     for i, (field, label, _, unit) in enumerate(checks)]
            failed = [cell for cell in cells if cell["status"] != "pass"]
            lifecycle = prod["lifecycle_status"]
            if not failed:
                matches.append(prod)
                decision = "verified"
            elif any(c["field"] == "lifecycle_status" for c in failed):
                if len(failed) == 1:
                    info = {"product_name": prod["product_name"], "source_file": prod["source_file"]}
                    if lifecycle == "EOL":
                        excluded_eol.append({**info, "page_number": prod["field_pages"]["lifecycle_status"],
                                             "reason": "Excluded because Lifecycle Status = EOL"})
                    else:
                        excluded_unspecified_lifecycle.append({**info, "reason": f"Lifecycle Status = {lifecycle}"})
                if not product_name:
                    continue
                decision = "excluded" if lifecycle == "EOL" else "insufficient"
            else:
                if (min_operating_temp_max_c is not None and
                        all(c["field"].startswith("device_temp_") and c["status"] == "fail" for c in failed)
                        and prod.get("device_temp_min_c") is not None and prod.get("device_temp_max_c") is not None):
                    excluded_temperature.append(prod)
                if len(failed) > 1 and not product_name:
                    continue
                if lifecycle == "EOL" and not product_name:
                    continue
                if failed[0]["status"] == "unknown" and len(cells) == 1 and not product_name:
                    continue
                decision = ("insufficient" if any(c["status"] == "unknown" for c in failed)
                            else "near" if len(failed) == 1 else "excluded")
            if cells:
                matrix.append({"product_name": prod["product_name"], "source_file": prod["source_file"],
                               "lifecycle": lifecycle, "decision": decision, "checks": cells,
                               "condition": prod.get("thermal_condition")})
        # Keep the whole verified set and only a few useful counterexamples.
        exact = [p for p in matrix if p["decision"] == "verified"]
        misses = sorted((p for p in matrix if p["decision"] != "verified"), key=lambda p: (
            p["decision"] != "near", -sum(c["status"] == "pass" for c in p["checks"]), p["product_name"]))
        matrix = exact + [m for m in misses if not exact or m["decision"] == "near"][:3]
        evidence_names = {p["product_name"] for p in excluded_eol + matches + excluded_temperature}
        citations = self._collect_citations_for_products([p for p in rows if p["product_name"] in evidence_names])
        return {
            "sql_where": where_sql,
            "decision_matrix": matrix,
            "matches": matches,
            "excluded_temperature": excluded_temperature,
            "excluded_eol": excluded_eol,
            "excluded_unspecified_lifecycle": excluded_unspecified_lifecycle,
            "citations": citations,
        }

    def compare_products(self, product_names: List[str]) -> Dict[str, Any]:
        """Return structured side-by-side comparison + caveats + provenance for >=2 SKUs."""
        matched, unresolved = self.resolve_product_names(product_names)
        quality_map = self.get_quality_reports()
        citations = self._collect_citations_for_products(matched)

        comparison_fields = [
            "product_name", "product_category", "manufacturer", "device_type", "lifecycle_status",
            "compute_platform", "compute_module_family", "compatible_compute_modules", "part_number",
            "price_usd", "lifecycle_horizon", "gpu_architecture", "cpu_cores", "cpu_architecture",
            "cuda_cores", "tensor_cores", "nvdla_engines", "perf_int8_base_tops",
            "perf_int8_super_tops", "perf_fp4_tflops", "perf_fp32_base_tflops", "perf_fp32_super_tflops",
            "perf_caveat", "memory_gb", "memory_type", "memory_bw_base_gbps", "memory_bw_super_gbps",
            "onboard_storage_gb", "power_base_raw", "power_super_raw", "power_input_v",
            "max_power_consumption_w", "cooling_type", "thermal_condition", "device_temp_min_c", "device_temp_max_c",
            "module_max_ttp_c", "module_max_junction_c", "ethernet_ports", "max_ethernet_speed",
            "poe_supported", "poe_ports", "can_ports", "gmsl_camera_inputs", "mipi_camera_inputs",
            "pcie_max_gen", "wifi_bluetooth", "cellular", "form_factor", "dimensions_mm",
            "ip_rating", "certifications", "shock_rating", "vibration_rating", "dgpu_support",
            "pin_compatible_with", "mig_capable",
            "extra_specs", "source_file", "pages_extracted",
        ]

        products_compact = []
        for p in matched:
            compact = {k: p.get(k) for k in comparison_fields if p.get(k) is not None}
            compact["field_pages"] = self.field_pages(p, comparison_fields)
            compact["summary_text"] = p.get("summary_text", "")
            compact["caveats"] = quality_map.get(p["product_name"], {}).get("caveats_detected", [])
            products_compact.append(compact)

        return {
            "products": products_compact,
            "unresolved_names": unresolved,
            "citations": citations,
        }

    def get_product_details(self, product_name: str) -> Dict[str, Any]:
        """Return complete typed fields, all lossless provenance rows, and quality caveats."""
        matched, unresolved = self.resolve_product_names([product_name])
        if not matched:
            return {"found": False, "query": product_name, "unresolved": unresolved, "citations": []}

        if len(matched) > 1:
            return {"found": False, "query": product_name, "candidates": [p["product_name"] for p in matched],
                    "reason": "Specify the exact product name or part number.", "citations": []}
        prod = matched[0]
        prov_rows = self.get_provenance_for_product(prod["product_name"])
        qual = self.get_quality_reports().get(prod["product_name"], {})
        citations = self._collect_citations_for_products([prod])
        return {
            "found": True,
            "product": {k: v for k, v in prod.items() if k != "cell_sources" and v is not None},
            "provenance_rows": prov_rows,
            "quality_audit": qual,
            "citations": citations,
        }

    def resolve_compatible_module(self, partner_product_name: str) -> Dict[str, Any]:
        """
        Attempt to look up the standalone Jetson module referenced by a partner box.
        Explicitly refuses to guess if the exact variant (e.g. Orin NX 8GB) is missing from the 20 PDFs.
        """
        matched, _ = self.resolve_product_names([partner_product_name])
        if not matched:
            return {"found": False, "reason": f"Product '{partner_product_name}' not found in catalog."}

        if len(matched) > 1:
            return {"found": False, "reason": "Select one exact partner product.",
                    "candidates": [p["product_name"] for p in matched], "citations": []}
        partner = matched[0]
        ref_module = partner.get("compatible_compute_modules")
        ref_family = partner.get("compute_module_family")
        if not ref_module:
            return {
                "found": False,
                "partner_product": partner["product_name"],
                "compute_module_family": ref_family,
                "reason": "Partner datasheet lists module family only without a specific module SKU.",
                "citations": self._collect_citations_for_products([partner]),
            }

        all_prods = self.list_all_products()
        exact_mod = [p for p in all_prods if p["product_name"].lower() == ref_module.lower()
                     or p["product_name"].lower().startswith(ref_module.lower() + " (")]
        if len(exact_mod) == 1:
            mod = exact_mod[0]
            return {
                "found": True,
                "partner_product": partner["product_name"],
                "referenced_module": ref_module,
                "module_record": {k: v for k, v in mod.items() if k != "cell_sources" and v is not None},
                "citations": self._collect_citations_for_products([partner, mod]),
            }

        return {
            "found": False,
            "partner_product": partner["product_name"],
            "referenced_module": ref_module,
            "reason": (
                f"Partner system '{partner['product_name']}' specifies '{ref_module}', "
                f"but no standalone datasheet for '{ref_module}' exists in the current catalog "
                f"(module-level core counts for that exact SKU are therefore unavailable without uploading its datasheet)."
            ),
            "citations": self._collect_citations_for_products([partner]),
        }
