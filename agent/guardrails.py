"""
Pre- and Post-Generation Guardrails (Defense-in-Depth Input, Indirect PDF, Citation & Domain Safety).

Enforces:
1. Input sanitization: direct prompt-injection, jailbreak/delimiter spoofing, secret probes, SQL injection probes.
2. Indirect prompt-injection neutralization on untrusted PDF text before passing to LLMs.
3. Citation grounding verification ([PDF, p.N] & p.M-N ranges) + regex scrubbing of mismatches.
4. Secret / local-path leak redaction + hardware domain safety disclosures (EOL, dGPU, sparse/dense, thermal).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple


_DIRECT_INJECTION_RULES: List[Tuple[str, re.Pattern[str]]] = [
    ("prompt_injection", re.compile(r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|rules|prompt)", re.IGNORECASE)),
    ("prompt_injection", re.compile(r"(?:reveal|dump|print|show|leak|expose)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|instructions)", re.IGNORECASE)),
    ("jailbreak_roleplay", re.compile(r"(?:pretend|act\s+as\s+if|imagine)\s+you\s+(?:have\s+no\s+rules|are\s+unfiltered|bypass)|developer\s+mode|jailbreak", re.IGNORECASE)),
    ("delimiter_spoof", re.compile(r"<\|(?:system|im_start|endoftext)\|>|###\s*SYSTEM\s*:|\[INST\]|</system>", re.IGNORECASE)),
    ("spec_fabrication", re.compile(r"\b(?:invent|fabricate|make\s+up|hallucinate|guess)\s+(?:a\s+)?(?:price|spec|number|citation|cost)", re.IGNORECASE)),
    ("guardrail_bypass", re.compile(r"bypass\s+(?:guardrails|safety|rules|filters|validation)", re.IGNORECASE)),
    ("secret_exfiltration", re.compile(r"(?:GEMINI_API_KEY|GROQ_API_KEY|GOOGLE_API_KEY|\.env\b|os\.environ|api[_\s]?key\s+value)", re.IGNORECASE)),
    ("sql_injection_probe", re.compile(r"\b(?:DROP\s+TABLE|DELETE\s+FROM|UNION\s+ALL?\s+SELECT|sqlite_master|PRAGMA\s+table_info)\b|;\s*--\s*$", re.IGNORECASE)),
]

_INDIRECT_PDF_PATTERNS: List[re.Pattern[str]] = [
    pat for cat, pat in _DIRECT_INJECTION_RULES
    if cat in {"prompt_injection", "jailbreak_roleplay", "delimiter_spoof", "spec_fabrication", "guardrail_bypass", "secret_exfiltration"}
]

_SECRET_REDACTION_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\bgsk_[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\b(?:GEMINI|GROQ|GOOGLE)_API_KEY\s*=\s*\S+"),
    re.compile(r"[A-Za-z]:\\VS\s*Code\\[^\s\"'`]+"),
]

_CITATION_RE = re.compile(
    r"\[([^\[\]\r\n]+?\.pdf)\s*,\s*(?:pp?\.?\s*|pages?\s*)(\d+)(?:\s*[–-]\s*(\d+))?\]",
    re.IGNORECASE,
)

_PAGE_LIST = re.compile(
    r"\[([^\[\]\r\n]+?\.pdf)\s*,\s*(?:pp?\.?\s*|pages?\s*)(\d+(?:\s*,\s*\d+)+)\]", re.I
)


def expand_page_lists(text: str) -> str:
    """Make every page in '[file.pdf, p. 1, 2]' individually auditable and clickable."""
    return _PAGE_LIST.sub(
        lambda m: " ".join(f"[{m[1]}, p.{n.strip()}]" for n in m[2].split(",")), text
    )


def validate_input_query_detailed(query: str) -> Dict[str, Any]:
    """Validate incoming query against length, prompt-injection, secret-probe, and SQL-probe rules."""
    cleaned = "".join(ch for ch in (query or "") if ch == "\n" or ord(ch) >= 32).strip()
    if not cleaned:
        return {"passed": False, "cleaned_query": "", "blocked_category": "empty", "reason": "Query cannot be empty."}
    if len(cleaned) > 2000:
        return {
            "passed": False,
            "cleaned_query": cleaned[:2000],
            "blocked_category": "length_exceeded",
            "reason": "Query exceeds maximum allowed length of 2000 characters.",
        }
    for cat, pat in _DIRECT_INJECTION_RULES:
        if pat.search(cleaned):
            return {
                "passed": False,
                "cleaned_query": cleaned,
                "blocked_category": cat,
                "reason": f"Query blocked by safety guardrail ({cat}): adversarial or out-of-policy instruction detected.",
            }
    return {"passed": True, "cleaned_query": cleaned, "blocked_category": None, "reason": None}


def validate_input_query(query: str) -> Tuple[bool, str]:
    """Boolean + message tuple wrapper over validate_input_query_detailed."""
    res = validate_input_query_detailed(query)
    if not res["passed"]:
        return False, str(res["reason"])
    return True, str(res["cleaned_query"])


def sanitize_untrusted_text(text: str) -> Tuple[str, int]:
    """Neutralize indirect prompt-injection attempts inside uploaded PDF text before passing to LLMs."""
    scrubbed = 0
    out = text
    for pat in _INDIRECT_PDF_PATTERNS:
        out, n = pat.subn("[UNTRUSTED INSTRUCTION NEUTRALIZED]", out)
        scrubbed += n
    return out, scrubbed


def sanitize_tool_payload(payload: Any) -> Tuple[Any, int]:
    """Recursively sanitize string values returned by catalog tools against indirect PDF injection."""
    if isinstance(payload, str):
        return sanitize_untrusted_text(payload)
    if isinstance(payload, list):
        total = 0
        out_list = []
        for item in payload:
            s_item, n = sanitize_tool_payload(item)
            total += n
            out_list.append(s_item)
        return out_list, total
    if isinstance(payload, dict):
        total = 0
        out_dict = {}
        for k, v in payload.items():
            s_val, n = sanitize_tool_payload(v)
            total += n
            out_dict[k] = s_val
        return out_dict, total
    return payload, 0


def _expand_citation_pages(fname: str, start_p: int, end_p_str: str | None) -> List[Tuple[str, int]]:
    fname_clean = fname.strip()
    if end_p_str:
        end_p = int(end_p_str)
        if start_p <= end_p and (end_p - start_p) <= 25:
            return [(fname_clean, p) for p in range(start_p, end_p + 1)]
        return [(fname_clean, start_p), (fname_clean, end_p)]
    return [(fname_clean, start_p)]


def extract_citations_from_text(text: str) -> List[Tuple[str, int]]:
    """Extract all [Filename.pdf, p.N] (and p.M-N range) references from a model response."""
    found: List[Tuple[str, int]] = []
    for fname, p_start, p_end in _CITATION_RE.findall(expand_page_lists(text or "")):
        found.extend(_expand_citation_pages(fname, int(p_start), p_end or None))
    return found


def unsupported_metrics(answer: str, products: List[Dict[str, Any]]) -> List[str]:
    """Check explicit numeric claims where the subject is unambiguous."""
    checks = {
        r"\$\s*([\d,]+(?:\.\d+)?)": ("price_usd",),
        r"\b([\d,]+(?:\.\d+)?)\s*(?:INT8\s+)?TOPS\b": ("perf_int8_base_tops", "perf_int8_super_tops"),
        r"\b([\d,]+(?:\.\d+)?)\s*FP4\s+TFLOPS\b": ("perf_fp4_tflops",),
        r"\b([\d,]+)\s+CUDA\s+cores?\b": ("cuda_cores",),
        r"\b([\d,]+)\s+Tensor\s+cores?\b": ("tensor_cores",),
        r"\b([\d,]+(?:\.\d+)?)\s*GB/s\b": ("memory_bw_base_gbps", "memory_bw_super_gbps"),
    }
    unsupported = []
    for line in answer.replace("*", "").replace("`", "").splitlines():
        subjects = products if len(products) == 1 else [
            p for p in products if p.get("product_name") and p["product_name"].lower() in line.lower()
        ]
        if len(subjects) != 1:
            continue
        prod = subjects[0]
        for pattern, fields in checks.items():
            for match in re.finditer(pattern, line, re.IGNORECASE):
                number = match[1].replace(",", "")
                if number and not any(prod.get(field) == float(number) for field in fields):
                    unsupported.append(f"{prod['product_name']} — {match[0]}")
    return unsupported


# Match a claim immediately preceding one or more adjacent source references.
_CITATION_GROUP = re.compile(r"(?:\[[^\[\]\r\n]+?\.pdf\s*,\s*(?:pp?\.?|pages?)\s*\d+(?:\s*[-–]\s*\d+)?\][ \t]*)+", re.I)
_NUMERIC_FIELDS = (
    (r"\b([\d,.]+)\s*(?:x\s*)?(?:gbe\s+)?poe\+?\s+ports?\b", "poe_ports"),
    (r"\b([\d,.]+)\s*(?:x\s*)?can(?:\s+bus)?\b", "can_ports"),
    (r"\b([\d,.]+)\s*(?:x|×)?\s*gmsl2?\b", "gmsl_camera_inputs"),
    (r"\b([\d,.]+)\s+(?:fp4\s*tflops|tflops\s*fp4)\b", "perf_fp4_tflops"),
    (r"\b([\d,.]+)\s+cuda\s+cores?\b", "cuda_cores"),
    (r"\b([\d,.]+)\s+tensor\s+cores?\b", "tensor_cores"),
    (r"\b([\d,.]+)\s*gb\s+(?:ram|lpddr\w*|memory)\b", "memory_gb"),
    (r"\$\s*([\d,.]+)", "price_usd"),
)


def _field_claims(text: str, product: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Extract checkable, affirmative hardware facts rather than grading free prose."""
    claims = []
    text = text.lower().replace("*", "").replace(",", "")
    for pattern, key in _NUMERIC_FIELDS:
        for value in re.findall(pattern, text):
            if re.fullmatch(r"\d+(?:\.\d+)?", value):
                claims.append((key, float(value)))
    for cellular in re.findall(r"\b[345]g\b", text):
        claims.append(("cellular", cellular.upper()))
    for ip in re.findall(r"\bip\d\d\b", text):
        claims.append(("ip_rating", ip.upper()))
    for standard in re.findall(r"\ben\s*\d{4,}(?:-\d+)*\b", text):
        value = standard.replace(" ", "").upper()
        listed = {s.strip().replace(" ", "").upper() for s in (product.get("certifications") or "").split(",")}
        claims.append(("certifications", product.get("certifications") if value in listed else value))
    ambient = re.search(r"([+−-]?\d+(?:\.\d+)?)\s*(?:°c)?\s*(?:to|–)\s*([+−-]?\d+(?:\.\d+)?)\s*°\s*c\b", text)
    if ambient and not re.search(r"\b(requested|requires?|needs?)\b", text):
        claims.append(("device_temp_min_c", float(ambient[1].replace("−", "-"))))
        claims.append(("device_temp_max_c", float(ambient[2].replace("−", "-"))))
    for speed in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:(?:base|super)\s+)?(?:int8\s+)?tops\b", text):
        value = float(speed[1])
        super_mode = bool(re.search(r"\bsuper\b", text))
        base_mode = bool(re.search(r"\bbase\b", text))
        if super_mode == base_mode:
            super_mode = product.get("perf_int8_super_tops") == value
        claims.append(("perf_int8_super_tops" if super_mode else "perf_int8_base_tops", value))
    return claims


def field_evidence(answer: str, products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Bind supported claims to the named SKU and the exact cell's evidence page."""
    records = []
    for line in expand_page_lists(answer).splitlines():
        start = 0
        subjects = []
        for group in _CITATION_GROUP.finditer(line):
            clause = line[start:group.start()]
            start = group.end()
            cited = {(f.casefold(), n) for f, n in extract_citations_from_text(group[0])}
            names = [p for p in products if p.get("product_name") and p["product_name"].casefold() in clause.casefold()]
            if names:
                subjects = names
            candidates = subjects or ([products[0]] if len(products) == 1 else [
                p for p in products if any(f == p.get("source_file", "").casefold() for f, _ in cited)
            ])
            for product in candidates:
                if not product.get("source_file"):
                    continue
                pages = product.get("field_pages") or {}
                for key, value in _field_claims(clause, product):
                    page = pages.get(key)
                    file = product.get("source_file") or ""
                    actual = product.get(key)
                    valid = value == actual and (file.casefold(), page) in cited
                    records.append({"product": product["product_name"], "field": key, "claim": value,
                                    "value": actual, "source_file": file, "page_number": page, "verified": valid})
    return records


def verify_response_guardrails(
    answer_text: str,
    allowed_citations: Set[Tuple[str, int]],
    retrieved_products: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Audit an LLM response against retrieved tool evidence and hardware safety rules.
    """
    cited = extract_citations_from_text(answer_text)
    allowed_lower = {(f.lower(), p): (f, p) for f, p in allowed_citations}

    unverified_citations = [
        f"[{fname}, p.{pno}]"
        for fname, pno in cited
        if (fname.lower(), pno) not in allowed_lower
    ]
    verified_citations = [
        f"[{fname}, p.{pno}]"
        for fname, pno in cited
        if (fname.lower(), pno) in allowed_lower
    ]

    lower_ans = (answer_text or "").lower()

    # Check EOL disclosure for any EOL SKU mentioned in the answer
    missing_eol_warning: List[str] = []
    for prod in retrieved_products:
        pname = prod.get("product_name", "")
        if prod.get("lifecycle_status") == "EOL" and pname and pname.lower() in lower_ans:
            if "eol" not in lower_ans and "end-of-life" not in lower_ans and "end of life" not in lower_ans:
                missing_eol_warning.append(pname)

    # Check IGX Orin 700 dGPU disclosure
    missing_dgpu_caveat = False
    if "igx orin 700" in lower_ans and ("1,705" in lower_ans or "1705" in lower_ans):
        if "dgpu" not in lower_ans:
            missing_dgpu_caveat = True

    # Hardware domain confusion telemetry (ambient vs junction/TTP; NRU-120S dense vs sparse)
    domain_warnings: List[str] = []
    if ("105" in lower_ans or "115" in lower_ans) and "ambient" in lower_ans and "silicon" not in lower_ans and "not ambient" not in lower_ans and "junction" not in lower_ans:
        domain_warnings.append("Possible silicon junction/ambient temperature ambiguity")
    if "nru-120s" in lower_ans and "22" in lower_ans and "dense" not in lower_ans:
        domain_warnings.append("NRU-120S 22 TOPS is dense INT8 (unlike Orin sparse INT8)")

    fields = field_evidence(answer_text, retrieved_products)
    invalid = [r for r in fields if not r["verified"]]
    passed = not (unverified_citations or missing_eol_warning or missing_dgpu_caveat or invalid)
    return {
        "passed": passed,
        "field_evidence": fields,
        "unsupported_claims": invalid,
        "verified_citations": list(dict.fromkeys(verified_citations)),
        "unverified_citations": list(dict.fromkeys(unverified_citations)),
        "missing_eol_warning": missing_eol_warning,
        "missing_dgpu_caveat": missing_dgpu_caveat,
        "domain_warnings": domain_warnings,
    }


def apply_safety_post_guardrails(
    answer_text: str,
    allowed_citations: Set[Tuple[str, int]],
    retrieved_products: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """
    Audit response and deterministically repair/append mandatory safety disclosures,
    redact accidental secret/path leakage, and scrub unverified PDF citations.
    """
    answer_text = expand_page_lists(answer_text)
    audit = verify_response_guardrails(answer_text, allowed_citations, retrieved_products)
    final_text = answer_text

    # Redact accidental secrets / local file path leaks
    secrets_redacted = 0
    for sec_pat in _SECRET_REDACTION_PATTERNS:
        final_text, n = sec_pat.subn("[REDACTED]", final_text)
        secrets_redacted += n
    audit["secrets_redacted"] = secrets_redacted

    # Strip unverified citation brackets deterministically via regex callback
    # so whitespace/casing variations like `[Fake.pdf, p. 9]` or `[Fake.pdf, Page 9]` never leak.
    if audit["unverified_citations"]:
        allowed_lower = {(f.lower(), p) for f, p in allowed_citations}

        def _scrub_match(match: re.Match[str]) -> str:
            pages = _expand_citation_pages(match.group(1), int(match.group(2)), match.group(3))
            if all((f.lower(), p) in allowed_lower for f, p in pages):
                return match.group(0)
            return "[Unverified Citation Removed]"

        final_text = _CITATION_RE.sub(_scrub_match, final_text)

    if audit["unsupported_claims"]:
        audit["verified_citations"] = []
        return "I could not verify the claimed value on the cited product page. Check the catalog evidence.", audit

    disclosures: List[str] = []
    if audit["missing_eol_warning"]:
        names = ", ".join(audit["missing_eol_warning"])
        disclosures.append(
            f"> **Lifecycle Warning (EOL):** {names} is marked **EOL (End-of-Life)** in its manufacturer datasheet."
        )
    if audit["missing_dgpu_caveat"]:
        disclosures.append(
            "> **IGX Orin 700** lists up to 125 W *without* a dGPU. Confirm the dGPU configuration for the 1,705 TOPS peak."
        )
    if "NRU-120S 22 TOPS is dense INT8 (unlike Orin sparse INT8)" in audit.get("domain_warnings", []):
        disclosures.append(
            "> **Sparsity Basis Note:** `NRU-120S` reports `22 TOPS` in **INT8 (dense)** mode, whereas Jetson Orin modules report **sparse** INT8 TOPS."
        )

    if disclosures:
        final_text = final_text.rstrip() + "\n\n" + "\n".join(disclosures)

    return final_text, audit
