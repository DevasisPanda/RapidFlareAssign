"""Carry only structured buyer requirements between turns and prepare a local handoff."""
from __future__ import annotations

import re
from dataclasses import replace

from agent.requirements import Requirements


def refine(query: str, parsed: Requirements, previous: dict | None) -> tuple[Requirements, bool, str | None]:
    """An independent question starts over. A short update changes only the mentioned limits."""
    text = query.lower().strip().replace("−", "-")
    new = parsed.filters()
    follow = bool(previous and not re.match(
        r"(?:which |list |find |recommend |i need |compare |show (?:me )?all |new (?:search|question))", text
    ) and (re.match(r"(what (if|about)|how about|and |also |change |make |instead |now |same |use |keep )", text)
           or (not parsed.product_name and len(text.split()) <= 14 and (new or previous.get("pending")))))
    railway = "railway" in text
    if follow:
        railway |= previous["railway"]
        old = previous["filters"].copy()
        if parsed.product_name:
            old.pop("manufacturer", None)
        if previous.get("pending") and railway and re.search(
            r"(?:^|,\s*|and\s+)no[.!]?$|en\s*50155 (?:is )?(?:optional|not required)", text
        ):
            old.pop("certifications_contains", None)
            new.pop("certifications_contains", None)
        if parsed.input_voltage is None and re.search(r"\b(voltage|supply)\b", text) and not new:
            return Requirements(**old), railway, "What DC input voltage or range should I check, in volts?"
        if ("min_operating_temp_max_c" in new and new.get("max_operating_temp_min_c") == new["min_operating_temp_max_c"]
                and "max_operating_temp_min_c" in old and not re.search(r"\b(at|exactly)\b", text)):
            # A new positive hot endpoint keeps the previous cold endpoint, and vice versa.
            new.pop("min_operating_temp_max_c" if new["min_operating_temp_max_c"] < 0 else "max_operating_temp_min_c")
        if not new and not parsed.unsupported and not re.fullmatch(r"yes[.!]?|no[.!]?", text):
            return Requirements(**old), railway, "Which requirement should change? Include the count or value and its unit."
        parsed = replace(Requirements(**old), **new, unsupported=parsed.unsupported)
    if parsed.unsupported:
        return parsed, railway, None
    cold, hot = parsed.max_operating_temp_min_c, parsed.min_operating_temp_max_c
    if cold is not None and hot is not None and cold > hot:
        return parsed, railway, "The minimum exceeds the maximum. Please give the complete operating range in °C."
    if parsed.min_gmsl_inputs is not None and not parsed.require_gmsl:
        return parsed, railway, (f"Which camera interface should I check for {parsed.min_gmsl_inputs} cameras? "
                                 "I can verify GMSL or GMSL2 counts. Other interfaces require engineering review.")
    if (railway and not parsed.product_name and not parsed.require_gmsl and not parsed.input_voltage
            and cold is None and hot is None):
        return parsed, True, ("For an Active railway system, how many GMSL or GMSL2 cameras do you need, "
                              "what DC supply is available, and is EN50155 required?")
    if railway and previous and follow and previous.get("pending") and not parsed.input_voltage:
        return parsed, True, "What DC supply voltage or range should I check?"
    return parsed, railway, None


def handoff(query: str, matrix: list[dict], matched: list[str], missing: str | None,
            citations: list[dict], revision: str, railway: bool) -> str:
    lines = ["Sales and applications engineering review", "Buyer request — " + query]
    if railway:
        lines.append("Application — Railway")
    if matched:
        lines.append("Products in the answer — " + ", ".join(matched))
    if matrix:
        lines.append("Requirements — " + " · ".join(c["label"] for c in matrix[0]["checks"]))
    evidence = {(c["source_file"], c["page_number"]) for c in citations}
    for item in matrix:
        facts = []
        for cell in item["checks"]:
            facts.append(f"{cell['label']} → {cell['value']} ({cell['status']})")
            if cell["page"]:
                evidence.add((item["source_file"], cell["page"]))
        decision = {"near": "excluded, one conflict", "insufficient": "insufficient evidence",
                    "excluded": "excluded", "verified": "verified"}[item["decision"]]
        lines.append(f"{item['product_name']} [{decision}] — " + ", ".join(facts))
        if item.get("condition"):
            lines.append("Operating condition — " + item["condition"])
    if missing:
        lines.append("Needs review — " + missing)
    if evidence:
        lines.append("Evidence — " + ", ".join(f"{file} p.{page}" for file, page in sorted(evidence)))
    if re.search(r"price|lead time|stock|cost|quote", query, re.I):
        lines.append("Sales — Confirm quantity, destination, quote and availability.")
    lines.extend(["Engineering — Confirm configuration and unresolved limits before approval.",
                  "Catalog revision — " + revision[:12]])
    return "\n".join(lines)
