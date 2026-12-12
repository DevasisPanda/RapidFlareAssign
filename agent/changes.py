"""Compare two pinned catalogs and replay the built-in buyer questions locally."""
from agent.evals import build_benchmark_dataset
from agent.guardrails import validate_input_query_detailed
from agent.orchestrator import AgentDeps

_CRITICAL = {"lifecycle_status", "device_temp_min_c", "device_temp_max_c", "thermal_condition",
             "power_input_v", "certifications", "ip_rating", "part_number", "compatible_compute_modules"}
_METADATA = {"id", "source_file", "pages_extracted", "page_count", "field_pages", "cell_sources"}


def _outcome(orch, question):
    deps = AgentDeps.for_query(orch.toolkit, question)
    answer = orch._deterministic_offline_answer(question, deps)
    return answer, {"products": answer.matched_products, "unresolved": answer.is_unanswerable}


def catalog_changes(before, after) -> dict:
    """Use filenames as local document identities, including duplicate titles."""
    old, new = ({p["source_file"]: p for p in bot.toolkit.list_all_products()} for bot in (before, after))
    changes = []
    for source in sorted(old.keys() | new.keys()):
        left, right = old.get(source, {}), new.get(source, {})
        name = (right or left)["product_name"]
        if not left or not right:
            changes.append({"product": name, "source": source, "field": "document",
                            "before": left.get("product_name"), "after": right.get("product_name"),
                            "priority": "added" if right else "removed"})
            continue
        for key in sorted((left.keys() | right.keys()) - _METADATA):
            if left.get(key) == right.get(key):
                continue
            changes.append({"product": name, "source": source, "field": key, "before": left.get(key),
                            "after": right.get(key), "page": right["field_pages"].get(key),
                            "priority": "critical" if key in _CRITICAL else "review"})

    affected, replayed = [], 0
    if changes:
        for case in build_benchmark_dataset().cases:
            if not validate_input_query_detailed(case.inputs)["passed"]:
                continue
            a, prior = _outcome(before, case.inputs)
            b, current = _outcome(after, case.inputs)
            replayed += 1
            if prior != current or a.answer != b.answer:
                affected.append({"query": case.inputs, "before": prior, "after": current,
                                 "selection_changed": prior != current})
    return {"before": before.toolkit.revision, "after": after.toolkit.revision,
            "changes": changes, "replayed": replayed, "affected": affected}
