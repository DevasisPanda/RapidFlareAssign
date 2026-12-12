"""Record only the five sales questions, separately from local chat history."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from agent.evals import build_benchmark_dataset
from agent.orchestrator import PreSalesOrchestrator

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"


async def record() -> None:
    load_dotenv(ROOT / ".env")
    with TemporaryDirectory() as temp:
        bot = PreSalesOrchestrator(OUTPUT / "catalog.sqlite", Path(temp) / "traces.sqlite")
        products = bot.toolkit.list_all_products()
        files = {p["source_file"] for p in products}
        originals = {p.name for p in (ROOT / "datasheets").glob("*.pdf")}
        if (len(products) != 20 or len(files) != 20 or any(not f.endswith("_datasheet.pdf") for f in files)
                or (originals and files != originals)):
            raise SystemExit("Use the 20-product baseline for this recording.")
        if bot.agent is None:
            raise SystemExit("Configure a provider before using --live.")
        records = []
        dest = OUTPUT / "workspace" / "demo_answers.json"
        dest.parent.mkdir(exist_ok=True)
        for case in build_benchmark_dataset().cases[:5]:
            result = await bot.ask(case.inputs)
            item = {key: result[key] for key in (
                "query", "answer", "active_provider", "active_model", "failover_triggered",
                "matched_products", "excluded_eol_products", "is_unanswerable", "citations",
            )}
            item["category"] = case.metadata.category
            item["guardrail_passed"] = result["guardrail_audit"]["passed"]
            records.append(item)
            dest.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(case.name, item["active_provider"], item["active_model"], len(item["answer"]), "characters")
        print(f"Review complete answers in {dest} before sharing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Allow paid provider requests.")
    parser.parse_args()
    asyncio.run(record())
