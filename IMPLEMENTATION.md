# RapidFlare implementation

## Data and decisions

| Stage | Implementation | Why |
| --- | --- | --- |
| Extract | `src/pdf_extractor.py` reads ruled PDF tables and selected page-one prose with deterministic rules. | The ingestion can be rerun and audited without a model. |
| Normalize and export | `src/normalizer.py` maps fields, retains conflicts and provenance, and feeds the Excel, SQLite and JSON writers. | Sales gets a filterable workbook. The assistant gets numeric fields with matching evidence. |
| Select and explain | `agent/requirements.py` and `agent/catalog_tools.py` resolve recognized requirements. The same SQL predicates decide eligibility and fill the comparison table. | A buyer can verify each condition and see why a product drops out. |
| Answer and review | `agent/orchestrator.py` handles catalog questions and optional local Gemini/Groq synthesis. Supported claims are checked against product, value, mode and page. | Users can follow the evidence and hand unresolved questions to Sales or Engineering. |
| Rebuild | A local rescan pins an immutable revision, compares the old and new catalogs and replays eligible built-in questions. | A request keeps one version of the catalog and a reviewer can see which answers changed. |

SQLite fits the typed constraints in these 20 datasheets. Keyword matching handles supporting prose. Revisit semantic retrieval when real buyer questions show missed evidence in larger sets of manuals. Retain SQL for eligibility checks.

## Reproduce the checks

Install with `uv sync --locked`. The included catalog supports `uv run --no-sync python -m agent.server --offline` and `uv run --no-sync python -m pytest -q` without source PDFs. Place the original 20 datasheets directly under `datasheets/` to run `uv run --no-sync python -m src.ingest` or all nine checks with `uv run --no-sync python scripts/verify_phase.py --all`.

The verification report covers 466 extracted table rows and a separate reference sample of 100 field values and their source pages. The 24-case offline scorecard covers product sets, citations, unsupported requests and caveats. The provider failover tests simulate responses locally. Those results apply to the tested cases and layouts.

## Hosted reviewer demo

The repository includes a [Render Blueprint](render.yaml) for a free Python web service. It installs `requirements.txt`, serves `agent.server:app` on Render's assigned port and uses `/api/health` to check readiness. In Render, create a Blueprint from the repository's default branch. For a manual Web Service, use the same build, start, health and environment settings from the YAML.

Hosted mode serves the baseline catalog, workbook download, source explorer, offline assistant, follow-ups and built-in scorecard. It keeps continuation state in temporary storage for the running instance. The local workspace also supports rebuilding, provider configuration, shared traces and feedback. Start a fresh selection if the hosted instance restarts.
