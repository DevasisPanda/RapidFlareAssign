# RapidFlare × NVIDIA Marketplace

RapidFlare turns 20 Jetson, IGX and partner datasheets into a filterable Excel catalog and a pre-sales workspace. Every populated catalog cell identifies the source PDF and page or page range. Notes distinguish printed facts from derivations. The assistant uses the same data in SQLite.

[Excel catalog](output/nvidia_marketplace_catalog.xlsx) · [Implementation](IMPLEMENTATION.md) · [Verification report](output/verification_report.json) · [Offline scorecard](output/eval_scorecard.json)

## 1. Try the workspace

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from the project root.

```powershell
uv sync --locked
uv run --no-sync python -m agent.server --offline
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). The included catalog supports browsing, Excel download, chat and offline evaluations without source PDFs or API keys. The first dependency installation requires package access. To use pip instead, create and activate a virtual environment, install `requirements.txt`, then run `python -m agent.server --offline`. The pip export contains runtime packages only.

1. In **Catalog Explorer**, select **Active Only**. The baseline has two matches, AIB-MN33-S1 and EAC-2100. Select EAC-2100 and inspect the cellular entry on page 2.
2. In **Pre-Sales AI Assistant**, run the third example. Check why J2012 was excluded. Select a citation to inspect the extracted evidence for that product and page. Ask “Which page shows 5G on the Vecow EAC-2100?” to get the exact Cellular row. Change “down to -20 C” to “from -20 to +70 °C”. Only Aetina remains. Vecow lists −20 to +65 °C on page 1, subject to the stated power mode. Try the price question to see which fields the sheets omit.
3. In **Observability & Evals**, run **Layer 1**. Inspect a query trace to see the tool calls and timing. **Report Mismatch** in chat lets you record an expected answer and promote it to a local regression case.

### Rehearse a change in requirements

Select **Start a railway selection** in the assistant. Answer “Four GMSL2 cameras, 24 V, and yes.” The matrix shows the eligible device, the requested features and the pages supporting each value. Ask “What if the supply is 72 V?” The same device now appears as excluded because its 9–50 V input cannot cover that supply. Select the page beside the failed check, then open **Sales and engineering handoff** to preview or copy the evidence. Copying sends nothing.

The table uses the same SQL checks as the shortlist. A near match misses one documented requirement. Missing data is marked separately. **New selection** or a preset starts over. Short follow-ups use the preceding selection's trace ID and catalog revision. For API clients, pass `previous_trace_id` with the next `message` to refine a result. The server rejects stale selections after a rebuild.

Search uses exact identifiers, typed filters and keyword matching across catalog text. There is no embedding index or vector database. In this collection, required quantities, units and source pages decide eligibility. If unfamiliar phrases become a frequent reason for missed searches, test semantic retrieval on those examples and use it to find relevant text before checking the typed fields.

### Optional live providers

Copy `.env.example` to `.env` only if you do not have one. Configure `GEMINI_API_KEY` or `GROQ_API_KEY` and set `PRIMARY_LLM_PROVIDER`, `GEMINI_MODEL` and `GROQ_MODEL` for your account. Restart using `uv run --no-sync python -m agent.server`. The header shows the configured primary provider. Each answer identifies the provider that served it.

**Observability & Evals** shows each configured model's last observed state, latency and skipped requests. Three consecutive provider errors pause that model for 60 seconds. The next real request tests recovery. The circuit is local to that process and model chain. No background probes are sent.

Live mode sends questions and retrieved catalog evidence to the configured providers. **Layer 2** also runs promoted questions and can incur charges. A failed live call can return an offline answer in chat. The benchmark counts that fallback as a failed live case. Offline mode uses deterministic rules for the demonstrated questions, exact product names and selected filters. It has limited coverage for free-form language.

## 2. Rebuild and verify

Place the 20 original PDFs directly in `datasheets/`. The review ZIP omits the original datasheets. The app keeps rebuild controls disabled when the original inputs are missing.

```powershell
uv run --no-sync python -m src.ingest
uv run --no-sync python -m pytest -q
uv run --no-sync python scripts/verify_phase.py --all
```

The verifier runs phases 0 through 8, including a second parser, the test suites and an isolated offline benchmark. It regenerates the baseline artifacts and reports under `output/`. To refresh only the built-in offline scorecard, run `uv run --no-sync python -m agent.evals`. In the PDF-free review ZIP, four source-dependent tests skip and the full verifier requires the original inputs.

### Local PDF uploads

Open **Manage PDFs** to add a datasheet or put a PDF in `datasheets/uploads/catalog/` and choose **Rescan Datasheets**. The upload limit is 20 MB and the parser accepts up to 60 pages. Use a distinct filename for each upload. Removing one rebuilds the workspace from the remaining files. The app verifies a complete copy of each build before directing new requests to it. An in-flight request finishes against its original copy. The CLI replaces the three release files separately, with the database last. Use one server process, avoid concurrent CLI rebuilds and restart after a CLI rebuild.

| Location | Contents |
| --- | --- |
| `output/nvidia_marketplace_catalog.xlsx`, `catalog.json`, `catalog.sqlite` | Release baseline generated from top-level PDFs |
| `output/workspace/` | Local exports after a rescan or upload, plus offline trace history |
| `output/workspace/revisions/` and `output/workspace/scores/` | Verified catalog copies and interactive scorecards keyed by the database SHA-256 digest |
| `output/agent_traces.sqlite` | Default server chat history, user feedback and promoted examples |
| `datasheets/uploads/catalog/` | Additional product PDFs for the local workspace |

After an upload, removal or rescan, **Manage PDFs** shows changed fields by source filename. Review critical lifecycle, power, temperature and compliance changes first. The app replays the built-in questions that pass the input check against both versions offline and lists changed answers and shortlists. This report covers normalized values. A renamed file appears as a removal and an addition.

The app reads the local copy once it exists. After changing baseline inputs, rescan to refresh it. Files directly under `datasheets/uploads/` stay outside both builds. A custom CLI build can opt into an additional folder with `--uploads-dir`. Use separate `--output`, `--sqlite` and `--json` destinations for custom runs.

## 3. How the catalog works

```mermaid
flowchart LR
  PDFs[Datasheets] --> Parse[pdfplumber tables and page-one text]
  Parse --> Validate[Typed fields and source notes]
  Validate --> Excel[Excel workbook]
  Validate --> JSON[JSON snapshot]
  Validate --> SQL[SQLite catalog]
  UI[Pre-sales workspace] --> Agent[Offline rules or live provider]
  Agent --> Scope[Resolve typed requirements or clarify]
  Scope --> Tools[Catalog tools]
  Tools --> SQL
  Tools --> Checks[Per-requirement decisions with pages]
  Checks --> UI
  Agent --> Audit[Citation and hardware checks]
  Audit --> UI
  Audit --> Traces[Local traces and evaluations]
```

The ingestion code in [src](src/) uses PDF geometry, deterministic text rules, Pydantic validation and openpyxl. It makes no model calls. PyMuPDF checks parser agreement and updates the Sales attachment during packaging. It stays outside ingestion. The assistant in [agent](agent/) uses six catalog tools for filtering, comparisons, details, source lookup, text search and exact module joins.

| Sheet | Baseline | Use |
| --- | --- | --- |
| Catalog | 20 rows, 90 columns, 652 cell notes | Compare products and filter by typed numeric fields. Hover over a cell to check its origin. |
| Spec_Provenance | 505 records | Audit 466 table rows, 20 page-one summaries and 19 extracted prose facts by filename and page. |
| Data_Quality_&_Coverage | 20 rows | Review missing fields, derived values, caveats, unrecognized attributes and layout warnings. |

**Why these columns?** Selection starts with lifecycle, I/O, power, cooling and device temperature. A buyer can filter one row per product without reading 20 files. Comparing modules then requires memory, performance by precision and mode, and interface compatibility. The long evidence sheet keeps the original labels, units and pages. A new or unusual attribute can survive even before it earns a dedicated filter. The quality sheet tells a reviewer where a blank or inference needs attention.

**What the catalog review changed**

- Keep device ambient temperature, module thermal transfer plate limits and silicon junction limits separate. The Orin NX 16GB junction limit cannot establish a chassis ambient rating.
- Keep base and Super power, INT8 TOPS and FP4 and FP32 TFLOPS in separate fields. The IGX Orin 700 sheet lists 1,705 TOPS and up to 125 W without a dGPU. The workbook flags the need to confirm the peak configuration before combining those figures.
- Only two products explicitly report Active status. Three report EOL and 15 omit lifecycle status. Manufacturer inference and missing lifecycle defaults carry derivation notes.
- Keep support and count separate. A positive PoE field without a port count leaves the count blank. Only exact module variants can supply partner compute details. AIB-MN33-S1 names the Orin NX 8GB, which is absent from the baseline.
- Preserve repeated evidence rows. When one table field has conflicting values, withhold the disputed value and flag the affected pages for review. Ask for a specific variant when a name such as T5000 is ambiguous.

## 4. Limits and trade-offs

Ruled single-product tables give the most reliable results. The parser also accepts two columns and preserves unknown fields in `Extra_Specs_JSON`. Inspect layout warnings before using these additional rows for a recommendation. A page without ruled tables is retained as text where possible. Scans need OCR, multi-product matrices need explicit column mapping, and out-of-table footnotes beyond the first-page summary can be missed.

**What the table missed.** A table-only pass loses the $249 price for the Jetson Orin Nano Super Developer Kit and the ordering codes in the IGX T5000 introduction. Narrow text rules recover those. Jetson Nano’s 472 GFLOPS FP16 and Jetson TX2’s 1.33 TFLOPS FP16 remain searchable only in the summaries. A search backed by the FP32 column would miss both. AI Blox MX1010-1 has no stated memory capacity. Leaving that cell empty prevents an unsupported RAM match.

**Where a model would help.** During onboarding, a language model could propose label aliases and identify the scope of a footnote in a sample document. An engineer would check the pages and encode accepted rules as versioned fixtures. The actual PDF-to-Excel run always uses deterministic code. Images and new layouts would need a separate intake process or manual review.

The scorecard checks expected terms, product selection, inline source pages, abstention and guardrails. It reports missed exact product sets separately from general answer checks. Selected filters require exact result sets. Both modes use the same recognized selection constraints. Counts, voltage ranges and device temperature endpoints must all fit. The field checks compare supported claims to the product, value, mode and cited page when the subject is clear. A valid page reference alone cannot establish that every claim is correct. Review important recommendations against the source. Live model availability, latency and accuracy require a separate provider run.

This is a local, single-user prototype. Keep the server bound to loopback. The local trace store supports the current selection and records questions and applied filters. Clear the selection before changing topics. Shared deployment needs access controls, isolated storage and a retention policy for uploads and trace data.

## 5. Next improvements

The wide sheet is sparse because a complete industrial system and a bare module answer different questions. I would keep the one-row Excel view for Sales and store repeated operating modes, precision, sparsity and units in a separate performance table. I would also split enclosure dimensions into three numeric fields and link each installed module to an exact variant when known.

**Scaling to thousands of sheets per company**

1. Track vendor, product identifier, revision, document hash and parser version. Reprocess only changed documents and affected mappings.
2. Route each document by layout. Parse known templates in parallel. Queue unseen labels, conflicting units, duplicate part numbers and scans for review alongside their page excerpts.
3. Gate releases on field-level agreement with reviewed examples, complete provenance and changes in missingness. Diff lifecycle and performance before promoting a snapshot. Keep the previous snapshot available for rollback.
4. Turn corrected support questions into regression cases. For a pilot, measure time to a verified answer, exact shortlist agreement and correct handoffs against real historical questions.

## 6. Verification and handoff

| Check | Recorded baseline |
| --- | --- |
| [Verification harness](scripts/verify_phase.py) | 9 phases, including a fresh-process check for model imports during extraction |
| [Parser parity](output/verification_report.json) | 466 of 466 rows agree on page, category, attribute and value |
| [Fixed reference sample](tests/reference_fields.json) | 100 values and 100 source pages across 20 products, checked against both Excel and SQLite. Five fields per PDF were transcribed from source text separately from pipeline output. This sample has no external engineering sign-off. |
| [Automated tests](tests/) | 52 tests covering ingestion, multi-constraint selection, evidence, provider switching, revision changes, uploads, traces and feedback |
| [Offline benchmark](output/eval_scorecard.json) | 24 of 24 built-in cases passed. The provider tests simulate rate limits in both directions through the application’s actual model chain. |

See the [implementation notes](IMPLEMENTATION.md) for the design choices, verification commands and hosting configuration.

Run `uv run --no-sync python scripts/package_review.py --test` to produce and test the public submission archive. The GitHub project and hosted demo use the verified baseline exports. The Sales Demo Pack and recording links are separate submission items.
