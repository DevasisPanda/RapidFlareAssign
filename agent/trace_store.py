"""
Lightweight Embedded SQLite Trace Ledger (Ultralight Observability).

Captures per-request latency, active LLM provider, Gemini <-> Groq failover status,
SQLite tools executed, guardrail pass/fail checks, and verified citations without
requiring a separate heavy tracing server.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List


class TraceStore:
    """Persistent SQLite store for agent execution traces and observability stats."""

    def __init__(self, db_path: Path = Path("output/agent_traces.sqlite")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    query TEXT NOT NULL,
                    active_provider TEXT NOT NULL,
                    active_model TEXT NOT NULL,
                    failover_triggered INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    tools_invoked_json TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    guardrail_passed INTEGER NOT NULL,
                    guardrail_detail_json TEXT NOT NULL,
                    is_unanswerable INTEGER NOT NULL,
                    answer_preview TEXT NOT NULL,
                    execution_graph_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(traces)").fetchall()}
            if "execution_graph_json" not in cols:
                conn.execute("ALTER TABLE traces ADD COLUMN execution_graph_json TEXT NOT NULL DEFAULT '{}'")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id INTEGER,
                    timestamp_utc TEXT NOT NULL,
                    query TEXT NOT NULL,
                    actual_answer TEXT NOT NULL,
                    expected_answer TEXT NOT NULL,
                    expected_terms_json TEXT NOT NULL,
                    issue_category TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    promoted_case_name TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_eval_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_name TEXT NOT NULL UNIQUE,
                    query TEXT NOT NULL,
                    expected_terms_json TEXT NOT NULL,
                    forbidden_terms_json TEXT NOT NULL DEFAULT '[]',
                    expected_products_json TEXT NOT NULL DEFAULT '[]',
                    expect_unanswerable INTEGER,
                    created_utc TEXT NOT NULL,
                    source_feedback_id INTEGER
                )
                """
            )
            conn.commit()

    def log_trace(
        self,
        *,
        query: str,
        active_provider: str,
        active_model: str,
        failover_triggered: bool,
        latency_ms: float,
        tools_invoked: List[str],
        citations: List[Dict[str, Any]],
        guardrail_passed: bool,
        guardrail_detail: Dict[str, Any],
        is_unanswerable: bool,
        answer: str,
        execution_graph: Optional[Dict[str, Any]] = None,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO traces (
                    timestamp_utc, query, active_provider, active_model,
                    failover_triggered, latency_ms, tools_invoked_json,
                    citations_json, guardrail_passed, guardrail_detail_json,
                    is_unanswerable, answer_preview, execution_graph_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    query,
                    active_provider,
                    active_model,
                    int(failover_triggered),
                    latency_ms,
                    json.dumps(tools_invoked),
                    json.dumps(citations),
                    int(guardrail_passed),
                    json.dumps(guardrail_detail),
                    int(is_unanswerable),
                    answer[:400],
                    json.dumps(execution_graph or {}),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    @staticmethod
    def _decode_trace_row(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["failover_triggered"] = bool(d["failover_triggered"])
        d["guardrail_passed"] = bool(d["guardrail_passed"])
        d["is_unanswerable"] = bool(d["is_unanswerable"])
        d["tools_invoked"] = json.loads(d.pop("tools_invoked_json"))
        d["citations"] = json.loads(d.pop("citations_json"))
        d["guardrail_detail"] = json.loads(d.pop("guardrail_detail_json"))
        raw_graph = d.pop("execution_graph_json", "{}")
        d["execution_graph"] = json.loads(raw_graph) if raw_graph else {}
        return d

    def list_traces(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._decode_trace_row(r) for r in rows]

    def get_trace(self, trace_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
        return self._decode_trace_row(row) if row else None

    def add_feedback(
        self,
        *,
        trace_id: Optional[int],
        query: str,
        actual_answer: str,
        expected_answer: str,
        expected_terms: List[str],
        issue_category: str,
        notes: str = "",
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        clean_terms = [t.strip() for t in expected_terms if t and t.strip()]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback_reports (
                    trace_id, timestamp_utc, query, actual_answer, expected_answer,
                    expected_terms_json, issue_category, notes, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open')
                """,
                (
                    trace_id,
                    ts,
                    query,
                    actual_answer[:2000],
                    expected_answer[:2000],
                    json.dumps(clean_terms),
                    issue_category.strip() or "Other",
                    notes.strip(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def list_feedback(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM feedback_reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["expected_terms"] = json.loads(d.pop("expected_terms_json"))
            out.append(d)
        return out

    def update_feedback_status(self, feedback_id: int, status: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            conn.execute("UPDATE feedback_reports SET status = ? WHERE id = ?", (status, feedback_id))
            conn.commit()
            row = conn.execute("SELECT * FROM feedback_reports WHERE id = ?", (feedback_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["expected_terms"] = json.loads(d.pop("expected_terms_json"))
        return d

    def promote_feedback_to_eval(
        self,
        feedback_id: int,
        *,
        expect_unanswerable: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM feedback_reports WHERE id = ?", (feedback_id,)).fetchone()
            if not row:
                raise KeyError(f"Feedback report #{feedback_id} not found")
            d = dict(row)
            terms = json.loads(d["expected_terms_json"])
            if not terms and d["expected_answer"]:
                terms = [w.strip(".,;:()") for w in d["expected_answer"].split() if len(w.strip(".,;:()")) >= 3][:4]
            case_name = f"user_reported_{feedback_id}"
            ts = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT OR REPLACE INTO custom_eval_cases (
                    case_name, query, expected_terms_json, forbidden_terms_json,
                    expected_products_json, expect_unanswerable, created_utc, source_feedback_id
                ) VALUES (?, ?, ?, '[]', '[]', ?, ?, ?)
                """,
                (
                    case_name,
                    d["query"],
                    json.dumps(terms),
                    None if expect_unanswerable is None else int(expect_unanswerable),
                    ts,
                    feedback_id,
                ),
            )
            conn.execute(
                "UPDATE feedback_reports SET status = 'promoted', promoted_case_name = ? WHERE id = ?",
                (case_name, feedback_id),
            )
            conn.commit()
        return {"feedback_id": feedback_id, "case_name": case_name, "expected_terms": terms}

    def list_custom_eval_cases(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM custom_eval_cases ORDER BY id ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["expected_terms"] = json.loads(d.pop("expected_terms_json"))
            d["forbidden_terms"] = json.loads(d.pop("forbidden_terms_json"))
            d["expected_products"] = json.loads(d.pop("expected_products_json"))
            if d["expect_unanswerable"] is not None:
                d["expect_unanswerable"] = bool(d["expect_unanswerable"])
            out.append(d)
        return out

    def get_summary_metrics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_traces,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(failover_triggered), 0) AS total_failovers,
                    COALESCE(SUM(guardrail_passed), 0) AS guardrail_passes,
                    COALESCE(SUM(is_unanswerable), 0) AS abstentions
                FROM traces
                """
            ).fetchone()
            fb_open = conn.execute("SELECT COUNT(*) FROM feedback_reports WHERE status = 'open'").fetchone()[0]
            custom_cnt = conn.execute("SELECT COUNT(*) FROM custom_eval_cases").fetchone()[0]
        total = int(row["total_traces"])
        return {
            "total_traces": total,
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "total_failovers": int(row["total_failovers"]),
            "guardrail_pass_rate": round(int(row["guardrail_passes"]) / total, 4) if total else 1.0,
            "abstention_count": int(row["abstentions"]),
            "open_feedback_count": int(fb_open),
            "promoted_eval_count": int(custom_cnt),
        }
