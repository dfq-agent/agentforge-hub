from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thread-safe SQLite store (WAL mode) for workflow runs, eval metrics, cases, and audit logs."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    workflow_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_workflow ON workflow_runs(workflow_name, created_at DESC);

                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id TEXT PRIMARY KEY,
                    suite_name TEXT NOT NULL,
                    version_tag TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    passed_cases INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    p50_ms REAL NOT NULL,
                    p95_ms REAL NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_eval_suite ON eval_runs(suite_name, created_at DESC);

                CREATE TABLE IF NOT EXISTS issue_cases (
                    case_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    cluster_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    target TEXT NOT NULL,
                    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
                    blocked INTEGER NOT NULL DEFAULT 0,
                    payload_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_logs(created_at DESC);
                """
            )
            self._conn.commit()

    def get_run_by_idempotency(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM workflow_runs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return self._row_to_run(row) if row else None

    def save_workflow_run(
        self,
        *,
        run_id: str,
        workflow_name: str,
        status: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        trace: List[Dict[str, Any]],
        duration_ms: float,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        created_at = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO workflow_runs
                (run_id, idempotency_key, workflow_name, status, input_json, output_json, trace_json, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    idempotency_key,
                    workflow_name,
                    status,
                    json.dumps(input_data, ensure_ascii=False),
                    json.dumps(output_data, ensure_ascii=False),
                    json.dumps(trace, ensure_ascii=False),
                    round(duration_ms, 3),
                    created_at,
                ),
            )
            self._conn.commit()
        return {
            "run_id": run_id,
            "idempotency_key": idempotency_key,
            "workflow_name": workflow_name,
            "status": status,
            "input": input_data,
            "output": output_data,
            "trace": trace,
            "duration_ms": round(duration_ms, 3),
            "created_at": created_at,
        }

    def list_workflow_runs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM workflow_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(r) for r in rows]

    def save_eval_run(
        self,
        *,
        eval_id: str,
        suite_name: str,
        version_tag: str,
        total_cases: int,
        passed_cases: int,
        pass_rate: float,
        p50_ms: float,
        p95_ms: float,
        details: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        created_at = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs
                (eval_id, suite_name, version_tag, total_cases, passed_cases, pass_rate, p50_ms, p95_ms, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    suite_name,
                    version_tag,
                    total_cases,
                    passed_cases,
                    round(pass_rate, 4),
                    round(p50_ms, 3),
                    round(p95_ms, 3),
                    json.dumps(details, ensure_ascii=False),
                    created_at,
                ),
            )
            self._conn.commit()
        return {
            "eval_id": eval_id,
            "suite_name": suite_name,
            "version_tag": version_tag,
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "pass_rate": round(pass_rate, 4),
            "p50_ms": round(p50_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "details": details,
            "created_at": created_at,
        }

    def list_eval_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "eval_id": r["eval_id"],
                        "suite_name": r["suite_name"],
                        "version_tag": r["version_tag"],
                        "total_cases": r["total_cases"],
                        "passed_cases": r["passed_cases"],
                        "pass_rate": r["pass_rate"],
                        "p50_ms": r["p50_ms"],
                        "p95_ms": r["p95_ms"],
                        "details": json.loads(r["details_json"]),
                        "created_at": r["created_at"],
                    }
                )
            return out

    def append_audit_log(
        self,
        *,
        event_type: str,
        actor: str,
        target: str,
        pii_redacted_count: int = 0,
        blocked: bool = False,
        payload_summary: str = "",
    ) -> Dict[str, Any]:
        created_at = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO audit_logs
                (event_type, actor, target, pii_redacted_count, blocked, payload_summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    actor,
                    target,
                    pii_redacted_count,
                    1 if blocked else 0,
                    payload_summary[:400],
                    created_at,
                ),
            )
            self._conn.commit()
            row_id = cur.lastrowid
        return {
            "id": row_id,
            "event_type": event_type,
            "actor": actor,
            "target": target,
            "pii_redacted_count": pii_redacted_count,
            "blocked": blocked,
            "payload_summary": payload_summary[:400],
            "created_at": created_at,
        }

    def list_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "event_type": r["event_type"],
                    "actor": r["actor"],
                    "target": r["target"],
                    "pii_redacted_count": r["pii_redacted_count"],
                    "blocked": bool(r["blocked"]),
                    "payload_summary": r["payload_summary"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "idempotency_key": row["idempotency_key"],
            "workflow_name": row["workflow_name"],
            "status": row["status"],
            "input": json.loads(row["input_json"]),
            "output": json.loads(row["output_json"]),
            "trace": json.loads(row["trace_json"]),
            "duration_ms": row["duration_ms"],
            "created_at": row["created_at"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
