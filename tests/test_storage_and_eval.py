from __future__ import annotations

import time
from pathlib import Path

from agentforge.pipelines.eval_runner import compare_eval_versions, run_regression_eval
from agentforge.storage.cache import CacheStore
from agentforge.storage.database import Database


def test_cache_lru_eviction_and_prefix_invalidation() -> None:
    cache = CacheStore(max_size=2, default_ttl=60)
    cache.set("rag:a", {"v": 1})
    cache.set("rag:b", {"v": 2})
    assert cache.get("rag:a") == {"v": 1}  # touches 'rag:a' so 'rag:b' becomes LRU
    cache.set("rag:c", {"v": 3})
    assert cache.get("rag:b") is None
    assert cache.get("rag:a") == {"v": 1}
    assert cache.get("rag:c") == {"v": 3}

    removed = cache.invalidate_prefix("rag:")
    assert removed == 2
    assert cache.stats()["hits"] >= 3


def test_cache_ttl_expiration() -> None:
    cache = CacheStore(default_ttl=1)
    cache.set("ephemeral", {"ok": True}, ttl=1)
    assert cache.get("ephemeral") == {"ok": True}
    time.sleep(1.05)
    assert cache.get("ephemeral") is None


def test_sqlite_wal_persistence_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    db1 = Database(str(db_file))
    db1.save_workflow_run(
        run_id="run-persist-1",
        workflow_name="apa_case_triage",
        status="succeeded",
        input_data={"query": "test"},
        output_data={"final_status": "succeeded"},
        trace=[{"node_id": "guard", "status": "succeeded"}],
        duration_ms=4.2,
        idempotency_key="idem-persist",
    )
    db1.append_audit_log(
        event_type="pii_guard",
        actor="tester",
        target="apa_case_triage",
        pii_redacted_count=2,
        blocked=False,
        payload_summary="masked ok",
    )
    db1.close()

    db2 = Database(str(db_file))
    replayed = db2.get_run_by_idempotency("idem-persist")
    assert replayed is not None
    assert replayed["run_id"] == "run-persist-1"
    audits = db2.list_audit_logs(limit=5)
    assert len(audits) == 1 and audits[0]["pii_redacted_count"] == 2
    db2.close()


def test_eval_gate_blocks_when_regression_occurs() -> None:
    cases = [
        {"case_id": "R1", "v1": True, "v2": False},
        {"case_id": "R2", "v1": False, "v2": True},
    ]
    v1 = run_regression_eval(
        suite_name="gate_test",
        version_tag="v1",
        cases=cases,
        evaluator=lambda c: {"passed": c["v1"]},
    )
    v2 = run_regression_eval(
        suite_name="gate_test",
        version_tag="v2",
        cases=cases,
        evaluator=lambda c: {"passed": c["v2"]},
    )
    diff = compare_eval_versions(v1, v2)
    assert diff["gained_cases"] == ["R2"]
    assert diff["regressed_cases"] == ["R1"]
    assert diff["release_gate_passed"] is False


def test_cache_graceful_fallback_on_unreachable_redis() -> None:
    cache = CacheStore(redis_url="redis://127.0.0.1:6399/0", default_ttl=60)
    assert cache.backend_name.startswith("memory_lru_ttl")
    cache.set("k", {"ok": 1})
    assert cache.get("k") == {"ok": 1}


def test_eval_run_persists_to_database() -> None:
    db = Database(":memory:")
    saved = db.save_eval_run(
        eval_id="eval-unit-1",
        suite_name="core",
        version_tag="v2",
        total_cases=10,
        passed_cases=10,
        pass_rate=1.0,
        p50_ms=1.1,
        p95_ms=2.3,
        details=[{"case_id": "C1", "passed": True}],
    )
    assert saved["pass_rate"] == 1.0
    listed = db.list_eval_runs(limit=5)
    assert len(listed) == 1 and listed[0]["eval_id"] == "eval-unit-1"


def test_empty_cluster_report_handles_gracefully() -> None:
    from agentforge.pipelines.case_cluster import cluster_issues_and_build_report

    rep = cluster_issues_and_build_report([])
    assert rep["total_cases"] == 0
    assert rep["clusters"] == []
