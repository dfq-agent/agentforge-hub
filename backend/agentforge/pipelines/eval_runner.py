from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Sequence

import numpy as np


def run_regression_eval(
    *,
    suite_name: str,
    version_tag: str,
    cases: Sequence[Dict[str, Any]],
    evaluator: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute deterministic regression test cases and compute pass rate + P50/P95/P99 latency."""
    details: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    passed = 0

    for case in cases:
        t0 = time.perf_counter()
        result = evaluator(case)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        ok = bool(result.get("passed", False))
        if ok:
            passed += 1
        details.append(
            {
                "case_id": case.get("case_id", ""),
                "category": case.get("category", "general"),
                "passed": ok,
                "latency_ms": round(elapsed_ms, 3),
                "reason": result.get("reason", ""),
            }
        )

    total = len(cases)
    arr = np.array(latencies_ms or [0.0], dtype=np.float64)
    return {
        "eval_id": f"eval-{uuid.uuid4().hex[:10]}",
        "suite_name": suite_name,
        "version_tag": version_tag,
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round((passed / total) if total else 0.0, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "details": details,
    }


def compare_eval_versions(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Produce Gain vs Regression diff between two evaluation runs on identical case IDs."""
    base_map = {d["case_id"]: d["passed"] for d in baseline.get("details", [])}
    cand_map = {d["case_id"]: d["passed"] for d in candidate.get("details", [])}

    gained = [cid for cid, ok in cand_map.items() if ok and not base_map.get(cid, False)]
    regressed = [cid for cid, ok in cand_map.items() if (not ok) and base_map.get(cid, False)]

    delta = round(candidate.get("pass_rate", 0.0) - baseline.get("pass_rate", 0.0), 4)
    gate_passed = (len(regressed) == 0) and (delta >= 0.0)
    return {
        "baseline_version": baseline.get("version_tag"),
        "candidate_version": candidate.get("version_tag"),
        "pass_rate_delta": delta,
        "gained_cases": gained,
        "regressed_cases": regressed,
        "release_gate_passed": gate_passed,
    }
