from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from ..connectors.feishu import FeishuConnector
from ..connectors.pii_guard import inspect_and_sanitize
from ..pipelines.case_cluster import IssueRecord, cluster_issues_and_build_report
from ..storage.cache import CacheStore
from ..storage.database import Database
from .dsl import WorkflowNodeSpec, WorkflowSpec
from .rag import HybridRAGEngine


ToolCallable = Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]


class StepLimitExceededError(RuntimeError):
    """Raised when an agent workflow exceeds its hard maximum step budget (loop circuit-breaker)."""


class WorkflowOrchestrator:
    """
    Deterministic Multi-Agent DAG Execution Engine with:
      - Idempotency key replay (zero duplicate side effects)
      - Exponential backoff retries per node
      - Hard max-step loop circuit breaker
      - Full per-node trace recording (latency, retries, status, summary)
      - Built-in PII guardrail, Hybrid RAG, Case Clustering, SQL aggregation & Feishu delivery nodes
    """

    def __init__(
        self,
        *,
        db: Database,
        cache: CacheStore,
        rag: HybridRAGEngine,
        feishu: FeishuConnector,
    ) -> None:
        self.db = db
        self.cache = cache
        self.rag = rag
        self.feishu = feishu
        self._custom_tools: Dict[str, ToolCallable] = {}

    def register_tool(self, tool_name: str, fn: ToolCallable) -> None:
        self._custom_tools[tool_name] = fn

    def run_workflow(
        self,
        spec: WorkflowSpec,
        input_data: Dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        actor: str = "system",
    ) -> Dict[str, Any]:
        # 1. Idempotency replay check
        if idempotency_key:
            cached = self.db.get_run_by_idempotency(idempotency_key)
            if cached is not None:
                return {**cached, "replayed": True}

        t_start = time.perf_counter()
        ordered_nodes = spec.topological_order()
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        context: Dict[str, Any] = {"input": dict(input_data), "nodes": {}}
        trace: List[Dict[str, Any]] = []
        status = "succeeded"
        steps_executed = 0

        for node in ordered_nodes:
            steps_executed += 1
            if steps_executed > spec.max_steps:
                status = "circuit_broken"
                trace.append(
                    {
                        "node_id": node.id,
                        "kind": node.kind,
                        "status": "circuit_broken",
                        "retries": 0,
                        "latency_ms": 0.0,
                        "error": f"Exceeded max_steps={spec.max_steps} loop circuit breaker",
                    }
                )
                break

            node_t0 = time.perf_counter()
            attempt = 0
            last_err = ""
            node_output: Optional[Dict[str, Any]] = None

            while attempt <= node.max_retries:
                try:
                    node_output = self._execute_node(node, context, actor=actor, workflow_name=spec.name)
                    last_err = ""
                    break
                except Exception as exc:
                    last_err = str(exc)
                    attempt += 1
                    if attempt <= node.max_retries:
                        # Lightweight exponential backoff (capped for fast deterministic local execution)
                        time.sleep(min(0.01 * (2 ** (attempt - 1)), 0.05))

            node_ms = (time.perf_counter() - node_t0) * 1000.0
            if last_err:
                status = "failed"
                trace.append(
                    {
                        "node_id": node.id,
                        "kind": node.kind,
                        "status": "failed",
                        "retries": attempt - 1,
                        "latency_ms": round(node_ms, 3),
                        "error": last_err,
                    }
                )
                break

            context["nodes"][node.id] = node_output or {}
            trace.append(
                {
                    "node_id": node.id,
                    "kind": node.kind,
                    "status": "succeeded",
                    "retries": attempt,
                    "latency_ms": round(node_ms, 3),
                }
            )

            # Short-circuit safely if guardrail blocks a prompt-injection attack
            if node.kind == "pii_guard" and node_output and node_output.get("blocked"):
                status = "blocked_by_guardrail"
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        final_output = {
            "final_status": status,
            "node_outputs": context["nodes"],
        }
        saved = self.db.save_workflow_run(
            run_id=run_id,
            workflow_name=spec.name,
            status=status,
            input_data=input_data,
            output_data=final_output,
            trace=trace,
            duration_ms=total_ms,
            idempotency_key=idempotency_key,
        )
        return {**saved, "replayed": False}

    def _execute_node(
        self,
        node: WorkflowNodeSpec,
        context: Dict[str, Any],
        *,
        actor: str,
        workflow_name: str,
    ) -> Dict[str, Any]:
        inp = context["input"]

        if node.kind == "pii_guard":
            raw_text = str(inp.get("text") or inp.get("query") or "")
            guard = inspect_and_sanitize(raw_text)
            block_on_injection = bool(node.config.get("block_on_injection", True))
            blocked = block_on_injection and guard.injection_detected
            self.db.append_audit_log(
                event_type="pii_guard",
                actor=actor,
                target=workflow_name,
                pii_redacted_count=guard.total_redacted,
                blocked=blocked,
                payload_summary=guard.sanitized_text[:200],
            )
            return {
                "sanitized_text": guard.sanitized_text,
                "pii_counts": guard.pii_counts,
                "total_redacted": guard.total_redacted,
                "injection_detected": guard.injection_detected,
                "injection_reasons": guard.injection_reasons,
                "blocked": blocked,
            }

        if node.kind == "rag_lookup":
            guard_out = next(
                (v for v in context["nodes"].values() if "sanitized_text" in v),
                None,
            )
            query = (
                guard_out["sanitized_text"]
                if guard_out and guard_out.get("sanitized_text")
                else str(inp.get("query") or inp.get("text") or "")
            )
            top_k = int(node.config.get("top_k", 3))
            domain = str(node.config.get("domain") or inp.get("domain") or "")
            cache_key = f"rag:{domain}:{top_k}:{query}"
            cached_hits = self.cache.get(cache_key)
            if cached_hits is not None:
                return {"query": query, "cache_hit": True, "hits": cached_hits}

            hits = self.rag.search(query, top_k=top_k, mode="hybrid", domain=domain)
            serialized = [
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "content": h.content,
                    "domain": h.domain,
                    "score": h.score,
                }
                for h in hits
            ]
            self.cache.set(cache_key, serialized)
            return {"query": query, "cache_hit": False, "hits": serialized}

        if node.kind == "case_cluster":
            raw_cases = inp.get("cases") or []
            records = [
                IssueRecord(
                    case_id=str(c.get("case_id", f"CASE-{i+1}")),
                    title=str(c.get("title", "")),
                    description=str(c.get("description", "")),
                    severity=str(c.get("severity", "P2")),
                    module=str(c.get("module", "general")),
                )
                for i, c in enumerate(raw_cases)
            ]
            return cluster_issues_and_build_report(records)

        if node.kind == "prompt_transform":
            template = str(node.config.get("template", "Summary: {query}"))
            rag_out = next((v for v in context["nodes"].values() if "hits" in v), {})
            cluster_out = next((v for v in context["nodes"].values() if "clusters" in v), {})
            hits = rag_out.get("hits") or []
            citations = " ".join(f"[{h['doc_id']}] {h['title']}" for h in hits[:3])
            rendered = template.format(
                query=inp.get("query") or inp.get("text") or "",
                citations=citations or "无命中知识库依据",
                cluster_count=len(cluster_out.get("clusters") or []),
            )
            return {"rendered_prompt": rendered, "citation_count": len(hits[:3])}

        if node.kind == "sql_aggregate":
            rows = inp.get("rows") or []
            group_by = str(node.config.get("group_by", "department"))
            metric_field = str(node.config.get("sum_field", "amount"))
            totals: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for row in rows:
                key = str(row.get(group_by, "unknown"))
                val = float(row.get(metric_field, 0.0) or 0.0)
                totals[key] = round(totals.get(key, 0.0) + val, 2)
                counts[key] = counts.get(key, 0) + 1
            return {
                "group_by": group_by,
                "sum_field": metric_field,
                "groups": [
                    {"group": k, "count": counts[k], "total": totals[k]}
                    for k in sorted(totals.keys())
                ],
                "grand_total": round(sum(totals.values()), 2),
            }

        if node.kind == "eval_gate":
            min_hits = int(node.config.get("min_hits", 1))
            rag_out = next((v for v in context["nodes"].values() if "hits" in v), None)
            hit_count = len(rag_out.get("hits", [])) if rag_out else 0
            passed = hit_count >= min_hits
            return {"gate_passed": passed, "hit_count": hit_count, "min_hits": min_hits}

        if node.kind == "feishu_notify":
            title = str(node.config.get("title", f"[{workflow_name}] 自动执行通知"))
            cluster_out = next((v for v in context["nodes"].values() if "weekly_report_markdown" in v), None)
            prompt_out = next((v for v in context["nodes"].values() if "rendered_prompt" in v), None)
            body = (
                cluster_out["weekly_report_markdown"]
                if cluster_out
                else (prompt_out["rendered_prompt"] if prompt_out else str(inp.get("text", "Workflow completed")))
            )
            res = self.feishu.send_card(title=title, markdown_body=body, dry_run=True)
            self.db.append_audit_log(
                event_type="feishu_notify",
                actor=actor,
                target=title,
                pii_redacted_count=int(res.get("pii_redacted_count", 0)),
                blocked=False,
                payload_summary=f"mode={res.get('mode')}",
            )
            return res

        if node.kind == "custom_tool":
            tool_name = str(node.config.get("tool_name", ""))
            if tool_name not in self._custom_tools:
                raise KeyError(f"Unregistered custom tool: '{tool_name}'")
            return self._custom_tools[tool_name](node.config, context)

        raise ValueError(f"Unsupported node kind: {node.kind}")
