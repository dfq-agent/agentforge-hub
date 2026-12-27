from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .connectors.feishu import FeishuConnector
from .connectors.pii_guard import inspect_and_sanitize
from .engine.dsl import WorkflowSpec, load_workflow_yaml
from .engine.orchestrator import WorkflowOrchestrator
from .engine.rag import HybridRAGEngine, KnowledgeDoc
from .pipelines.case_cluster import IssueRecord, cluster_issues_and_build_report
from .pipelines.eval_runner import compare_eval_versions, run_regression_eval
from .storage.cache import CacheStore
from .storage.database import Database


DEFAULT_KNOWLEDGE_DOCS: List[KnowledgeDoc] = [
    KnowledgeDoc(
        doc_id="DOC-APA-01",
        title="APA 自动泊车窄车位与斜车位揉库轨迹验收标准",
        domain="apa",
        content="针对垂直窄车位与斜向车位场景，APA 泊入成功率应不低于 96%，单次揉库次数不超过 3 次，车侧安全裕度保持 18cm 以上，出现立柱遮挡时需触发视觉与超声波融合兜底重规划。",
    ),
    KnowledgeDoc(
        doc_id="DOC-APA-02",
        title="地库暗光反光车位线漏检问题归因与标注规范",
        domain="apa",
        content="地下车库环氧地坪强反光或水渍导致车位角点检测漂移时，需同步回流环视四路图像、IMU 里程计与时间戳日志，按 P1 优先级归类至车位线感知漏检簇并入离线回归集。",
    ),
    KnowledgeDoc(
        doc_id="DOC-FIN-01",
        title="财务费用报销与发票合规核验规则（飞书审批流）",
        domain="finance",
        content="员工差旅与采购报销单接入飞书多维表格后，须自动校验发票税号、抬头与金额一致性，单笔超 5000 元自动路由财务总监审批，并在外发飞书卡片前对银行卡号、手机号、身份证号执行 PII 脱敏。",
    ),
    KnowledgeDoc(
        doc_id="DOC-FIN-02",
        title="跨系统财务对账脚本与数据安全红线",
        domain="finance",
        content="财务 Agent 对接 ERP 数据库与代码库时仅授予只读 SQL 视图权限，禁止执行 DROP/UPDATE 写操作，所有异常流水自动写入审计日志表并生成日度核对差异报表。",
    ),
    KnowledgeDoc(
        doc_id="DOC-ENG-01",
        title="OTF-OTP 自动化测试平台回归门禁与接口规范",
        domain="testing",
        content="测试平台每次 PR 合入前必须执行 pytest 核心回归集，收集接口 P50/P95/P99 延迟与通过率，若相较基线版本出现任何 Regression Case 退化则门禁阻断发布。",
    ),
    KnowledgeDoc(
        doc_id="DOC-ENG-02",
        title="BotForge 多智能体 SDK 幂等重试与死循环熔断设计",
        domain="agent",
        content="BotForge 智能助手平台对外暴露 Python SDK，所有异步任务必须携带 idempotency_key 防止超时重放产生重复副作用；Agent 工具调用超过 max_steps 步数上限或连续报错时触发熔断降级。",
    ),
]


class WorkflowRunRequest(BaseModel):
    input: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = None
    actor: str = "api_user"


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid")
    domain: str = ""


class CaseItemIn(BaseModel):
    case_id: str
    title: str
    description: str
    severity: str = "P2"
    module: str = "general"


class ClusterRequest(BaseModel):
    cases: List[CaseItemIn] = Field(..., min_length=1)


class GuardInspectRequest(BaseModel):
    text: str


class FeishuPreviewRequest(BaseModel):
    title: str
    markdown_body: str
    tag_color: str = "blue"


def create_app(
    settings: Optional[Settings] = None,
    *,
    db_path: Optional[str] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(title=cfg.app_name, version=cfg.version)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    db = Database(db_path if db_path is not None else cfg.db_path)
    cache = CacheStore(redis_url=cfg.redis_url, default_ttl=cfg.cache_ttl_seconds)
    rag = HybridRAGEngine()
    rag.index_documents(DEFAULT_KNOWLEDGE_DOCS)
    feishu = FeishuConnector(
        webhook_url=cfg.feishu_webhook_url,
        secret=cfg.feishu_webhook_secret,
    )
    orchestrator = WorkflowOrchestrator(db=db, cache=cache, rag=rag, feishu=feishu)

    workflows: Dict[str, WorkflowSpec] = {}
    wf_dir = Path(__file__).resolve().parents[2] / "workflows"
    if wf_dir.exists():
        for yaml_file in sorted(wf_dir.glob("*.yaml")):
            spec = load_workflow_yaml(yaml_file)
            workflows[spec.name] = spec

    app.state.db = db
    app.state.cache = cache
    app.state.rag = rag
    app.state.feishu = feishu
    app.state.orchestrator = orchestrator
    app.state.workflows = workflows

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "app": cfg.app_name,
            "version": cfg.version,
            "workflows_loaded": len(workflows),
            "knowledge_docs": len(rag.docs),
            "cache": cache.stats(),
        }

    @app.get("/api/workflows")
    def list_workflows() -> Dict[str, Any]:
        return {
            "workflows": [
                {
                    "name": wf.name,
                    "version": wf.version,
                    "domain": wf.domain,
                    "description": wf.description,
                    "node_count": len(wf.nodes),
                    "nodes": [n.model_dump() for n in wf.topological_order()],
                }
                for wf in workflows.values()
            ]
        }

    @app.post("/api/workflows/{workflow_name}/run")
    def run_workflow(workflow_name: str, req: WorkflowRunRequest) -> Dict[str, Any]:
        spec = workflows.get(workflow_name)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Workflow '{workflow_name}' not found")
        return orchestrator.run_workflow(
            spec,
            req.input,
            idempotency_key=req.idempotency_key,
            actor=req.actor,
        )

    @app.get("/api/runs")
    def list_runs(limit: int = 20) -> Dict[str, Any]:
        return {"runs": db.list_workflow_runs(limit=min(max(limit, 1), 100))}

    @app.post("/api/rag/search")
    def search_rag(req: RagSearchRequest) -> Dict[str, Any]:
        cache_key = f"api_rag:{req.mode}:{req.domain}:{req.top_k}:{req.query}"
        cached = cache.get(cache_key)
        if cached is not None:
            return {"cache_hit": True, "hits": cached}
        hits = rag.search(req.query, top_k=req.top_k, mode=req.mode, domain=req.domain)
        payload = [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "content": h.content,
                "domain": h.domain,
                "score": h.score,
                "bm25_rank": h.bm25_rank,
                "vector_rank": h.vector_rank,
            }
            for h in hits
        ]
        cache.set(cache_key, payload)
        return {"cache_hit": False, "hits": payload}

    @app.post("/api/cases/cluster")
    def cluster_cases(req: ClusterRequest) -> Dict[str, Any]:
        records = [
            IssueRecord(
                case_id=c.case_id,
                title=c.title,
                description=c.description,
                severity=c.severity,
                module=c.module,
            )
            for c in req.cases
        ]
        return cluster_issues_and_build_report(records)

    @app.post("/api/guard/inspect")
    def inspect_guard(req: GuardInspectRequest) -> Dict[str, Any]:
        res = inspect_and_sanitize(req.text)
        db.append_audit_log(
            event_type="guard_api_inspect",
            actor="api_user",
            target="pii_guard",
            pii_redacted_count=res.total_redacted,
            blocked=res.injection_detected,
            payload_summary=res.sanitized_text[:200],
        )
        return {
            "sanitized_text": res.sanitized_text,
            "pii_counts": res.pii_counts,
            "total_redacted": res.total_redacted,
            "injection_detected": res.injection_detected,
            "injection_reasons": res.injection_reasons,
        }

    @app.post("/api/connectors/feishu/preview")
    def feishu_preview(req: FeishuPreviewRequest) -> Dict[str, Any]:
        return feishu.send_card(
            title=req.title,
            markdown_body=req.markdown_body,
            tag_color=req.tag_color,
            dry_run=True,
        )

    @app.post("/api/evals/demo-run")
    def run_demo_eval() -> Dict[str, Any]:
        eval_cases = [
            {"case_id": "RAG-01", "category": "apa", "query": "窄车位揉库次数与安全裕度标准", "expected": "DOC-APA-01"},
            {"case_id": "RAG-02", "category": "apa", "query": "地库环氧地坪反光车位线漏检怎么回流", "expected": "DOC-APA-02"},
            {"case_id": "RAG-03", "category": "finance", "query": "超5000元报销飞书审批与脱敏规则", "expected": "DOC-FIN-01"},
            {"case_id": "RAG-04", "category": "finance", "query": "财务Agent查ERP数据库只读权限红线", "expected": "DOC-FIN-02"},
            {"case_id": "RAG-05", "category": "testing", "query": "OTF-OTP测试平台回归门禁阻断规则", "expected": "DOC-ENG-01"},
            {"case_id": "RAG-06", "category": "agent", "query": "BotForge Python SDK幂等与死循环熔断", "expected": "DOC-ENG-02"},
        ]
        v1 = run_regression_eval(
            suite_name="core_rag_regression",
            version_tag="v1-vector-only",
            cases=eval_cases,
            evaluator=lambda c: {
                "passed": any(
                    h.doc_id == c["expected"] for h in rag.search(c["query"], top_k=1, mode="vector")
                )
            },
        )
        v2 = run_regression_eval(
            suite_name="core_rag_regression",
            version_tag="v2-hybrid-rrf",
            cases=eval_cases,
            evaluator=lambda c: {
                "passed": any(
                    h.doc_id == c["expected"] for h in rag.search(c["query"], top_k=1, mode="hybrid")
                )
            },
        )
        db.save_eval_run(
            eval_id=v1["eval_id"],
            suite_name=v1["suite_name"],
            version_tag=v1["version_tag"],
            total_cases=v1["total_cases"],
            passed_cases=v1["passed_cases"],
            pass_rate=v1["pass_rate"],
            p50_ms=v1["p50_ms"],
            p95_ms=v1["p95_ms"],
            details=v1["details"],
        )
        db.save_eval_run(
            eval_id=v2["eval_id"],
            suite_name=v2["suite_name"],
            version_tag=v2["version_tag"],
            total_cases=v2["total_cases"],
            passed_cases=v2["passed_cases"],
            pass_rate=v2["pass_rate"],
            p50_ms=v2["p50_ms"],
            p95_ms=v2["p95_ms"],
            details=v2["details"],
        )
        diff = compare_eval_versions(v1, v2)
        return {"baseline": v1, "candidate": v2, "comparison": diff}

    @app.get("/api/metrics/dashboard")
    def dashboard_metrics() -> Dict[str, Any]:
        runs = db.list_workflow_runs(limit=50)
        evals = db.list_eval_runs(limit=20)
        audits = db.list_audit_logs(limit=30)
        return {
            "summary": {
                "workflows_count": len(workflows),
                "total_runs": len(runs),
                "succeeded_runs": sum(1 for r in runs if r["status"] == "succeeded"),
                "blocked_runs": sum(1 for r in runs if r["status"] == "blocked_by_guardrail"),
                "audit_events": len(audits),
                "cache": cache.stats(),
            },
            "recent_runs": runs[:10],
            "recent_evals": evals[:10],
            "recent_audits": audits[:15],
        }

    return app


app = create_app()
