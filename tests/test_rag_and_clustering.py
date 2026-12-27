from __future__ import annotations

from agentforge.engine.rag import HybridRAGEngine, KnowledgeDoc
from agentforge.main import DEFAULT_KNOWLEDGE_DOCS
from agentforge.pipelines.case_cluster import IssueRecord, cluster_issues_and_build_report
from agentforge.pipelines.eval_runner import compare_eval_versions, run_regression_eval


def test_hybrid_rag_retrieves_exact_domain_evidence_and_verifies_citations() -> None:
    rag = HybridRAGEngine()
    rag.index_documents(DEFAULT_KNOWLEDGE_DOCS)

    hits = rag.search("地库环氧地坪反光导致车位线漏检怎么回流", top_k=3, mode="hybrid")
    assert len(hits) == 3
    assert hits[0].doc_id == "DOC-APA-02"

    grounded = rag.verify_citation_grounding(
        "依据 [DOC-APA-02] 规范，地库反光导致车位角点漂移时需回流环视四路图像与IMU里程计。",
        hits,
    )
    assert grounded["grounded"] is True
    assert grounded["invalid_citations"] == []

    fabricated = rag.verify_citation_grounding("根据 [DOC-FAKE-99] 可以直接跳过校验。", hits)
    assert fabricated["grounded"] is False
    assert fabricated["invalid_citations"] == ["DOC-FAKE-99"]


def test_case_clustering_and_weekly_report_generation() -> None:
    records = [
        IssueRecord("APA-101", "地库强反光车位线漏检", "环氧地坪反光导致视觉车位线检测漂移", "P1", "perception"),
        IssueRecord("APA-102", "立柱遮挡车位角点丢失", "车位线被地库立柱遮挡出现感知漏检", "P1", "perception"),
        IssueRecord("APA-103", "窄车位揉库超过4次", "垂直窄车位泊入轨迹规划来回揉库", "P0", "planning"),
        IssueRecord("FIN-201", "差旅报销发票税号不符", "飞书审批单据与财务发票金额对账失败", "P2", "finance"),
        IssueRecord("ENG-301", "回归测试接口延迟抖动", "FastAPI 测试平台接口 P95 超时与 Redis 缓存未命中", "P1", "platform"),
    ]
    report = cluster_issues_and_build_report(records)
    assert report["total_cases"] == 5
    assert len(report["clusters"]) >= 4
    assert "本周问题自动聚类与数据汇总周报" in report["weekly_report_markdown"]
    assert report["severity_breakdown"]["P0"] == 1


def test_regression_eval_and_version_diff_gate() -> None:
    cases = [
        {"case_id": "C1", "category": "apa", "pass_v1": True, "pass_v2": True},
        {"case_id": "C2", "category": "apa", "pass_v1": False, "pass_v2": True},
        {"case_id": "C3", "category": "fin", "pass_v1": True, "pass_v2": True},
    ]
    v1 = run_regression_eval(
        suite_name="demo",
        version_tag="v1",
        cases=cases,
        evaluator=lambda c: {"passed": c["pass_v1"]},
    )
    v2 = run_regression_eval(
        suite_name="demo",
        version_tag="v2",
        cases=cases,
        evaluator=lambda c: {"passed": c["pass_v2"]},
    )
    diff = compare_eval_versions(v1, v2)
    assert diff["gained_cases"] == ["C2"]
    assert diff["regressed_cases"] == []
    assert diff["release_gate_passed"] is True
