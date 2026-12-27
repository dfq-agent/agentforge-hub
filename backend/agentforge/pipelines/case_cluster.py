from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..engine.rag import tokenize_cjk_en


@dataclass
class IssueRecord:
    case_id: str
    title: str
    description: str
    severity: str = "P2"
    module: str = "general"
    ground_truth_cluster: str = ""


# Canonical seed prototypes so clustering yields deterministic human-readable labels for APA/R&D/Finance ops
_DEFAULT_TOPICS: List[Tuple[str, List[str]]] = [
    ("车位线遮挡与感知漏检", ["车位线", "遮挡", "反光", "地库", "暗光", "视觉", "感知", "漏检", "柱子", "立柱"]),
    ("窄车位与斜车位轨迹规划", ["窄车位", "斜车位", "泊入", "轨迹", "规划", "揉库", "碰撞", "剐蹭", "转向", "apa"]),
    ("测试平台与接口回归异常", ["接口", "超时", "500", "回归", "pytest", "fastapi", "看板", "测试平台", "延迟", "redis"]),
    ("财务单据核对与飞书审批流", ["报销", "发票", "单据", "对账", "飞书", "审批", "税号", "台账", "财务", "付款"]),
    ("Agent工具调用与知识库幻觉", ["agent", "工具调用", "json", "schema", "rag", "幻觉", "召回", "prompt", "上下文", "死循环"]),
]


def cluster_issues_and_build_report(
    records: Sequence[IssueRecord],
    *,
    similarity_threshold: float = 0.22,
) -> Dict[str, Any]:
    """
    Cluster engineering / APA / ops issue logs using TF-IDF cosine similarity + canonical topic matching,
    then synthesize structured statistics and a ready-to-share Markdown weekly summary report.
    """
    if not records:
        return {
            "total_cases": 0,
            "clusters": [],
            "severity_breakdown": {},
            "module_breakdown": {},
            "weekly_report_markdown": "# 本周问题聚类与周报汇总\n\n暂无新增问题记录。",
        }

    # 1. Build vocabulary & IDF over input records + topic seeds
    doc_tokens = [tokenize_cjk_en(f"{r.title} {r.description}") for r in records]
    seed_tokens = [tokenize_cjk_en(" ".join(kws)) for _, kws in _DEFAULT_TOPICS]

    vocab: Dict[str, int] = {}
    df: Counter = Counter()
    for toks in doc_tokens + seed_tokens:
        unique = set(toks)
        for t in unique:
            if t not in vocab:
                vocab[t] = len(vocab)
            df[t] += 1

    n_docs = len(doc_tokens) + len(seed_tokens)

    def to_tfidf_vec(toks: List[str]) -> np.ndarray:
        vec = np.zeros(len(vocab), dtype=np.float32)
        tf = Counter(toks)
        for t, c in tf.items():
            idx = vocab.get(t)
            if idx is not None:
                idf = np.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0
                weight = (1.0 + np.log(c)) * idf * (1.35 if len(t) >= 2 else 1.0)
                vec[idx] = weight
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-9 else vec

    record_vecs = [to_tfidf_vec(t) for t in doc_tokens]
    seed_vecs = [to_tfidf_vec(t) for t in seed_tokens]

    # 2. Assign each record to highest-similarity canonical topic or form dynamic cosine cluster
    grouped: Dict[str, List[IssueRecord]] = defaultdict(list)
    dynamic_centroids: List[Tuple[str, np.ndarray]] = []

    for rec, rvec in zip(records, record_vecs):
        best_topic = ""
        best_sim = -1.0
        for (topic_name, _), svec in zip(_DEFAULT_TOPICS, seed_vecs):
            sim = float(np.dot(rvec, svec))
            if sim > best_sim:
                best_sim = sim
                best_topic = topic_name

        if best_sim >= similarity_threshold:
            grouped[best_topic].append(rec)
            continue

        # Fallback: dynamic cosine clustering for unseen issue patterns
        matched_dyn = ""
        best_dyn_sim = -1.0
        for label, cvec in dynamic_centroids:
            sim = float(np.dot(rvec, cvec))
            if sim > best_dyn_sim:
                best_dyn_sim = sim
                matched_dyn = label
        if best_dyn_sim >= 0.35 and matched_dyn:
            grouped[matched_dyn].append(rec)
        else:
            new_label = f"其他聚类-{len(dynamic_centroids) + 1}（{rec.title[:12]}）"
            dynamic_centroids.append((new_label, rvec))
            grouped[new_label].append(rec)

    # 3. Aggregate stats & generate weekly report
    severity_counts = Counter(r.severity for r in records)
    module_counts = Counter(r.module for r in records)
    clusters_out: List[Dict[str, Any]] = []

    for label, items in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
        p0_p1 = sum(1 for it in items if it.severity in {"P0", "P1"})
        clusters_out.append(
            {
                "cluster_name": label,
                "count": len(items),
                "ratio": round(len(items) / len(records), 4),
                "high_priority_count": p0_p1,
                "sample_case_ids": [it.case_id for it in items[:5]],
                "sample_titles": [it.title for it in items[:3]],
            }
        )

    lines = [
        "# 本周问题自动聚类与数据汇总周报",
        "",
        f"- **总问题数**：{len(records)} 条 ｜ **自动归类簇数**：{len(clusters_out)} 类",
        f"- **严重度分布**：" + " / ".join(f"{k}: {v}" for k, v in sorted(severity_counts.items())),
        "",
        "| 排名 | 问题聚类主题 | 数量 | 占比 | P0/P1 高优数 | 代表 Case |",
        "| :---: | :--- | :---: | :---: | :---: | :--- |",
    ]
    for rank, cl in enumerate(clusters_out, start=1):
        lines.append(
            f"| {rank} | {cl['cluster_name']} | {cl['count']} | {cl['ratio']*100:.1f}% | {cl['high_priority_count']} | {cl['sample_titles'][0]} |"
        )
    lines.extend(
        [
            "",
            "### 本周行动建议（自动生成）",
            f"1. 优先收敛 Top-1 高频聚类「{clusters_out[0]['cluster_name']}」（占比 {clusters_out[0]['ratio']*100:.1f}%，含 {clusters_out[0]['high_priority_count']} 条 P0/P1）。",
            "2. 已自动保留每类代表 Case ID 供回归测试集与复测台账追踪闭环。",
        ]
    )

    return {
        "total_cases": len(records),
        "clusters": clusters_out,
        "severity_breakdown": dict(severity_counts),
        "module_breakdown": dict(module_counts),
        "weekly_report_markdown": "\n".join(lines),
    }
