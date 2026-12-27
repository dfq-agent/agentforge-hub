# AgentForge-Hub · 企业级 Multi-Agent 工作流编排、自动化评测与系统集成平台

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#)
[![React 18 + TS](https://img.shields.io/badge/React_18-TypeScript_Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](#)
[![ECharts](https://img.shields.io/badge/Apache_ECharts-Eval_Dashboard-AA344D?style=for-the-badge)](#)
[![Pytest](https://img.shields.io/badge/Pytest-20%2F20_Passing-0F766E?style=for-the-badge)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](./LICENSE)

> 面向研发效能、自动化测试平台与企业业务数字化场景打造的轻量级 **Multi-Agent 工作流编排 + Hybrid RAG 知识检索 + 自动化回归评测 + 飞书合规集成平台**。支持 Coze / Dify 风格声明式 YAML 工作流、Python SDK 幂等调用、React + ECharts 可视化看板与零外部依赖本地复现 Benchmark。

---

## 核心架构

```mermaid
flowchart LR
    SDK["Python SDK (AgentForgeClient)\n幂等键 / 指数退避重试 / 回调"] --> API["FastAPI REST Gateway"]
    UI["React + TypeScript + ECharts\n工作流运行台 / 评测看板 / 审计日志"] --> API

    API --> DSL["YAML Workflow DSL\nKahn 拓扑排序 + 环路检测"]
    DSL --> ORCH["Multi-Agent DAG Orchestrator\n步骤熔断 / 重试恢复 / Trace 追踪"]

    ORCH --> GUARD["Compliance & PII Guardrail\n提示注入拦截 + 敏感字段脱敏"]
    ORCH --> RAG["Hybrid RAG Engine\nBM25 + Vector Cosine + RRF(k=60)"]
    ORCH --> PIPE["Data & Eval Pipelines\nCase 自动聚类周报 / A/B 回归门禁"]
    ORCH --> FEISHU["Feishu Bot Webhook Connector\nHMAC-SHA256 验签 + 脱敏卡片"]

    API --> CACHE["Pluggable CacheStore\nRedis Adapter / Thread-Safe LRU+TTL"]
    ORCH --> DB["SQLite WAL Store\nRuns / Evals / Audit Logs"]
```

---

## 核心工程能力

1. **Coze / Dify 兼容声明式 YAML 工作流与 DAG 编排器**（[dsl.py](./backend/agentforge/engine/dsl.py)、[orchestrator.py](./backend/agentforge/engine/orchestrator.py)）
   - 内置 `apa_case_triage.yaml`（研发/APA 问题聚类与周报）、`finance_feishu_sync.yaml`（财务报销脱敏与飞书审批聚合）、`otp_regression_gate.yaml`（测试平台回归门禁）三套真实业务工作流；
   - 加载期通过 Kahn 拓扑排序严格拦截环路配置；运行期内置 `idempotency_key` 幂等回放、节点级指数退避重试、硬上限 `max_steps` 死循环熔断与全节点 Trace 落盘。
2. **中英混合 Hybrid RAG 与引文忠实度核验**（[rag.py](./backend/agentforge/engine/rag.py)）
   - 联合 Okapi BM25（CJK unigram/bigram + 英文词法）与 IDF 加权稠密哈希向量余弦相似度，经 `RRF(k=60)` 倒数排名融合；内置引文编号与证据词重合度校验，阻断虚假引用幻觉。
3. **研发/APA 问题自动聚类与测试回归门禁管道**（[case_cluster.py](./backend/agentforge/pipelines/case_cluster.py)、[eval_runner.py](./backend/agentforge/pipelines/eval_runner.py)）
   - 基于 TF-IDF 余弦相似度自动聚类多源工单日志、独立隔离未见过边缘噪声 Case 并一键输出 Markdown 周报；
   - 测试平台回归引擎支持控制变量 A/B 双版本对比（拆解 `Gain` 修复集与 `Regression` 退化集，任何退化自动触发发布门禁阻断）与 P50/P95/P99 尾延迟统计。
4. **飞书合规集成网关与 PII 脱敏审计**（[feishu.py](./backend/agentforge/connectors/feishu.py)、[pii_guard.py](./backend/agentforge/connectors/pii_guard.py)）
   - 外发飞书交互卡片前自动执行手机号、身份证、银行卡、邮箱与 API 密钥脱敏，支持官方 `HMAC-SHA256` 验签；拦截中英文提示注入与高危 SQL 越权指令，所有拦截与脱敏记录写入 `audit_logs` 不可篡改审计表。
5. **可插拔 Redis/TTL 缓存 + Python SDK + React/ECharts 控制台**（[cache.py](./backend/agentforge/storage/cache.py)、[client.py](./backend/agentforge/sdk/client.py)、[frontend/](./frontend)）
   - 配置 `REDIS_URL` 时无缝切换真实 Redis 缓存，本地/CI 零依赖自动回退线程安全 LRU+TTL 缓存；前端采用 React 18 + TypeScript + Vite + Apache ECharts 呈现版本通过率与 P95 延迟对照图。

---

## 本地可复现压测与评测数据（Benchmark）

所有指标均由 `python benchmarks/run_benchmarks.py` 在本地实测生成（完整报告见 [BENCHMARK_REPORT.md](./benchmarks/BENCHMARK_REPORT.md)）：

| 评测维度 | 评测集与场景 | 实测结果 |
| :--- | :--- | :--- |
| **Hybrid RAG 检索效果** | 420 份多领域文档切片、60 条中英混合查询 | 纯向量 Recall@1 **96.7%**（MRR 0.975）→ **Hybrid RRF 提升至 100.0%**（MRR 1.000，P95 **3.16ms**） |
| **FastAPI + 缓存延迟优化** | 420 切片知识库，60 次冷检索 vs 缓存命中 | 冷检索 P50/P95 **5.28ms / 7.96ms** → 缓存命中 **0.86ms / 1.46ms**（**P95 延迟降低 81.7%**） |
| **问题自动聚类与周报生成** | 240 条日志（230 领域 Case + 10 边缘噪声） | 已知领域归类准确率 **100%**、边缘噪声隔离率 **100%**、聚类+周报端到端仅 **30.2ms** |
| **安全护栏与编排韧性** | 25 条注入攻击 + 25 条财务 PII + 30 次故障注入 | 注入拦截 **100%**（误杀 **0%**）、PII 全脱敏 **100%**、故障重试恢复 **100%**、死循环熔断 **100%** |
| **自动化测试覆盖** | `pytest`（后端 API/DSL/RAG/SDK/存储/安全）+ 前端 `tsc & vite build` | **20/20** 用例全通过（1.84s），前端 TypeScript 严格校验 + 生产构建 0 报错 |

---

## 快速启动与复现

```bash
# 1. 安装 Python 依赖
pip install -r requirements.txt

# 2. 运行全部 20 项自动化测试
pytest

# 3. 复现全部压测与评测 Benchmark（自动刷新 benchmarks/BENCHMARK_REPORT.md）
python benchmarks/run_benchmarks.py

# 4. 启动 FastAPI 后端（http://127.0.0.1:8000/docs 查看 OpenAPI 文档）
PYTHONPATH=backend uvicorn agentforge.main:app --reload --port 8000

# 5. 启动 React + ECharts 可视化控制台（可选）
cd frontend && npm install && npm run dev

# 6. Docker Compose 一键编排（FastAPI + Redis 7）
docker compose up --build
```

### Python SDK 调用示例

```python
from agentforge.sdk import AgentForgeClient

with AgentForgeClient(base_url="http://127.0.0.1:8000") as client:
    result = client.run_workflow(
        "apa_case_triage",
        {
            "query": "地库反光导致车位线漏检怎么回流",
            "cases": [
                {"case_id": "APA-01", "title": "地库反光车位线漏检", "description": "视觉角点漂移", "severity": "P1"}
            ],
        },
        idempotency_key="apa-weekly-2026w52",
        on_step=lambda step: print(step["node_id"], step["status"], f"{step['latency_ms']}ms"),
    )
    print(result["output"]["node_outputs"]["cluster"]["weekly_report_markdown"])
```
