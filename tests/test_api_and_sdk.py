from __future__ import annotations

import asyncio
from typing import Any

import httpx

from agentforge.main import create_app
from agentforge.sdk.client import AgentForgeClient


class SyncASGITransport(httpx.BaseTransport):
    """Version-independent sync httpx transport wrapping FastAPI ASGI apps (compatible with httpx 0.28+)."""

    def __init__(self, app: Any) -> None:
        self._app = app

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self._app),
                base_url="http://testserver",
            ) as client:
                resp = await client.request(
                    method=request.method,
                    url=str(request.url.raw_path.decode("utf-8")),
                    content=request.content,
                    headers=dict(request.headers),
                )
                return httpx.Response(
                    status_code=resp.status_code,
                    content=resp.content,
                    headers=resp.headers,
                )

        return asyncio.run(_call())


def test_fastapi_endpoints_end_to_end() -> None:
    app = create_app(db_path=":memory:")
    with httpx.Client(base_url="http://testserver", transport=SyncASGITransport(app)) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["workflows_loaded"] == 3

        wfs = client.get("/api/workflows")
        assert wfs.status_code == 200
        names = {w["name"] for w in wfs.json()["workflows"]}
        assert {"apa_case_triage", "finance_feishu_sync", "otp_regression_gate"}.issubset(names)

        # Execute APA case triage workflow
        run_res = client.post(
            "/api/workflows/apa_case_triage/run",
            json={
                "idempotency_key": "e2e-apa-01",
                "input": {
                    "query": "地库反光车位线漏检怎么回流",
                    "cases": [
                        {
                            "case_id": "A1",
                            "title": "地库反光车位线漏检",
                            "description": "视觉感知漏检",
                            "severity": "P1",
                            "module": "apa",
                        },
                        {
                            "case_id": "A2",
                            "title": "窄车位揉库失败",
                            "description": "轨迹规划揉库超限",
                            "severity": "P0",
                            "module": "apa",
                        },
                    ],
                },
            },
        )
        assert run_res.status_code == 200
        body = run_res.json()
        assert body["status"] == "succeeded"
        assert "weekly_report_markdown" in body["output"]["node_outputs"]["cluster"]

        # Execute Finance workflow with PII masking + SQL department aggregation
        fin_res = client.post(
            "/api/workflows/finance_feishu_sync/run",
            json={
                "input": {
                    "text": "查询超5000元报销审批规则，联系手机 13811112222",
                    "rows": [
                        {"department": "APA研发", "amount": 4200.5},
                        {"department": "APA研发", "amount": 1800.0},
                        {"department": "平台工程", "amount": 3100.0},
                    ],
                }
            },
        )
        assert fin_res.status_code == 200
        fin_out = fin_res.json()["output"]["node_outputs"]
        assert fin_out["guard"]["total_redacted"] == 1
        assert fin_out["aggregate"]["grand_total"] == 9100.5

        # Run demo A/B eval & check dashboard metrics
        ev = client.post("/api/evals/demo-run")
        assert ev.status_code == 200
        assert ev.json()["candidate"]["pass_rate"] == 1.0

        dash = client.get("/api/metrics/dashboard")
        assert dash.status_code == 200
        assert dash.json()["summary"]["total_runs"] >= 2


def test_python_sdk_client_with_asgi_transport() -> None:
    app = create_app(db_path=":memory:")
    steps_seen = []
    with AgentForgeClient(base_url="http://testserver", transport=SyncASGITransport(app)) as sdk:
        assert sdk.health()["status"] == "ok"
        res = sdk.run_workflow(
            "otp_regression_gate",
            {"query": "回归门禁阻断规则"},
            on_step=lambda step: steps_seen.append(step["node_id"]),
        )
        assert res["status"] == "succeeded"
        assert steps_seen == ["guard", "rag", "gate", "notify"]

        # Cache hit test via SDK
        r1 = sdk.search_rag("BotForge Python SDK 幂等")
        r2 = sdk.search_rag("BotForge Python SDK 幂等")
        assert r1["cache_hit"] is False
        assert r2["cache_hit"] is True
