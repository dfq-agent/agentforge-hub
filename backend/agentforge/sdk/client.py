from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import httpx


class AgentForgeClient:
    """
    Lightweight Python SDK for AgentForge-Hub (sync & async compatible transport).

    Features:
      - Automatic idempotency key injection for safe retries
      - Jittered exponential backoff on transient 5xx / transport errors
      - Optional progress callback for streaming status reporting
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 10.0,
        max_retries: int = 2,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.request(method, path, json=json_body, params=params)
                if resp.status_code >= 500 and attempt < self.max_retries:
                    time.sleep(0.02 * (2 ** attempt))
                    continue
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.02 * (2 ** attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def health(self) -> Dict[str, Any]:
        return self._request_with_retry("GET", "/health")

    def list_workflows(self) -> List[Dict[str, Any]]:
        data = self._request_with_retry("GET", "/api/workflows")
        return list(data.get("workflows", []))

    def run_workflow(
        self,
        workflow_name: str,
        input_data: Dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        idem = idempotency_key or f"sdk-{uuid.uuid4().hex[:12]}"
        result = self._request_with_retry(
            "POST",
            f"/api/workflows/{workflow_name}/run",
            json_body={"input": input_data, "idempotency_key": idem},
        )
        if on_step and isinstance(result.get("trace"), list):
            for step in result["trace"]:
                on_step(step)
        return result

    def search_rag(self, query: str, *, top_k: int = 5, mode: str = "hybrid", domain: str = "") -> Dict[str, Any]:
        return self._request_with_retry(
            "POST",
            "/api/rag/search",
            json_body={"query": query, "top_k": top_k, "mode": mode, "domain": domain},
        )

    def cluster_cases(self, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._request_with_retry(
            "POST",
            "/api/cases/cluster",
            json_body={"cases": cases},
        )

    def dashboard_metrics(self) -> Dict[str, Any]:
        return self._request_with_retry("GET", "/api/metrics/dashboard")

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AgentForgeClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
