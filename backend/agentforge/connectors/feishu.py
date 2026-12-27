from __future__ import annotations

import base64
import hashlib
import hmac
import time
from typing import Any, Dict, Optional

import httpx

from .pii_guard import inspect_and_sanitize


class FeishuConnector:
    """
    Feishu (Lark) Bot Webhook & Bitable payload connector with:
      - Automatic PII masking before any external dispatch
      - Official Feishu HMAC-SHA256 webhook signature calculation
      - Safe dry-run mode when webhook URL is not configured (ideal for local dev & CI)
    """

    def __init__(self, webhook_url: str = "", secret: str = "", timeout_sec: float = 5.0) -> None:
        self.webhook_url = webhook_url.strip()
        self.secret = secret.strip()
        self.timeout_sec = timeout_sec

    @staticmethod
    def generate_signature(timestamp: int, secret: str) -> str:
        string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
        digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
        return base64.b64encode(digest).decode("utf-8")

    def build_interactive_card(
        self,
        *,
        title: str,
        markdown_body: str,
        tag_color: str = "blue",
        mask_pii: bool = True,
    ) -> Dict[str, Any]:
        redacted_count = 0
        safe_body = markdown_body
        if mask_pii:
            guard = inspect_and_sanitize(markdown_body)
            safe_body = guard.sanitized_text
            redacted_count = guard.total_redacted

        payload: Dict[str, Any] = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text", "content": title},
                    "template": tag_color,
                },
                "elements": [
                    {"tag": "markdown", "content": safe_body},
                    {
                        "tag": "note",
                        "elements": [
                            {
                                "tag": "plain_text",
                                "content": f"AgentForge-Hub Compliance Gateway | PII masked: {redacted_count}",
                            }
                        ],
                    },
                ],
            },
        }

        if self.secret:
            ts = int(time.time())
            payload["timestamp"] = str(ts)
            payload["sign"] = self.generate_signature(ts, self.secret)

        return {"payload": payload, "pii_redacted_count": redacted_count}

    def send_card(
        self,
        *,
        title: str,
        markdown_body: str,
        tag_color: str = "blue",
        dry_run: Optional[bool] = None,
    ) -> Dict[str, Any]:
        built = self.build_interactive_card(
            title=title,
            markdown_body=markdown_body,
            tag_color=tag_color,
            mask_pii=True,
        )
        should_dry_run = (not self.webhook_url) if dry_run is None else dry_run
        if should_dry_run:
            return {
                "delivered": False,
                "mode": "dry_run",
                "pii_redacted_count": built["pii_redacted_count"],
                "payload": built["payload"],
            }

        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(self.webhook_url, json=built["payload"])
            resp.raise_for_status()
            return {
                "delivered": True,
                "mode": "live_webhook",
                "status_code": resp.status_code,
                "pii_redacted_count": built["pii_redacted_count"],
                "response": resp.json() if resp.content else {},
            }
