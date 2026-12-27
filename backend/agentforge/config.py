from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "AgentForge-Hub"
    version: str = "1.0.0"
    db_path: str = os.getenv(
        "AGENTFORGE_DB_PATH",
        str(Path(__file__).resolve().parents[2] / "data" / "agentforge.db"),
    )
    redis_url: str = os.getenv("REDIS_URL", "")
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "300"))
    feishu_webhook_url: str = os.getenv("FEISHU_WEBHOOK_URL", "")
    feishu_webhook_secret: str = os.getenv("FEISHU_WEBHOOK_SECRET", "")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "12"))
    default_retry_attempts: int = int(os.getenv("DEFAULT_RETRY_ATTEMPTS", "3"))


def get_settings() -> Settings:
    return Settings()
