from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple


class CacheStore:
    """
    Pluggable TTL + LRU cache with optional Redis backend.

    Uses real Redis when `redis_url` is provided and `redis` package is available;
    seamlessly falls back to a thread-safe in-memory LRU+TTL cache for local dev and CI.
    """

    def __init__(
        self,
        *,
        redis_url: str = "",
        max_size: int = 1024,
        default_ttl: int = 300,
    ) -> None:
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._lock = threading.RLock()
        self._store: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._redis = None
        self.backend_name = "memory_lru_ttl"

        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis = client
                self.backend_name = "redis"
            except Exception:
                self._redis = None
                self.backend_name = "memory_lru_ttl_fallback"

    def get(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            raw = self._redis.get(key)
            if raw is not None:
                self._hits += 1
                return json.loads(raw)
            self._misses += 1
            return None

        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self._misses += 1
                return None
            expires_at, raw = item
            if expires_at <= now:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        ttl_sec = self.default_ttl if ttl is None else ttl
        encoded = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            self._redis.setex(key, ttl_sec, encoded)
            return

        expires_at = time.monotonic() + max(1, ttl_sec)
        with self._lock:
            self._store[key] = (expires_at, encoded)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> int:
        if self._redis is not None:
            keys = list(self._redis.scan_iter(match=f"{prefix}*"))
            if keys:
                return int(self._redis.delete(*keys))
            return 0

        removed = 0
        with self._lock:
            for k in [k for k in self._store.keys() if k.startswith(prefix)]:
                del self._store[k]
                removed += 1
        return removed

    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "backend": self.backend_name,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "entries": len(self._store),
        }
