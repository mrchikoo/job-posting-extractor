"""Abuse protection for a public deployment: per-IP rate limit, input size limits, and a budget for LLM calls.

The LLM fallback is the only thing that costs the owner money, so it is gated three ways:
it exists only if ``ANTHROPIC_API_KEY`` is set server-side, it is capped per IP per hour, and it has a global
daily cap. When a cap is hit the request is still served (rules + NER) with a warning in ``meta.warnings``.
All limits are env-configurable; see README "Hosting".
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class Limits:
    """Read once at startup (restart to change)."""

    def __init__(self) -> None:
        self.rate_per_min = _int("JOBEX_RATE_PER_MIN", 30)            # requests / IP / minute (0 = off)
        self.max_chars = _int("JOBEX_MAX_CHARS", 20_000)               # posting text length
        self.llm_per_ip_hour = _int("JOBEX_LLM_PER_IP_HOUR", 10)       # LLM-enabled requests / IP / hour
        self.llm_daily_cap = _int("JOBEX_LLM_DAILY_CAP", 100)          # LLM-enabled requests / day, all users
        self.llm_enabled = os.environ.get("JOBEX_LLM", "on").lower() not in ("off", "0", "false")
        self.trust_proxy = os.environ.get("JOBEX_TRUST_PROXY", "0") == "1"

    @property
    def max_body_bytes(self) -> int:
        return self.max_chars * 4 + 2048  # worst case UTF-8 + JSON envelope


class SlidingWindow:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float, now: float | None = None) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - window_s:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle keys
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - window_s]:
                    del self._hits[k]
            return True


class DailyBudget:
    def __init__(self) -> None:
        self._day = ""
        self._n = 0
        self._lock = threading.Lock()

    def take(self, cap: int) -> bool:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        with self._lock:
            if day != self._day:
                self._day, self._n = day, 0
            if self._n >= cap:
                return False
            self._n += 1
            return True


def client_ip(headers, peer: str | None, trust_proxy: bool) -> str:
    """With a trusted reverse proxy use the *last* X-Forwarded-For entry (the one the proxy itself appended,
    so a client cannot spoof it by sending its own header)."""
    if trust_proxy:
        xff = headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[-1].strip()
    return peer or "unknown"
