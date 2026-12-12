"""Per-IP sliding-window rate limit for the expensive endpoints.

In-memory, so it is per server process. That's fine for a single free-tier
instance; with several instances, move the counters to Redis."""

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, limit: int, window_s: float = 3600.0, clock=time.monotonic):
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                retry = int(self.window_s - (now - q[0])) + 1
                raise HTTPException(
                    429,
                    f"Demo limit reached ({self.limit} runs per hour). Try again in {retry // 60 + 1} min, "
                    "or run MindForge locally.",
                    headers={"Retry-After": str(retry)},
                )
            q.append(now)


def client_ip(request: Request) -> str:
    # Render, Fly and most hosts put the real client first in X-Forwarded-For.
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


_limiter = RateLimiter(int(os.getenv("MINDFORGE_RATE_LIMIT_PER_HOUR", "20")))


def rate_limited(request: Request) -> None:
    """FastAPI dependency. Disabled when the limit is set to 0."""
    if _limiter.limit > 0:
        _limiter.check(client_ip(request))


# Deployed Q&A endpoints are cheap (one LLM call), so they get their own, larger budget
# and never eat into the comparison limit.
_ask_limiter = RateLimiter(int(os.getenv("MINDFORGE_ASK_LIMIT_PER_HOUR", "60")))


def ask_limited(request: Request) -> None:
    if _ask_limiter.limit > 0:
        _ask_limiter.check(client_ip(request))
