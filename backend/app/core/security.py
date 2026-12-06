import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


def client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """In-memory sliding window (per process). For multi-replica deployments use a shared store/edge limiter."""

    def __init__(self, limit_per_min: int):
        self.limit, self.hits, self.lock = limit_per_min, defaultdict(deque), threading.Lock()

    def check(self, key: str) -> int | None:
        """Returns None if allowed, else seconds to wait."""
        if self.limit <= 0:
            return None
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(60 - (now - q[0])))
            q.append(now)
        return None


def require_api_key(request: Request):
    expected = request.app.state.settings.api_key
    if not expected:
        return
    given = request.headers.get("x-api-key", "")
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
