"""Admin sessions, rate limiting and client IPs for the public demo.

One admin, identified by ADMIN_TOKEN. Logging in swaps the token for a signed, expiring session
cookie, so the token itself is never stored in the browser. Rotating ADMIN_TOKEN invalidates
every session.
"""

import hashlib
import hmac
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable

from starlette.requests import Request

SESSION_COOKIE = "repopilot_admin"


def _sign(secret: str, expiry: int) -> str:
    return hmac.new(secret.encode(), f"admin.{expiry}".encode(), hashlib.sha256).hexdigest()


def issue_session(secret: str, ttl_seconds: int, now: float) -> str:
    expiry = int(now) + ttl_seconds
    return f"{expiry}.{_sign(secret, expiry)}"


def session_valid(secret: str, cookie: str, now: float) -> bool:
    expiry_text, _, signature = cookie.partition(".")
    if not secret or not expiry_text.isdigit() or not signature:
        return False
    expiry = int(expiry_text)
    # Constant-time compare: the signature covers the expiry, so it can't be edited.
    return hmac.compare_digest(signature, _sign(secret, expiry)) and expiry > now


def token_matches(secret: str, given: str) -> bool:
    return bool(secret) and hmac.compare_digest(secret.encode(), given.encode())


class RateLimiter:
    """Sliding-window limit per key (client IP), safe to call from FastAPI's threadpool."""

    # shortcut: in-process state, so the limit is per replica and resets on restart; use
    # Redis (or the ingress) if the app ever runs more than one replica.

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._max_keys = max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            hits = self._hits.pop(key, deque())
            while hits and hits[0] <= now - self._window:
                hits.popleft()
            allowed = len(hits) < self._limit
            if allowed:
                hits.append(now)
            self._hits[key] = hits  # most recently seen keys live at the end
            while len(self._hits) > self._max_keys:
                self._hits.popitem(last=False)  # forget the longest-idle client
            return allowed

    def tracked_keys(self) -> int:
        return len(self._hits)


def client_ip(request: Request, trust_proxy: bool) -> str:
    """The caller's IP. Behind our ingress, the last X-Forwarded-For hop is the one it added;
    earlier entries come from the client and can be forged."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if trust_proxy and forwarded.strip():
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"
