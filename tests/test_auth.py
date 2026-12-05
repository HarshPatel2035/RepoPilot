"""Unit tests for the auth helpers: no database needed."""

import pytest
from starlette.requests import Request

from repopilot.auth import RateLimiter, client_ip, issue_session, session_valid, token_matches

SECRET = "s3cret-admin-token"


def test_session_round_trip_and_expiry() -> None:
    cookie = issue_session(SECRET, ttl_seconds=60, now=1_000)

    assert session_valid(SECRET, cookie, now=1_059)
    assert not session_valid(SECRET, cookie, now=1_061)  # expired


@pytest.mark.parametrize(
    "cookie",
    ["", "garbage", "1060.", "abc.def", "9999999999.0000", "1060.deadbeef"],
)
def test_session_rejects_malformed_or_forged_cookies(cookie: str) -> None:
    assert not session_valid(SECRET, cookie, now=1_000)


def test_session_signed_with_another_secret_is_rejected() -> None:
    cookie = issue_session("old-token", ttl_seconds=60, now=1_000)

    assert not session_valid(SECRET, cookie, now=1_001)  # rotating the token logs everyone out


def test_session_expiry_cannot_be_extended_by_editing_it() -> None:
    expiry, signature = issue_session(SECRET, ttl_seconds=60, now=1_000).split(".")

    assert not session_valid(SECRET, f"{int(expiry) + 10_000}.{signature}", now=1_100)


def test_token_matches_needs_exact_non_empty_token() -> None:
    assert token_matches(SECRET, SECRET)
    assert not token_matches(SECRET, SECRET + "x")
    assert not token_matches(SECRET, "")
    assert not token_matches("", "")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_allows_n_per_window_per_key() -> None:
    clock = FakeClock()
    limiter = RateLimiter(limit=2, window_seconds=60, clock=clock)

    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")  # keys are independent
    clock.now = 61
    assert limiter.allow("a")  # the window slid past the old requests


def test_rate_limiter_bounds_memory() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60, clock=FakeClock(), max_keys=3)

    for key in "abcdef":
        limiter.allow(key)

    assert limiter.tracked_keys() <= 3


def _request(headers: dict[str, str], host: str = "10.0.0.1") -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw, "client": (host, 1234)})


def test_client_ip_only_trusts_the_proxy_hop_when_told_to() -> None:
    request = _request({"X-Forwarded-For": "6.6.6.6, 203.0.113.7"})

    assert client_ip(request, trust_proxy=False) == "10.0.0.1"
    assert client_ip(request, trust_proxy=True) == "203.0.113.7"  # added by our ingress
    assert client_ip(_request({}), trust_proxy=True) == "10.0.0.1"
