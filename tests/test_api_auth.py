import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from repopilot import indexer
from repopilot.api import create_app
from repopilot.auth import SESSION_COOKIE
from repopilot.config import Settings
from repopilot.store import Store
from tests.conftest import TEST_DATABASE_URL, FakeAnswerer, HashEmbedder, requires_db

pytestmark = requires_db

TOKEN = "test-admin-token-123"
ADMIN = {"Authorization": f"Bearer {TOKEN}"}
REPO_URL = "https://github.com/acme/sample"
QUESTION = {"question": "how does login work?"}


@pytest.fixture
def make_client(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., TestClient]]:
    root = tmp_path / "sample"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "auth.py").write_text("def login(user, password):\n    return check()\n")
    monkeypatch.setattr(
        indexer, "clone_repo", lambda url, dest, ref=None: shutil.copytree(root, dest)
    )
    clients: list[TestClient] = []

    def make(**overrides: object) -> TestClient:
        settings = Settings(
            database_url=TEST_DATABASE_URL, groq_api_key="", admin_token=TOKEN, **overrides
        )
        app = create_app(settings, store=store, embedder=HashEmbedder(), answerer=FakeAnswerer())
        client = TestClient(app).__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def _repo(client: TestClient) -> int:
    return client.post("/repos", json={"url": REPO_URL}, headers=ADMIN).json()["id"]


def test_admin_endpoints_need_the_token(make_client: Callable[..., TestClient]) -> None:
    client = make_client()

    for method, path in [("POST", "/repos"), ("GET", "/stats"), ("GET", "/traces")]:
        assert client.request(method, path, json={"url": REPO_URL}).status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert (
            client.request(method, path, json={"url": REPO_URL}, headers=wrong).status_code == 401
        )
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=ADMIN).status_code == 200
    assert client.post("/repos", json={"url": REPO_URL}, headers=ADMIN).status_code == 202
    assert client.get("/repos").status_code == 200  # browsing indexed repos stays public


def test_login_sets_a_hardened_cookie(make_client: Callable[..., TestClient]) -> None:
    client = make_client(cookie_secure=True)

    response = client.post("/auth/login", json={"token": TOKEN})

    cookie = response.headers["set-cookie"].lower()
    assert response.status_code == 200
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie
    assert TOKEN.lower() not in cookie  # the token itself never goes to the browser


def test_login_session_unlocks_admin_until_logout(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()

    assert client.post("/auth/login", json={"token": "wrong"}).status_code == 401
    assert client.get("/auth/me").json() == {"admin": False, "auth_enabled": True}
    assert client.post("/auth/login", json={"token": TOKEN}).status_code == 200
    assert client.get("/auth/me").json() == {"admin": True, "auth_enabled": True}
    assert client.get("/stats").status_code == 200
    client.post("/auth/logout")
    assert client.get("/stats").status_code == 401


def test_forged_session_cookie_is_rejected(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    client.cookies.set(SESSION_COOKIE, "9999999999.forged")

    assert client.get("/stats").status_code == 401


def test_login_attempts_are_rate_limited(make_client: Callable[..., TestClient]) -> None:
    client = make_client()

    statuses = [client.post("/auth/login", json={"token": "guess"}).status_code for _ in range(6)]

    assert statuses[:5] == [401] * 5
    assert statuses[5] == 429
    assert client.post("/auth/login", json={"token": TOKEN}).status_code == 429  # locked out


def test_public_requests_are_rate_limited_per_ip_but_not_for_admin(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(public_requests_per_hour=2)
    repo_id = _repo(client)

    public = [client.post(f"/repos/{repo_id}/ask", json=QUESTION).status_code for _ in range(3)]
    admin = client.post(f"/repos/{repo_id}/ask", json=QUESTION, headers=ADMIN)

    assert public == [200, 200, 429]
    assert admin.status_code == 200


def test_daily_budget_stops_public_llm_use(
    make_client: Callable[..., TestClient], store: Store
) -> None:
    client = make_client(daily_budget_usd=0.01)
    repo_id = _repo(client)
    store.add_trace(endpoint="ask", question="q", status="ok", latency_ms=1, cost_usd=0.02)

    public = client.post(f"/repos/{repo_id}/ask", json=QUESTION)
    admin = client.post(f"/repos/{repo_id}/ask", json=QUESTION, headers=ADMIN)

    assert public.status_code == 429
    assert "budget" in public.json()["detail"]
    assert admin.status_code == 200


def test_production_refuses_to_start_without_a_token(store: Store) -> None:
    settings = Settings(database_url=TEST_DATABASE_URL, require_auth=True, admin_token="")

    with pytest.raises(ValueError, match="ADMIN_TOKEN"):
        create_app(settings, store=store)


def test_without_a_token_local_dev_is_open(store: Store) -> None:
    settings = Settings(database_url=TEST_DATABASE_URL, groq_api_key="", admin_token="")

    with TestClient(create_app(settings, store=store, embedder=HashEmbedder())) as client:
        assert client.get("/auth/me").json() == {"admin": True, "auth_enabled": False}
        assert client.get("/stats").status_code == 200
