from pathlib import Path

from fastapi.testclient import TestClient

from repopilot.api import create_app
from repopilot.config import Settings
from repopilot.store import Store
from tests.conftest import TEST_DATABASE_URL, HashEmbedder, requires_db

pytestmark = requires_db


def _client(store: Store, web_dir: Path) -> TestClient:
    settings = Settings(database_url=TEST_DATABASE_URL, groq_api_key="", web_dir=str(web_dir))
    return TestClient(create_app(settings, store=store, embedder=HashEmbedder()))


def test_serves_the_built_ui_with_security_headers(store: Store, tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>RepoPilot</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.info('app')")

    with _client(store, tmp_path) as client:
        page = client.get("/")
        asset = client.get("/assets/index-abc123.js")
        health = client.get("/health")
        docs = client.get("/docs")

    assert page.status_code == 200
    assert "<title>RepoPilot</title>" in page.text
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert page.headers["x-content-type-options"] == "nosniff"
    assert page.headers["cache-control"] == "no-cache"  # new deploys show up immediately
    assert "immutable" in asset.headers["cache-control"]  # hashed file names
    assert health.json() == {"status": "ok"}  # API routes still win over the UI mount
    assert "content-security-policy" not in docs.headers  # Swagger UI loads from a CDN


def test_without_a_build_the_api_runs_alone(store: Store, tmp_path: Path) -> None:
    with _client(store, tmp_path / "missing") as client:
        assert client.get("/").status_code == 404
        assert client.get("/health").status_code == 200
