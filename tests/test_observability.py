import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from repopilot import indexer
from repopilot.api import create_app
from repopilot.config import Settings
from repopilot.store import Store
from tests.conftest import TEST_DATABASE_URL, FakeAnswerer, HashEmbedder, requires_db
from tests.fakes import ScriptedChatModel, tool_call

pytestmark = requires_db

REPO_URL = "https://github.com/acme/sample"
# $1 per million input tokens, $2 per million output tokens: easy to check by hand.
PRICES = {"llm_input_usd_per_mtok": 1.0, "llm_output_usd_per_mtok": 2.0}


class FailingAnswerer:
    def answer(self, question: str, hits: list[dict]) -> None:
        raise RuntimeError("provider down")


def _usage(text: str, input_tokens: int, output_tokens: int, **kwargs) -> AIMessage:
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return AIMessage(content=text, usage_metadata=usage, **kwargs)


@pytest.fixture
def client_for(store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[callable]:
    root = tmp_path / "sample"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "auth.py").write_text("def login(user, password):\n    return check()\n")
    monkeypatch.setattr(
        indexer, "clone_repo", lambda url, dest, ref=None: shutil.copytree(root, dest)
    )
    clients: list[TestClient] = []

    def make(answerer=None, agent_responses=None) -> TestClient:
        llm = ScriptedChatModel(responses=agent_responses) if agent_responses else None
        settings = Settings(database_url=TEST_DATABASE_URL, groq_api_key="", **PRICES)
        app = create_app(
            settings, store=store, embedder=HashEmbedder(), answerer=answerer, agent_llm=llm
        )
        client = TestClient(app).__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def _ready_repo(client: TestClient) -> int:
    return client.post("/repos", json={"url": REPO_URL}).json()["id"]


def test_ask_records_a_trace_with_tokens_cost_and_timings(client_for) -> None:
    client = client_for(answerer=FakeAnswerer())
    repo_id = _ready_repo(client)

    client.post(f"/repos/{repo_id}/ask", json={"question": "how does login work?"})
    [trace] = client.get("/traces").json()

    assert trace["endpoint"] == "ask"
    assert trace["repo_id"] == repo_id
    assert trace["question"] == "how does login work?"
    assert trace["status"] == "ok"
    assert (trace["input_tokens"], trace["output_tokens"], trace["llm_calls"]) == (1000, 200, 1)
    assert trace["cost_usd"] == pytest.approx(1000 / 1e6 * 1.0 + 200 / 1e6 * 2.0)
    assert trace["latency_ms"] >= trace["retrieval_ms"] >= 0
    assert trace["llm_ms"] >= 0
    assert trace["sources"] == ["pkg/auth.py:1-2"]


def test_agent_trace_sums_tokens_over_llm_calls_and_keeps_steps(client_for) -> None:
    client = client_for(
        agent_responses=[
            _usage("", 500, 20, tool_calls=tool_call("read_file", path="pkg/auth.py").tool_calls),
            _usage("login calls check() [pkg/auth.py:1-2]", 800, 60),
        ]
    )
    repo_id = _ready_repo(client)

    client.post(f"/repos/{repo_id}/agent", json={"question": "how does login work?"})
    [trace] = client.get("/traces").json()

    assert trace["endpoint"] == "agent"
    assert (trace["input_tokens"], trace["output_tokens"], trace["llm_calls"]) == (1300, 80, 2)
    assert trace["steps"] == [{"tool": "read_file", "args": {"path": "pkg/auth.py"}}]


def test_failed_llm_call_is_traced_as_an_error(client_for) -> None:
    client = client_for(answerer=FailingAnswerer())
    repo_id = _ready_repo(client)

    response = client.post(f"/repos/{repo_id}/ask", json={"question": "anything?"})
    [trace] = client.get("/traces").json()

    assert response.status_code == 502
    assert trace["status"] == "error"
    assert trace["error"] == "the language model failed"  # the user-facing message, no internals


def test_tracing_failure_never_breaks_the_request(
    client_for, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = client_for(answerer=FakeAnswerer())
    repo_id = _ready_repo(client)

    def broken(**_: object) -> None:
        raise RuntimeError("trace table missing")

    monkeypatch.setattr(store, "add_trace", broken)

    response = client.post(f"/repos/{repo_id}/ask", json={"question": "still works?"})

    assert response.status_code == 200


def test_stats_aggregate_latency_cost_and_errors(client_for, store: Store) -> None:
    client = client_for()
    for latency in (100, 200, 300, 400):
        store.add_trace(
            endpoint="ask", question="q", status="ok", latency_ms=latency, cost_usd=0.01
        )
    store.add_trace(endpoint="agent", question="q", status="error", latency_ms=1000, error="x")

    stats = client.get("/stats?days=7").json()

    total = stats["total"]
    assert total["requests"] == 5
    assert total["error_rate"] == pytest.approx(0.2)
    assert total["cost_usd"] == pytest.approx(0.04)
    assert total["p50_latency_ms"] == pytest.approx(300)
    assert total["p95_latency_ms"] == pytest.approx(880)  # interpolated
    by_endpoint = {row["endpoint"]: row for row in stats["by_endpoint"]}
    assert by_endpoint["ask"]["requests"] == 4
    assert by_endpoint["agent"]["errors"] == 1
    [today] = stats["daily"]
    assert today["requests"] == 5


def test_traces_are_newest_first_and_limited(client_for, store: Store) -> None:
    client = client_for()
    for n in range(3):
        store.add_trace(endpoint="ask", question=f"q{n}", status="ok", latency_ms=1)

    traces = client.get("/traces?limit=2").json()

    assert [t["question"] for t in traces] == ["q2", "q1"]
    assert client.get("/traces?limit=0").status_code == 422


def test_prometheus_metrics_count_requests_and_tokens(client_for) -> None:
    client = client_for(answerer=FakeAnswerer())
    repo_id = _ready_repo(client)
    client.post(f"/repos/{repo_id}/ask", json={"question": "how?"})

    text = client.get("/metrics").text

    assert 'repopilot_requests_total{endpoint="ask",status="ok"} 1.0' in text
    assert 'repopilot_llm_tokens_total{endpoint="ask",kind="input"} 1000.0' in text
    assert "repopilot_request_seconds_bucket" in text
