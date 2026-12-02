"""Prometheus metrics and LLM cost. Per-request detail lives in the traces table."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import HTTPException
from prometheus_client import CollectorRegistry, Counter, Histogram

MAX_TRACE_QUESTION = 2_000  # characters kept per trace
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)  # seconds: LLM calls are slow


def llm_cost_usd(
    input_tokens: int, output_tokens: int, input_per_mtok: float, output_per_mtok: float
) -> float:
    return input_tokens / 1_000_000 * input_per_mtok + output_tokens / 1_000_000 * output_per_mtok


class Metrics:
    """One registry per app, so tests can build many apps without name clashes."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "repopilot_requests",
            "LLM-backed requests by endpoint and outcome",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.seconds = Histogram(
            "repopilot_request_seconds",
            "End-to-end latency of LLM-backed requests",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.tokens = Counter(
            "repopilot_llm_tokens",
            "LLM tokens used",
            ["endpoint", "kind"],
            registry=self.registry,
        )
        self.cost = Counter(
            "repopilot_llm_cost_usd",
            "Estimated LLM cost in USD",
            ["endpoint"],
            registry=self.registry,
        )

    def observe(self, trace: dict[str, Any]) -> None:
        endpoint = trace["endpoint"]
        self.requests.labels(endpoint, trace["status"]).inc()
        self.seconds.labels(endpoint).observe(trace["latency_ms"] / 1000)
        self.tokens.labels(endpoint, "input").inc(trace.get("input_tokens", 0))
        self.tokens.labels(endpoint, "output").inc(trace.get("output_tokens", 0))
        self.cost.labels(endpoint).inc(trace.get("cost_usd", 0.0))


@contextmanager
def traced(
    endpoint: str,
    repo_id: int | None,
    question: str,
    record: Callable[[dict[str, Any]], None],
    prices: tuple[float, float],
) -> Iterator[dict[str, Any]]:
    """Time a request and hand its trace to `record`, whether it succeeds or fails.

    The body fills in tokens, timings, steps and sources on the yielded dict. Errors are
    stored with the message the user saw, never internals, then re-raised.
    """
    trace: dict[str, Any] = {
        "endpoint": endpoint,
        "repo_id": repo_id,
        "question": question[:MAX_TRACE_QUESTION],
        "status": "ok",
    }
    started = time.perf_counter()
    try:
        yield trace
    except HTTPException as exc:
        trace.update(status="error", error=str(exc.detail))
        raise
    except Exception:
        trace.update(status="error", error="internal error")
        raise
    finally:
        trace["latency_ms"] = elapsed_ms(started)
        trace["cost_usd"] = llm_cost_usd(
            trace.get("input_tokens", 0), trace.get("output_tokens", 0), *prices
        )
        record(trace)


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
