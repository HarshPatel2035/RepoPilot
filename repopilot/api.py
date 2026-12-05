"""HTTP API. Run with: uvicorn --factory repopilot.api:create_app"""

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Protocol

import psycopg
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from fastapi import Path as PathParam
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from repopilot import indexer
from repopilot.agent.github import (
    GitHubError,
    Issue,
    IssueNotFound,
    fetch_issue,
    issue_task,
    owner_repo,
)
from repopilot.agent.graph import AgentResult, RepoAgent
from repopilot.auth import (
    SESSION_COOKIE,
    RateLimiter,
    client_ip,
    issue_session,
    session_valid,
    token_matches,
)
from repopilot.classifier.serve import MODEL_FILE, OnnxIssueClassifier
from repopilot.config import Settings
from repopilot.embeddings import Embedder, FastEmbedder
from repopilot.ingest import IngestError, normalize_github_url
from repopilot.llm import Answerer, GroqAnswerer
from repopilot.observability import Metrics, elapsed_ms, traced
from repopilot.retrieval import FastReranker, Reranker, retrieve
from repopilot.store import Store

log = logging.getLogger(__name__)
IN_PROGRESS = frozenset({"pending", "indexing"})
NO_LLM = "GROQ_API_KEY is not set on the server"
# The UI loads nothing from other origins; inline style attributes come from React.
UI_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}
API_DOCS = ("/docs", "/redoc")
LOGIN_ATTEMPTS_PER_MINUTE = 5
HOUR_SECONDS = 3_600  # Swagger UI and ReDoc load their scripts from a CDN

IssueFetcher = Callable[[str, str, int], Issue]


class IssueClassifier(Protocol):
    def classify_issue(self, title: str, body: str | None) -> dict[str, float]: ...


class RepoIn(BaseModel):
    url: str = Field(max_length=300, examples=["https://github.com/pallets/flask"])

    @field_validator("url")
    @classmethod
    def _must_be_github(cls, value: str) -> str:
        try:
            return normalize_github_url(value)
        except IngestError as exc:
            raise ValueError(str(exc)) from exc


class RepoOut(BaseModel):
    id: int
    url: str
    status: str
    error: str | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    path: str
    start_line: int
    end_line: int
    score: float


class AskOut(BaseModel):
    answer: str
    sources: list[Source]


class AgentIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Step(BaseModel):
    tool: str
    args: dict[str, Any]


class AgentOut(BaseModel):
    answer: str
    sources: list[str]  # "path:start-end" for everything the agent's tools returned
    steps: list[Step]


class DraftOut(BaseModel):
    issue_title: str
    issue_url: str
    draft: str  # for a maintainer to review; RepoPilot never posts to GitHub
    sources: list[str]
    steps: list[Step]
    issue_type: str | None = None  # bug / feature / question, when the classifier is loaded
    issue_type_scores: dict[str, float] | None = None


class LoginIn(BaseModel):
    token: str = Field(min_length=1, max_length=500)


class TraceOut(BaseModel):
    id: int
    created_at: datetime
    endpoint: str
    repo_id: int | None
    question: str
    status: str
    error: str | None
    latency_ms: float
    retrieval_ms: float | None
    llm_ms: float | None
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    steps: list[dict[str, Any]]
    sources: list[str]


class IssueIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    body: str | None = Field(default=None, max_length=20_000)


class IssueTypeOut(BaseModel):
    label: str
    scores: dict[str, float]


def create_app(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    embedder: Embedder | None = None,
    answerer: Answerer | None = None,
    agent_llm: BaseChatModel | None = None,
    issue_fetcher: IssueFetcher | None = None,
    issue_classifier: IssueClassifier | None = None,
) -> FastAPI:
    settings = settings or Settings()
    auth_enabled = bool(settings.admin_token)
    if settings.require_auth and not auth_enabled:
        raise ValueError("REQUIRE_AUTH is set but ADMIN_TOKEN is empty; refusing to start")
    if not auth_enabled:
        log.warning("ADMIN_TOKEN is not set: every endpoint is open. Never deploy like this.")
    store = store or Store(settings.database_url, settings.embed_dim)
    if answerer is None and settings.groq_api_key:
        answerer = GroqAnswerer(settings.groq_api_key, settings.llm_model)
    if agent_llm is None and settings.groq_api_key:
        from langchain_groq import ChatGroq

        agent_llm = ChatGroq(
            model=settings.llm_model,
            api_key=settings.groq_api_key,
            temperature=0.1,
            timeout=60,
            max_retries=2,
        )
    fetch = issue_fetcher or (
        lambda owner, repo, number: fetch_issue(owner, repo, number, token=settings.github_token)
    )

    @cache
    def get_embedder() -> Embedder:
        # Loaded on first use: the model download should not block startup or health checks.
        return embedder or FastEmbedder(settings.embed_model)

    @cache
    def get_reranker() -> Reranker | None:
        return FastReranker(settings.rerank_model) if settings.rerank else None

    @cache
    def get_classifier() -> IssueClassifier | None:
        if issue_classifier is not None:
            return issue_classifier
        model_dir = Path(settings.classifier_dir) if settings.classifier_dir else None
        if model_dir is None or not (model_dir / MODEL_FILE).exists():
            if model_dir is not None:
                log.warning("CLASSIFIER_DIR %s has no %s; classifier off", model_dir, MODEL_FILE)
            return None
        return OnnxIssueClassifier(model_dir)

    metrics = Metrics()
    prices = (settings.llm_input_usd_per_mtok, settings.llm_output_usd_per_mtok)

    def record(trace: dict[str, Any]) -> None:
        # Observability must never take a request down with it.
        try:
            store.add_trace(**trace)
        except Exception:
            log.exception("could not store trace for %s", trace["endpoint"])
        metrics.observe(trace)

    def trace_agent(trace: dict[str, Any], result: AgentResult) -> None:
        trace.update(
            llm_calls=result.llm_calls,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            steps=list(result.steps),
            sources=list(result.sources),
        )

    public_limiter = RateLimiter(settings.public_requests_per_hour, HOUR_SECONDS)
    login_limiter = RateLimiter(LOGIN_ATTEMPTS_PER_MINUTE, 60)

    def is_admin(request: Request) -> bool:
        if not auth_enabled:
            return True  # local dev mode
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and token_matches(settings.admin_token, token):
            return True  # API clients and Prometheus
        cookie = request.cookies.get(SESSION_COOKIE, "")
        return session_valid(settings.admin_token, cookie, time.time())

    def require_admin(request: Request) -> None:
        if not is_admin(request):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "admin sign-in required",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def public_limits(request: Request) -> None:
        """Anyone may try the LLM features, within a per-IP rate and a daily spend cap."""
        if is_admin(request):
            return
        if not public_limiter.allow(client_ip(request, settings.trust_proxy)):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"rate limit reached ({settings.public_requests_per_hour} requests per hour); "
                "please try again later",
            )
        if store.cost_today_usd() >= settings.daily_budget_usd:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "the demo's daily LLM budget is used up; please try again tomorrow",
            )

    admin_only = [Depends(require_admin)]
    limited = [Depends(public_limits)]

    def require_agent() -> RepoAgent:
        if agent_llm is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NO_LLM)
        return RepoAgent(agent_llm, store, get_embedder(), settings.agent_max_tool_rounds)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        store.init_schema()
        yield

    app = FastAPI(title="RepoPilot", version="0.6.0", lifespan=lifespan)

    # Handlers are plain `def`: psycopg calls are blocking, so FastAPI runs them in a threadpool.
    @app.get("/health")
    def health() -> dict[str, str]:
        try:
            store.ping()
        except psycopg.Error as exc:
            log.warning("health check failed: %s", exc)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable"
            ) from exc
        return {"status": "ok"}

    @app.post("/auth/login")
    def login(body: LoginIn, request: Request, response: Response) -> dict[str, bool]:
        """Swap the admin token for an HttpOnly session cookie, so the browser never keeps it."""
        if not auth_enabled:
            return {"admin": True}
        if not login_limiter.allow(client_ip(request, settings.trust_proxy)):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS, "too many sign-in attempts; wait a minute"
            )
        if not token_matches(settings.admin_token, body.token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong admin token")
        ttl = settings.session_hours * HOUR_SECONDS
        response.set_cookie(
            SESSION_COOKIE,
            issue_session(settings.admin_token, ttl, time.time()),
            max_age=ttl,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="strict",  # also our CSRF defence: no cross-site request carries it
            path="/",
        )
        return {"admin": True}

    @app.post("/auth/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(
            SESSION_COOKIE,
            path="/",
            httponly=True,
            secure=settings.cookie_secure,
            samesite="strict",
        )
        return {"admin": False}

    @app.get("/auth/me")
    def me(request: Request) -> dict[str, bool]:
        return {"admin": is_admin(request), "auth_enabled": auth_enabled}

    @app.post(
        "/repos",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=RepoOut,
        dependencies=admin_only,
    )
    def add_repo(body: RepoIn, background: BackgroundTasks) -> dict:
        repo = store.upsert_repo(body.url)
        if not repo["inserted"] and repo["status"] in IN_PROGRESS:
            return repo  # already queued or running
        store.set_status(repo["id"], "pending")
        # shortcut: in-process background task; move to a job queue for multi-worker deploys.
        background.add_task(
            lambda: indexer.index_repo(store, get_embedder(), settings, repo["id"], body.url)
        )
        return {**repo, "status": "pending", "error": None}

    @app.get("/repos", response_model=list[RepoOut])
    def list_repos() -> list[dict]:
        return store.list_repos()

    @app.get("/repos/{repo_id}", response_model=RepoOut)
    def get_repo(repo_id: int) -> dict:
        return _require_repo(store, repo_id)

    @app.post("/repos/{repo_id}/ask", response_model=AskOut, dependencies=limited)
    def ask(repo_id: int, body: AskIn) -> AskOut:
        _require_ready(store, repo_id)
        if answerer is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NO_LLM)
        with traced("ask", repo_id, body.question, record, prices) as trace:
            started = time.perf_counter()
            hits = retrieve(
                store,
                get_embedder(),
                repo_id,
                body.question,
                body.top_k or settings.top_k,
                mode=settings.search_mode,
                reranker=get_reranker(),
            )
            trace["retrieval_ms"] = elapsed_ms(started)
            trace["sources"] = [f"{h['path']}:{h['start_line']}-{h['end_line']}" for h in hits]
            started = time.perf_counter()
            try:
                completion = answerer.answer(body.question, hits)
            except Exception as exc:
                log.exception("LLM call failed for repo %s", repo_id)
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY, "the language model failed"
                ) from exc
            trace.update(
                llm_ms=elapsed_ms(started),
                llm_calls=1,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )
        return AskOut(answer=completion.text, sources=[Source(**h) for h in hits])

    @app.post("/repos/{repo_id}/agent", response_model=AgentOut, dependencies=limited)
    def ask_agent(repo_id: int, body: AgentIn) -> AgentOut:
        """Like /ask, but the agent searches and reads files over several steps."""
        _require_ready(store, repo_id)
        agent = require_agent()
        with traced("agent", repo_id, body.question, record, prices) as trace:
            result = _run_agent(agent, repo_id, body.question)
            trace_agent(trace, result)
        return AgentOut(answer=result.answer, sources=list(result.sources), steps=result.steps)

    @app.post(
        "/repos/{repo_id}/issues/{number}/draft-reply",
        response_model=DraftOut,
        dependencies=limited,
    )
    def draft_reply(repo_id: int, number: Annotated[int, PathParam(ge=1)]) -> DraftOut:
        """Draft a reply to a GitHub issue of this repo. The draft is returned, never posted."""
        repo = _require_ready(store, repo_id)
        agent = require_agent()
        owner, name = owner_repo(repo["url"])
        try:
            issue = fetch(owner, name, number)
        except IssueNotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "issue not found") from exc
        except GitHubError as exc:
            log.warning("GitHub request failed for %s/%s#%s: %s", owner, name, number, exc)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "could not read the issue") from exc
        question = f"Draft reply to issue #{number}: {issue.title}"
        with traced("draft_reply", repo_id, question, record, prices) as trace:
            result = _run_agent(agent, repo_id, issue_task(issue))
            trace_agent(trace, result)
        classifier = get_classifier()
        scores = classifier.classify_issue(issue.title, issue.body) if classifier else None
        return DraftOut(
            issue_title=issue.title,
            issue_url=issue.url,
            draft=result.answer,
            sources=list(result.sources),
            steps=result.steps,
            issue_type=max(scores, key=scores.get) if scores else None,
            issue_type_scores=scores,
        )

    @app.post("/classify-issue", response_model=IssueTypeOut, dependencies=limited)
    def classify_issue(body: IssueIn) -> IssueTypeOut:
        """Bug / feature / question for an issue's title and body, with class probabilities."""
        classifier = get_classifier()
        if classifier is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "no classifier model; set CLASSIFIER_DIR"
            )
        scores = classifier.classify_issue(body.title, body.body)
        return IssueTypeOut(label=max(scores, key=scores.get), scores=scores)

    @app.get("/traces", response_model=list[TraceOut], dependencies=admin_only)
    def list_traces(limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
        """Most recent LLM-backed requests, newest first."""
        return store.list_traces(limit)

    @app.get("/stats", dependencies=admin_only)
    def stats(days: Annotated[int, Query(ge=1, le=365)] = 14) -> dict[str, Any]:
        """Requests, error rate, latency percentiles, tokens and cost, overall and per day."""
        raw = store.trace_stats(days)
        return {
            "days": days,
            "total": _with_error_rate(raw["total"]),
            "by_endpoint": [_with_error_rate(row) for row in raw["by_endpoint"]],
            "daily": [_with_error_rate(row) for row in raw["daily"]],
        }

    @app.get("/metrics", include_in_schema=False, dependencies=admin_only)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        is_html = response.headers.get("content-type", "").startswith("text/html")
        if is_html and request.url.path not in API_DOCS:
            response.headers.update(UI_SECURITY_HEADERS)
            response.headers["Cache-Control"] = "no-cache"  # always pick up a new deploy
        elif request.url.path.startswith("/assets/"):
            # Vite puts a content hash in asset names, so they can be cached forever.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    web_dir = Path(settings.web_dir)
    if (web_dir / "index.html").exists():
        # Mounted last, so every API route above takes precedence over the UI.
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def _with_error_rate(row: dict[str, Any]) -> dict[str, Any]:
    requests = row["requests"]
    return {**row, "error_rate": row["errors"] / requests if requests else 0.0}


def _run_agent(agent: RepoAgent, repo_id: int, task: str) -> AgentResult:
    try:
        return agent.run(repo_id, task)
    except Exception as exc:
        log.exception("agent run failed for repo %s", repo_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the agent failed") from exc


def _require_repo(store: Store, repo_id: int) -> dict:
    repo = store.get_repo(repo_id)
    if repo is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "repository not found")
    return repo


def _require_ready(store: Store, repo_id: int) -> dict:
    repo = _require_repo(store, repo_id)
    if repo["status"] != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, f"repository is {repo['status']}")
    return repo
