# RepoPilot

Ask questions about any public GitHub repository and get answers cited to the exact files and lines.

RepoPilot clones a repository, splits its source into line-numbered chunks, embeds them into
Postgres with pgvector, and answers questions with **hybrid retrieval** (vector + keyword search,
merged with Reciprocal Rank Fusion) and an LLM that must cite `[path:start-end]` for every claim.

> Status: **all 6 phases built** — RAG API, a LangGraph agent that investigates code and
> drafts GitHub issue replies, a LoRA-tuned issue classifier, a React UI with request tracing
> and a cost dashboard, and an Azure deployment with an admin login and public-demo limits.
> See [Roadmap](#roadmap).

## Evaluation

Measured on a hand-labelled golden set of 26 questions about `pallets/itsdangerous@2.2.0`,
at k = 8 (full method, metrics and limits in [evals/README.md](evals/README.md)):

| Retrieval mode | Hit rate | MRR | p50 latency |
|---|---|---|---|
| vector only | 0.846 | 0.519 | 11 ms |
| keyword only | 0.769 | 0.382 | 12 ms |
| **hybrid (default)** | **0.962** | 0.580 | 12 ms |
| hybrid + rerank | 0.923 | **0.708** | 2284 ms |

The eval found that Postgres's `simple` text config made hybrid search *worse* than vector
alone, and switching to `english` fixed it. It also showed the reranker is not worth ~2.3 s
per question when the LLM reads all 8 chunks anyway. CI fails the build if hybrid hit rate
drops below 0.90 or MRR below 0.50.

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /repos| API[FastAPI]
    API -->|background task| IDX[Indexer]
    IDX --> CL[git clone --depth 1]
    CL --> F[Filter: code & docs only]
    F --> CH[Line chunker 40 lines, 10 overlap]
    CH --> EM[bge-small embeddings, ONNX]
    EM --> PG[(Postgres + pgvector)]
    U -->|POST /repos/id/ask| API
    API --> HS[Hybrid search: vector + full-text, RRF]
    HS --> PG
    HS --> LLM[Groq Llama 3.3 70B]
    LLM -->|answer + cited sources| U
```

## Quickstart (Docker)

```bash
cp .env.example .env          # then add your GROQ_API_KEY (free at console.groq.com)
docker compose up --build
```

The web UI is at http://localhost:8000 and the API docs at http://localhost:8000/docs.

```bash
# 1. Index a repository (returns immediately, indexing runs in the background)
curl -X POST localhost:8000/repos -H 'content-type: application/json' \
  -d '{"url": "https://github.com/pallets/itsdangerous"}'

# 2. Poll until status is "ready"
curl localhost:8000/repos/1

# 3. Ask a question
curl -X POST localhost:8000/repos/1/ask -H 'content-type: application/json' \
  -d '{"question": "How are signatures verified?"}'
```

Response shape (sources are real retrieval results for this question; answer text abbreviated):

```json
{
  "answer": "... [src/itsdangerous/signer.py:61-100] ...",
  "sources": [
    {"path": "README.md", "start_line": 1, "end_line": 40, "score": 0.0320},
    {"path": "src/itsdangerous/signer.py", "start_line": 61, "end_line": 100, "score": 0.0299}
  ]
}
```

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Checks the database connection |
| `POST` | `/repos` | Queue a GitHub repo for indexing (`202`). Re-posting re-indexes it |
| `GET` | `/repos` | List repos and their status (`pending`, `indexing`, `ready`, `failed`) |
| `GET` | `/repos/{id}` | One repo's status, chunk count and error |
| `POST` | `/repos/{id}/ask` | Ask a question; returns the answer and its sources |
| `POST` | `/repos/{id}/agent` | Ask the agent; it searches and reads files over several steps and returns the answer, sources and every tool call it made |
| `POST` | `/repos/{id}/issues/{n}/draft-reply` | Read GitHub issue `n` and draft a reply for a maintainer to review, with its predicted type. Never posts anything |
| `POST` | `/classify-issue` | Classify an issue's title and body as bug, feature or question, with probabilities |
| `GET` | `/traces?limit=50` | Recent LLM-backed requests: latency breakdown, tokens, cost, tool steps, errors |
| `GET` | `/stats?days=14` | Request count, error rate, p50/p95 latency, tokens and cost: total, per endpoint, per day |
| `GET` | `/metrics` | Prometheus metrics |

## Web UI and observability

A React + TypeScript UI (Vite, no UI framework) served by FastAPI from the same container:

- **Repositories**: add a GitHub repo and watch it index.
- **Ask / Agent / Draft issue reply**: answers render citations as links to the exact lines on
  GitHub; the agent view lists every tool call and the evidence it read; drafts show the
  predicted issue type. Model output is only ever rendered as text, never as HTML, and links
  are built only from validated repo URLs and paths.
- **Classify issue**: the LoRA classifier with class probabilities.
- **Dashboard**: requests, error rate, p50/p95 latency, tokens and estimated cost, with daily
  charts (hand-built SVG with hover tooltips and a table view) and a table of recent requests.

Every `/ask`, `/agent` and `/draft-reply` call is stored as a **trace** in Postgres: total
latency, retrieval vs LLM time, LLM calls, input/output tokens, estimated cost, the agent's tool
steps, the sources used and the user-facing error, if any. Cost uses list prices set in
`LLM_INPUT_USD_PER_MTOK` / `LLM_OUTPUT_USD_PER_MTOK`. A failure to store a trace is logged and
never fails the request. The same numbers are exported as Prometheus metrics
(`repopilot_requests_total`, `repopilot_request_seconds`, `repopilot_llm_tokens_total`,
`repopilot_llm_cost_usd_total`) for Grafana or alerting.

The UI is served with a strict Content-Security-Policy (scripts only from its own origin, no
framing), `index.html` with `no-cache` so deploys show up at once, and content-hashed assets
cached for a year.

## Access control

The live site is a public demo with one admin:

| Who | Can do |
|---|---|
| Anyone | Browse indexed repos; Ask, Agent, Draft reply and Classify, **limited to 30 requests per hour per IP** and a **daily LLM budget** (`DAILY_BUDGET_USD`, default $1), enforced from the traced costs |
| Admin | Everything, without limits: index repos, dashboard, traces, `/metrics` |

The admin signs in with `ADMIN_TOKEN`. The server swaps it for a signed, expiring session cookie
(HttpOnly, Secure, SameSite=Strict, which also blocks cross-site request forgery), so the token
never stays in the browser. Scripts and Prometheus can send `Authorization: Bearer <token>`.
Sign-in attempts are limited to 5 per minute per IP, and comparisons are constant-time.
Rotating `ADMIN_TOKEN` signs everyone out. With `REQUIRE_AUTH=true` (set in production) the app
refuses to start without a token; locally, an empty token means an open dev mode.

## Deploy to Azure

`infra/main.bicep` describes the whole stack: Azure Container Apps (scales to zero; the
embedding model is baked into the image so a cold start needs no download), Azure Database for
PostgreSQL Flexible Server with pgvector, and Log Analytics. Roughly US$13-15/month, almost
all of it the database.

```bash
# 1. Push to main. After CI passes, the deploy workflow publishes ghcr.io/<owner>/repopilot.
#    Make that package public once: GitHub > Packages > repopilot > Package settings.
# 2. Create the Azure resources. Secrets are generated locally into ~/.repopilot/production.env
#    and never printed; the Groq key is read as hidden input.
az login
IMAGE=ghcr.io/<owner>/repopilot:latest infra/deploy.sh
# 3. Let GitHub Actions deploy with OIDC: no Azure password stored in GitHub, and the
#    identity can only touch this container app.
infra/setup-github-oidc.sh
```

From then on every push to main that passes CI is built, pushed, rolled out and smoke-tested
against `/health`. The issue classifier's model is not in the image (329 MB), so in the cloud
`/classify-issue` answers 503 until a model is mounted.

## Issue classifier

A bug / feature / question classifier trained on 5,890 real issues from five big repos, with one
repo (pandas) held out entirely to test generalisation. Full write-up in
[evals/README.md](evals/README.md#issue-classifier-bug--feature--question).

| Model | Test macro-F1 | Held-out repo macro-F1 | Latency (CPU) |
|---|---|---|---|
| TF-IDF + logistic regression | **0.849** | 0.672 | 0.3 ms |
| **DistilRoBERTa + LoRA (served)** | 0.839 | **0.725** | ~50 ms |

The two tie on repos seen in training, but LoRA is better on the unseen repo (+0.053 macro-F1,
paired bootstrap 95% interval +0.021 to +0.084), which is the case that matters for new repos.
It is served as an ONNX model, so the API image needs no PyTorch; the export fails unless ONNX
matches PyTorch, which is why int8 quantisation (8% of labels changed) was rejected. Training
runs are tracked in MLflow. The classifier is optional: set `CLASSIFIER_DIR` to the exported
folder (Compose mounts `./models/issue-classifier`).

## Agent

`/ask` does one search and one LLM call. The agent (`/agent`, `/draft-reply`) is a
[LangGraph](https://langchain-ai.github.io/langgraph/) state machine that decides what to look
at next, with three read-only tools:

| Tool | What it does |
|---|---|
| `search_code(query)` | Hybrid search, returns the top chunks labelled `[path:start-end]` |
| `list_files(prefix)` | Lists indexed file paths, to explore the layout |
| `read_file(path, start_line, end_line)` | Reads up to 150 numbered lines of a stored file |

```mermaid
flowchart LR
    S([start]) --> A[agent: LLM with tools]
    A -->|tool calls| T[tools]
    T -->|tool_rounds + 1| A
    A -->|answer| E([end])
    A -.->|budget used up: tool_choice=none| E
```

- **Every run ends with an answer.** The graph counts tool rounds in its state; when the budget
  (`AGENT_MAX_TOOL_ROUNDS`, default 6) is spent, the model must answer from the evidence it has,
  with tool use switched off, instead of crashing into LangGraph's recursion limit.
- **Traceable.** Each tool records exactly what it showed the model. The response lists those
  sources and every tool call, so you can audit how an answer was reached.
- **Safe by design.** Tools are read-only. There is no "run the tests" tool on purpose: running
  code from an arbitrary public repo needs a real sandbox first. Repository files and issue text
  are fenced off as untrusted data in the prompt, and issue replies are drafts that a person
  reviews; RepoPilot never posts to GitHub, which limits what a prompt injection could do.

```bash
curl -X POST localhost:8000/repos/1/agent -H 'content-type: application/json' \
  -d '{"question": "Where is the signature checked, and which keys does it try?"}'
curl -X POST localhost:8000/repos/1/issues/42/draft-reply
```

## Design decisions

- **Postgres + pgvector instead of a separate vector DB.** Repo metadata, chunks, vectors and
  full-text index live in one transactional store. Re-indexing swaps chunks in a single
  transaction, so search never sees a half-built index.
- **Hybrid search with Reciprocal Rank Fusion.** Embeddings find code by meaning ("where are
  passwords checked?"); Postgres full-text search finds exact identifiers (`LRUCache`) that
  embeddings often miss. RRF merges both rankings without having to tune score scales.
  Full-text search uses the `english` config (stopwords removed, words stemmed), chosen
  because the eval showed `simple` made hybrid worse than vector search alone.
- **Reranking is optional.** A cross-encoder (`RERANK=true`) ranks the best chunk first more
  often, but the eval measured ~2.3 s extra per question on CPU, so it is off by default.
- **Line-based chunks with the file path prepended before embedding.** Every chunk keeps
  1-based line numbers so answers can cite `file:start-end`; prefixing the path lets a question
  about "auth" match code inside `auth.py`.
- **fastembed (ONNX) for embeddings.** Runs `BAAI/bge-small-en-v1.5` on CPU without PyTorch,
  which keeps the Docker image small.
- **Strict URL validation before `git clone`.** Only `https://github.com/<owner>/<repo>` is
  accepted, which blocks `file://`, SSH, other hosts and argument injection. Symlinks inside
  the clone are never read.
- **Errors are safe to show.** Known problems (private repo, no source files) are reported on
  the repo; unexpected errors are logged server-side and shown as a generic message.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Unit tests run without a database; set TEST_DATABASE_URL to run the store and API tests too.
export TEST_DATABASE_URL=postgresql://repopilot:repopilot@localhost:5432/repopilot_test
pytest
ruff check . && ruff format --check .

# Run the API against your own Postgres (needs the pgvector extension available)
uvicorn --factory repopilot.api:create_app --reload

# Frontend: dev server on :5173 that proxies API calls to :8000
cd web && npm ci && npm run dev
npm test && npm run build   # tests, type-check and production build into web/dist
```

Tests use a deterministic hash embedder and a fake LLM, so they run offline and fast. CI runs
lint, the full test suite against a real pgvector service container, the retrieval quality
gate with the real embedding model, frontend tests and build, and a Docker build that is
smoke-tested to contain the whole app and the UI.

## Project layout

```
repopilot/
  api.py         FastAPI app and request/response schemas
  indexer.py     clone -> filter -> chunk -> embed -> store pipeline
  ingest.py      URL validation, git clone, file filtering, line chunker
  store.py       Postgres schema, hybrid search (vector + full-text + RRF), stored files
  embeddings.py  fastembed wrapper
  llm.py         prompt building and Groq client
  retrieval.py   search modes + optional cross-encoder reranking
  agent/         LangGraph agent graph, read-only tools, GitHub issue client
  observability.py  request tracing context, Prometheus metrics, LLM cost
  auth.py        admin sessions, rate limiter, client IP behind the ingress
  classifier/    issue dataset builder, TF-IDF and LoRA training, ONNX export and serving
  evals/         golden-set loader, metrics, LLM judge, eval runner and CLI
evals/           golden question set, results and evaluation write-up
tests/           unit tests + database-backed store, API and eval tests
web/             React + TypeScript UI (Vite), built into web/dist
infra/           Bicep template and deploy scripts for Azure
```

## Roadmap

1. **RAG core** — FastAPI, pgvector hybrid search, Docker, tests, CI ✅
2. **Evaluation** — golden question set, retrieval metrics, LLM-as-judge, citation checks,
   eval gate in CI ✅
3. **Agent** — LangGraph agent with search, list and read tools; drafts GitHub issue replies ✅
   (a sandboxed "run tests" tool is deferred until there is a safe sandbox)
4. **Issue classifier** — TF-IDF baseline vs LoRA-tuned DistilRoBERTa, tracked in MLflow,
   served via ONNX ✅
5. **Frontend + observability** — React UI, request tracing, Prometheus metrics, latency and
   cost dashboard ✅
6. **Deploy** — Azure Container Apps + Postgres via Bicep, CD from GitHub Actions with OIDC,
   admin auth, rate limits and a daily LLM budget ✅
