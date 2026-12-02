# Evaluations

RepoPilot is measured against a hand-labelled **golden set**: 26 questions about
[`pallets/itsdangerous`](https://github.com/pallets/itsdangerous) pinned to tag `2.2.0`, so
the labelled line numbers never drift. Each question records where the answer lives
(file + line range) and a short reference answer. See [`itsdangerous.json`](itsdangerous.json).

The questions mix plain-English phrasing ("Why should different parts of an app use different
salts?") with identifier-heavy ones ("What does NoneAlgorithm do?"), and cover source code
and docs.

## Retrieval eval (no API key needed, runs in CI)

A retrieved chunk is relevant if it is in the same file as a labelled span and their line
ranges overlap. Each labelled span counts once, so overlapping chunks cannot inflate scores.

| Metric | Meaning |
|---|---|
| Hit rate @k | Share of questions where at least one relevant chunk was retrieved |
| Recall @k | Share of all labelled spans that were retrieved |
| MRR | Mean of 1 / rank of the first relevant chunk (rewards ranking it first) |
| nDCG @k | Ranking quality over all relevant chunks, 1.0 = perfect order |

Results at k = 8 (the API default), CPU, `BAAI/bge-small-en-v1.5` embeddings:

| Mode | Hit rate | Recall | MRR | nDCG | p50 latency |
|---|---|---|---|---|---|
| vector only | 0.846 | 0.801 | 0.519 | 0.571 | 11 ms |
| keyword only (Postgres full-text) | 0.769 | 0.686 | 0.382 | 0.429 | 12 ms |
| **hybrid (RRF) — production default** | **0.962** | **0.917** | 0.580 | 0.635 | 12 ms |
| hybrid + cross-encoder rerank | 0.923 | 0.859 | **0.708** | **0.712** | 2284 ms |

Raw per-question results: [`results/retrieval.json`](results/retrieval.json).

### What the eval changed

1. **Keyword search config.** The first run used Postgres's `simple` text config. Keyword
   search scored hit@5 = 0.42 and dragged hybrid *below* vector-only (0.69 vs 0.81), because
   words like "how" and "the" matched every chunk. Switching to the `english` config
   (stopwords + stemming) raised keyword hit@5 to 0.69 and hybrid to 0.85, above vector-only.
2. **Reranker stays off by default.** The cross-encoder improves MRR by 22% (0.580 to 0.708),
   but costs ~2.3 s per question on CPU, about 190x the hybrid search time and longer than
   the LLM call. The LLM reads all 8 chunks, so whether the right chunk is *in* the set
   (hybrid's 0.962 hit rate) matters more than whether it is ranked first. Set `RERANK=true`
   to turn it on.

### Limits

- 26 questions: one question moves hit rate by 3.8 points, so small differences are noise.
- One small repository (~2,800 lines). Results on large or non-Python repos may differ.
- Labels were written by one person.

## Generation eval (needs `GROQ_API_KEY`)

Each question is answered end to end by one or both pipelines, then scored:

- **rag** — one hybrid search, one LLM call (what `POST /ask` does)
- **agent** — the LangGraph agent searching and reading files over several steps
  (what `POST /agent` does)

| Metric | How |
|---|---|
| Faithfulness (1-5) | LLM judge: is every claim supported by the evidence the model was shown? |
| Correctness (1-5) | LLM judge: does the answer agree with the reference answer? |
| Citation precision | Deterministic: share of `[path:start-end]` citations that point at evidence the model was actually shown (catches invented sources) |
| Answers citing | Share of answers with at least one citation |
| Evidence hit rate | Share of questions where the model was shown a labelled answer span, the agent's equivalent of retrieval hit rate |

Running both pipelines on the same questions answers the real question for Phase 3: does the
agent's extra searching and reading buy better answers, and at what cost in LLM calls?

The judge defaults to a different model family (`openai/gpt-oss-120b`) from the answering
model (`llama-3.3-70b-versatile`), so a model is not grading its own answers. Malformed judge
output is recorded and excluded rather than guessed. This eval is a manual report, not a CI
gate, because it costs API calls and LLM output varies run to run.

Results: not run yet (needs an API key).

## Running

```bash
# Needs Postgres with pgvector (see the main README). First run downloads the models.
python -m repopilot.evals retrieval                       # all four modes, k=8
python -m repopilot.evals --k 5 retrieval --modes hybrid  # one mode, different k
python -m repopilot.evals retrieval --min-hit-rate 0.90 --min-mrr 0.50   # exits 1 if below
python -m repopilot.evals generation                     # rag vs agent, needs GROQ_API_KEY
```

In CI, the `retrieval-eval` job runs on every push and fails the build if hybrid drops below
hit rate 0.90 or MRR 0.50. The `generation-eval` workflow runs on demand from the Actions tab
once a `GROQ_API_KEY` repository secret is added.

## Issue classifier (bug / feature / question)

### Data

5,890 real GitHub issues labelled by each project's own maintainers, collected with
`python -m repopilot.classifier collect` from React, Kubernetes, TensorFlow, TypeScript and
pandas (up to 400 per repo and class, balanced). **pandas is held out entirely** (1,200 issues):
it tests whether a model learned what a bug report looks like in general, or only the four
training repos' wording. The rest is split 70/15/15 (3,283 / 703 / 704), stratified by label.

Issue templates leak the label: TensorFlow's template literally contains "### Issue type: Bug".
The cleaner drops template sections and bullet lines that name the issue type (including
indented ones inside `<details>` blocks), cutting leaky texts from 168 to 2 of 5,890.

### Results

Every run is tracked in MLflow (params, per-split metrics, confusion matrices, model files).

| Model | Test macro-F1 | **Held-out repo macro-F1** | p50 latency (1 issue, CPU) | Size | Train time |
|---|---|---|---|---|---|
| TF-IDF (1-2 grams) + logistic regression, C=10 | **0.849** | 0.672 | 0.3 ms | 3 MB | 7 s |
| DistilRoBERTa + LoRA (r=8, 1.1% of params trained), 3 epochs on M2 GPU | 0.839 | **0.725** | 50 ms (PyTorch) | 331 MB | 6.4 min |

Paired bootstrap (2,000 resamples of the same issues) for LoRA minus baseline:

| Split | Macro-F1 difference | 95% interval |
|---|---|---|
| Test (repos seen in training) | −0.010 | −0.040 to +0.018: a tie |
| Held-out pandas | **+0.053** | **+0.021 to +0.084**: LoRA is better |

**Decision: serve LoRA.** RepoPilot meets repos it has never seen, which is the held-out case,
where LoRA is reliably better. Classifying one issue costs well under a second, while
`/draft-reply` already spends seconds on LLM calls.

### Serving: ONNX, and why not int8

The API image has no PyTorch. The LoRA weights are merged into the base model and exported to
ONNX (`python -m repopilot.classifier export`), then run with ONNX Runtime and `tokenizers`,
which the image already has through fastembed. The export is **gated on parity**: on 64 real
test issues, ONNX probabilities must match PyTorch within 0.001, or the command fails.

| Export | Max probability difference vs PyTorch | Same label | Size | Decision |
|---|---|---|---|---|
| fp32 | 0.00000 | 100% | 329 MB | **served** |
| int8 (dynamic quantisation) | 0.217 | 92% | 83 MB | rejected by the parity gate |

Two things found along the way: exporting with the default SDPA attention traced the example's
length into the mask logic, so the export uses eager attention; and on Apple Silicon, ONNX
Runtime's CPU kernels run this model at ~0.2-0.4 s per issue, while PyTorch takes ~50 ms because
it uses Apple's Accelerate library. Latency on the Linux x86 deployment target still has to be
measured (Phase 6).

### Known limitations

- **Short bug reports read as questions.** In this data only 8 of 132 short training issues
  (under 300 characters) are bugs, because real bug reports fill in long templates, while short
  issues quoting an error are usually support questions. Both models therefore label a short
  "App crashes with TypeError" as a question. Fixing it needs repos without templates in the
  training data.
- Labels come from maintainers, who are not always consistent, and "question" covers support
  requests in some repos and usage questions in others.
- One held-out repo; another repo could generalise differently.

### Reproduce

```bash
pip install -e ".[train]"
GITHUB_TOKEN=... python -m repopilot.classifier collect   # ~90 GitHub API requests
python -m repopilot.classifier baseline
python -m repopilot.classifier lora                       # uses CUDA or Apple GPU if present
python -m repopilot.classifier export                     # writes models/issue-classifier/
mlflow ui --backend-store-uri sqlite:///mlflow.db         # browse the runs
```
