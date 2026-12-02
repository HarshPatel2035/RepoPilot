import { type FormEvent, useEffect, useState } from "react";

import { type AgentResult, type AskResult, api, type Draft, type Repo, type Step } from "../api";
import { Answer, SourceList } from "./Answer";
import { repoName } from "./Repos";
import { StatusBadge } from "./StatusBadge";

type Mode = "ask" | "agent" | "draft";

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: "ask", label: "Ask", hint: "One hybrid search + one LLM call. Fast." },
  { id: "agent", label: "Agent", hint: "Searches and reads files over several steps." },
  { id: "draft", label: "Draft issue reply", hint: "Investigates a GitHub issue; never posts." },
];

type Result =
  | { mode: "ask"; data: AskResult }
  | { mode: "agent"; data: AgentResult }
  | { mode: "draft"; data: Draft };

export function RepoView({ id }: { id: number }) {
  const [repo, setRepo] = useState<Repo | null>(null);
  const [mode, setMode] = useState<Mode>("ask");
  const [question, setQuestion] = useState("");
  const [issue, setIssue] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .getRepo(id)
      .then((r) => !cancelled && setRepo(r))
      .catch((e: unknown) => !cancelled && setError(e instanceof Error ? e.message : "Not found"));
    return () => {
      cancelled = true;
    };
  }, [id]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setIsBusy(true);
    setError(null);
    setResult(null);
    try {
      if (mode === "ask") setResult({ mode, data: await api.ask(id, question) });
      if (mode === "agent") setResult({ mode, data: await api.agent(id, question) });
      if (mode === "draft") setResult({ mode, data: await api.draftReply(id, Number(issue)) });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setIsBusy(false);
    }
  }

  if (!repo) {
    return error ? <div className="error-box">{error}</div> : <p className="muted">Loading…</p>;
  }

  const canSubmit = mode === "draft" ? /^\d+$/.test(issue) && Number(issue) > 0 : !!question.trim();

  return (
    <div className="stack">
      <div>
        <div className="eyebrow">
          <a href="#/">Repositories</a> / {repoName(repo.url)}
        </div>
        <h1>{repoName(repo.url)}</h1>
        <p className="lede">
          <StatusBadge status={repo.status} />{" "}
          <span className="muted mono">{repo.chunk_count} chunks indexed</span>{" "}
          <a href={repo.url} target="_blank" rel="noreferrer noopener">
            View on GitHub
          </a>
        </p>
      </div>

      <form className="panel stack" onSubmit={submit}>
        <div className="segmented" role="group" aria-label="Mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={mode === m.id}
              onClick={() => {
                setMode(m.id);
                setResult(null);
                setError(null);
              }}
            >
              {m.label}
            </button>
          ))}
        </div>
        <p className="muted">{MODES.find((m) => m.id === mode)?.hint}</p>
        {mode === "draft" ? (
          <div className="field">
            <label htmlFor="issue">Issue number</label>
            <input
              id="issue"
              inputMode="numeric"
              placeholder="e.g. 42"
              value={issue}
              onChange={(e) => setIssue(e.target.value)}
            />
          </div>
        ) : (
          <div className="field">
            <label htmlFor="question">Question</label>
            <textarea
              id="question"
              placeholder="Where is the signature checked, and which keys does it try?"
              maxLength={2000}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
            />
          </div>
        )}
        <div>
          <button type="submit" disabled={isBusy || !canSubmit}>
            {isBusy ? "Working…" : mode === "draft" ? "Draft reply" : "Ask"}
          </button>
        </div>
      </form>

      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}
      {result && <ResultView result={result} repoUrl={repo.url} />}
    </div>
  );
}

function ResultView({ result, repoUrl }: { result: Result; repoUrl: string }) {
  if (result.mode === "ask") {
    const labels = result.data.sources.map((s) => `${s.path}:${s.start_line}-${s.end_line}`);
    return (
      <div className="grid-2">
        <section className="panel" aria-label="Answer">
          <h2>Answer</h2>
          <Answer text={result.data.answer} repoUrl={repoUrl} />
        </section>
        <section className="panel" aria-label="Sources">
          <h2>Retrieved chunks</h2>
          <SourceList labels={labels} repoUrl={repoUrl} />
        </section>
      </div>
    );
  }

  const data = result.data;
  const isDraft = result.mode === "draft";
  return (
    <div className="grid-2">
      <section className="panel" aria-label={isDraft ? "Draft reply" : "Answer"}>
        {isDraft && (
          <div className="eyebrow">
            <a href={result.data.issue_url} target="_blank" rel="noreferrer noopener">
              {result.data.issue_title}
            </a>
            {result.data.issue_type && (
              <span className="badge" style={{ marginLeft: 8 }}>
                {result.data.issue_type}{" "}
                {Math.round((result.data.issue_type_scores?.[result.data.issue_type] ?? 0) * 100)}%
              </span>
            )}
          </div>
        )}
        <h2>{isDraft ? "Draft reply (not posted)" : "Answer"}</h2>
        <Answer text={isDraft ? result.data.draft : result.data.answer} repoUrl={repoUrl} />
      </section>
      <div className="stack">
        <section className="panel" aria-label="Agent steps">
          <h2>Steps ({data.steps.length})</h2>
          <StepList steps={data.steps} />
        </section>
        <section className="panel" aria-label="Evidence">
          <h2>Evidence read</h2>
          <SourceList labels={data.sources} repoUrl={repoUrl} />
        </section>
      </div>
    </div>
  );
}

function StepList({ steps }: { steps: Step[] }) {
  if (!steps.length) return <p className="muted">Answered without using tools.</p>;
  return (
    <ol className="steps">
      {steps.map((step, i) => (
        <li key={i}>
          {step.tool}({JSON.stringify(step.args)})
        </li>
      ))}
    </ol>
  );
}
