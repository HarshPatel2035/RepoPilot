import { type FormEvent, useCallback, useEffect, useState } from "react";

import { api, type Repo } from "../api";
import { StatusBadge } from "./StatusBadge";

const POLL_MS = 2_000;

export function repoName(url: string): string {
  return url.replace(/^https:\/\/github\.com\//, "");
}

export function Repos({ isAdmin }: { isAdmin: boolean }) {
  const [repos, setRepos] = useState<Repo[] | null>(null);
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      setRepos(await api.listRepos());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load repositories");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Keep polling while anything is still indexing.
  const working = repos?.some((r) => r.status === "pending" || r.status === "indexing");
  useEffect(() => {
    if (!working) return;
    const timer = window.setInterval(() => void load(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [working, load]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.addRepo(url.trim());
      setUrl("");
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not add the repository");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <div>
        <div className="eyebrow">Index</div>
        <h1>Ask any GitHub repository</h1>
        <p className="lede">
          RepoPilot clones a public repository, indexes the code with hybrid search, and answers
          questions with citations to the exact lines.
        </p>
      </div>

      {isAdmin ? (
        <form className="panel row" onSubmit={submit}>
          <div className="field grow">
            <label htmlFor="repo-url">GitHub URL</label>
            <input
              id="repo-url"
              placeholder="https://github.com/pallets/itsdangerous"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              required
            />
          </div>
          <button type="submit" disabled={busy || !url.trim()}>
            {busy ? "Adding…" : "Add repository"}
          </button>
        </form>
      ) : (
        <p className="muted">
          Pick an indexed repository below to ask it anything. Only the admin can index new ones.
        </p>
      )}

      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}

      <section className="panel" aria-labelledby="repos-heading">
        <h2 id="repos-heading">Repositories</h2>
        {repos === null ? (
          <p className="muted">Loading…</p>
        ) : repos.length === 0 ? (
          <div className="empty">No repositories yet. Add one above.</div>
        ) : (
          <ul className="repo-list">
            {repos.map((repo) => (
              <li key={repo.id}>
                <div>
                  {repo.status === "ready" ? (
                    <a className="repo-name" href={`#/repo/${repo.id}`}>
                      {repoName(repo.url)}
                    </a>
                  ) : (
                    <span className="repo-name">{repoName(repo.url)}</span>
                  )}
                  {repo.error && <div className="muted">{repo.error}</div>}
                </div>
                <span className="muted mono">{repo.chunk_count} chunks</span>
                <StatusBadge status={repo.status} />
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
