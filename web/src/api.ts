// Typed client for the RepoPilot API. Same origin in production; proxied by Vite in dev.

export type RepoStatus = "pending" | "indexing" | "ready" | "failed";

export interface Repo {
  id: number;
  url: string;
  status: RepoStatus;
  error: string | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface Source {
  path: string;
  start_line: number;
  end_line: number;
  score: number;
}

export interface AskResult {
  answer: string;
  sources: Source[];
}

export interface Step {
  tool: string;
  args: Record<string, unknown>;
}

export interface AgentResult {
  answer: string;
  sources: string[];
  steps: Step[];
}

export interface Draft {
  issue_title: string;
  issue_url: string;
  draft: string;
  sources: string[];
  steps: Step[];
  issue_type: string | null;
  issue_type_scores: Record<string, number> | null;
}

export interface IssueType {
  label: string;
  scores: Record<string, number>;
}

export interface Trace {
  id: number;
  created_at: string;
  endpoint: string;
  repo_id: number | null;
  question: string;
  status: "ok" | "error";
  error: string | null;
  latency_ms: number;
  retrieval_ms: number | null;
  llm_ms: number | null;
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  steps: Step[];
  sources: string[];
}

export interface StatsRow {
  requests: number;
  errors: number;
  error_rate: number;
  cost_usd: number;
  tokens: number;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  endpoint?: string;
  day?: string;
}

export interface Stats {
  days: number;
  total: StatsRow;
  by_endpoint: StatsRow[];
  daily: StatsRow[];
}

export interface Me {
  admin: boolean;
  auth_enabled: boolean;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** FastAPI errors are {detail: string} or, for validation, {detail: [{msg}, ...]}. */
export function errorMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((d) => (d as { msg?: string }).msg).filter(Boolean);
    if (messages.length) return messages.join("; ");
  }
  return `Request failed (HTTP ${status})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "content-type": "application/json", ...init?.headers },
  });
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(errorMessage(body, response.status), response.status);
  return body as T;
}

const post = (body?: unknown): RequestInit => ({
  method: "POST",
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const api = {
  me: () => request<Me>("/auth/me"),
  login: (token: string) => request<{ admin: boolean }>("/auth/login", post({ token })),
  logout: () => request<{ admin: boolean }>("/auth/logout", post()),
  listRepos: () => request<Repo[]>("/repos"),
  getRepo: (id: number) => request<Repo>(`/repos/${id}`),
  addRepo: (url: string) => request<Repo>("/repos", post({ url })),
  ask: (id: number, question: string) => request<AskResult>(`/repos/${id}/ask`, post({ question })),
  agent: (id: number, question: string) =>
    request<AgentResult>(`/repos/${id}/agent`, post({ question })),
  draftReply: (id: number, issue: number) =>
    request<Draft>(`/repos/${id}/issues/${issue}/draft-reply`, post()),
  classify: (title: string, body: string) =>
    request<IssueType>("/classify-issue", post({ title, body: body || null })),
  stats: (days: number) => request<Stats>(`/stats?days=${days}`),
  traces: (limit: number) => request<Trace[]>(`/traces?limit=${limit}`),
};
