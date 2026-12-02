import type { RepoStatus } from "../api";

const TONE: Record<RepoStatus, string> = {
  ready: "good",
  pending: "warning",
  indexing: "warning",
  failed: "critical",
};

export function StatusBadge({ status }: { status: RepoStatus }) {
  return <span className={`badge ${TONE[status]}`}>{status}</span>;
}
