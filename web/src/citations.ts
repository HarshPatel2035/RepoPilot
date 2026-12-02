// Turn "[src/app.py:10-40]" citations in model output into links to the exact GitHub lines.
// Model output is untrusted: it is only ever rendered as React text and validated links.

// Same pattern as repopilot/evals/metrics.py, so the UI links exactly what the evals score.
const CITATION = /\[([^[\]:\s]+):(\d+)-(\d+)\]/g;
const GITHUB_REPO = /^https:\/\/github\.com\/[A-Za-z0-9][A-Za-z0-9-]*\/[A-Za-z0-9._-]+$/;

export type Part =
  | { kind: "text"; text: string }
  | { kind: "cite"; label: string; path: string; start: number; end: number };

export function splitCitations(text: string): Part[] {
  const parts: Part[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const index = match.index ?? 0;
    if (index > last) parts.push({ kind: "text", text: text.slice(last, index) });
    const [label, path, start, end] = match;
    parts.push({ kind: "cite", label, path, start: Number(start), end: Number(end) });
    last = index + label.length;
  }
  if (last < text.length) parts.push({ kind: "text", text: text.slice(last) });
  return parts;
}

/** Link to the cited lines on GitHub, or null if the repo URL or path is not safe to link. */
export function githubLineUrl(
  repoUrl: string,
  path: string,
  start: number,
  end: number,
): string | null {
  if (!GITHUB_REPO.test(repoUrl)) return null;
  const segments = path.split("/");
  if (segments.some((s) => s === "" || s === "." || s === "..")) return null;
  const encoded = segments.map(encodeURIComponent).join("/");
  // HEAD resolves to the default branch, which is what RepoPilot indexes.
  return `${repoUrl}/blob/HEAD/${encoded}#L${start}-L${end}`;
}

/** "src/app.py:10-40" -> link, for source lists that hold labels rather than parts. */
export function labelUrl(repoUrl: string, label: string): string | null {
  const match = /^([^:\s]+):(\d+)-(\d+)$/.exec(label);
  return match ? githubLineUrl(repoUrl, match[1], Number(match[2]), Number(match[3])) : null;
}
