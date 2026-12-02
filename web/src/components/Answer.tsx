import { githubLineUrl, labelUrl, splitCitations } from "../citations";

interface AnswerProps {
  text: string;
  repoUrl: string;
}

/** Model output as plain text, with [path:a-b] citations turned into links to GitHub. */
export function Answer({ text, repoUrl }: AnswerProps) {
  return (
    <div className="answer">
      {splitCitations(text).map((part, i) => {
        if (part.kind === "text") return <span key={i}>{part.text}</span>;
        const url = githubLineUrl(repoUrl, part.path, part.start, part.end);
        return url ? (
          <a key={i} className="cite" href={url} target="_blank" rel="noreferrer noopener">
            {part.path}:{part.start}-{part.end}
          </a>
        ) : (
          <code key={i} className="cite">
            {part.label}
          </code>
        );
      })}
    </div>
  );
}

interface SourceListProps {
  labels: string[];
  repoUrl: string;
}

export function SourceList({ labels, repoUrl }: SourceListProps) {
  if (!labels.length) return <p className="muted">No sources.</p>;
  return (
    <ol className="sources">
      {labels.map((label) => {
        const url = labelUrl(repoUrl, label);
        return (
          <li key={label}>
            {url ? (
              <a className="mono" href={url} target="_blank" rel="noreferrer noopener">
                {label}
              </a>
            ) : (
              <code>{label}</code>
            )}
          </li>
        );
      })}
    </ol>
  );
}
