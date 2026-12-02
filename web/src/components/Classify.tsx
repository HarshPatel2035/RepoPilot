import { type FormEvent, useState } from "react";

import { api, type IssueType } from "../api";

export function Classify() {
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [result, setResult] = useState<IssueType | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setIsBusy(true);
    setError(null);
    try {
      setResult(await api.classify(title.trim(), body));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Classification failed");
    } finally {
      setIsBusy(false);
    }
  }

  const ranked = result ? Object.entries(result.scores).sort((a, b) => b[1] - a[1]) : [];

  return (
    <div className="stack">
      <div>
        <div className="eyebrow">Issue classifier</div>
        <h1>Bug, feature or question?</h1>
        <p className="lede">
          A DistilRoBERTa model fine-tuned with LoRA on 5,890 maintainer-labelled GitHub issues,
          served through ONNX Runtime.
        </p>
      </div>
      <form className="panel stack" onSubmit={submit}>
        <div className="field">
          <label htmlFor="title">Title</label>
          <input
            id="title"
            maxLength={300}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Add a dark mode option to the settings page"
            required
          />
        </div>
        <div className="field">
          <label htmlFor="body">Body (optional)</label>
          <textarea
            id="body"
            maxLength={20000}
            value={body}
            onChange={(e) => setBody(e.target.value)}
          />
        </div>
        <div>
          <button type="submit" disabled={isBusy || !title.trim()}>
            {isBusy ? "Classifying…" : "Classify"}
          </button>
        </div>
      </form>
      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}
      {result && (
        <section className="panel" aria-label="Classification">
          <div className="eyebrow">Predicted type</div>
          <div className="kpi-value">{result.label}</div>
          <table>
            <thead>
              <tr>
                <th>Type</th>
                <th className="num">Probability</th>
              </tr>
            </thead>
            <tbody>
              {ranked.map(([label, p]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td className="num">{(p * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">
            Known limit: short bug reports without a template are often read as questions.
          </p>
        </section>
      )}
    </div>
  );
}
