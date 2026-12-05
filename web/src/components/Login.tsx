import { type FormEvent, useState } from "react";

import { api } from "../api";

interface LoginProps {
  onSignedIn: () => void;
}

export function Login({ onSignedIn }: LoginProps) {
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setIsBusy(true);
    setError(null);
    try {
      await api.login(token);
      setToken(""); // the server keeps a session cookie; the token is not kept in the page
      onSignedIn();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sign-in failed");
    } finally {
      setIsBusy(false);
    }
  }

  return (
    <div className="stack">
      <div>
        <div className="eyebrow">Admin</div>
        <h1>Sign in</h1>
        <p className="lede">
          Admins can index new repositories and see the dashboard. Everyone else can try the
          indexed repositories, within a rate limit.
        </p>
      </div>
      <form className="panel row" onSubmit={submit}>
        <div className="field grow">
          <label htmlFor="admin-token">Admin token</label>
          <input
            id="admin-token"
            type="password"
            autoComplete="current-password"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            required
          />
        </div>
        <button type="submit" disabled={isBusy || !token}>
          {isBusy ? "Signing in…" : "Sign in"}
        </button>
      </form>
      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}
    </div>
  );
}
