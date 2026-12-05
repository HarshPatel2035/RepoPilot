import { useCallback, useEffect, useState } from "react";

import { api, type Me } from "./api";
import { Classify } from "./components/Classify";
import { Dashboard } from "./components/Dashboard";
import { Login } from "./components/Login";
import { RepoView } from "./components/RepoView";
import { Repos } from "./components/Repos";

// Hash routes (#/repo/3) so FastAPI's JSON routes like /repos/3 never clash with the UI.
export type Route =
  | { page: "repos" }
  | { page: "repo"; id: number }
  | { page: "classify" }
  | { page: "dashboard" }
  | { page: "login" };

export function parseRoute(hash: string): Route {
  const repo = /^#\/repo\/(\d+)$/.exec(hash);
  if (repo) return { page: "repo", id: Number(repo[1]) };
  if (hash === "#/classify") return { page: "classify" };
  if (hash === "#/dashboard") return { page: "dashboard" };
  if (hash === "#/login") return { page: "login" };
  return { page: "repos" };
}

const NAV: { href: string; label: string; page: Route["page"]; adminOnly?: boolean }[] = [
  { href: "#/", label: "Repositories", page: "repos" },
  { href: "#/classify", label: "Classify issue", page: "classify" },
  { href: "#/dashboard", label: "Dashboard", page: "dashboard", adminOnly: true },
];

const GUEST: Me = { admin: false, auth_enabled: true };

export function App() {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  const [me, setMe] = useState<Me>(GUEST);

  const refreshMe = useCallback(async () => {
    setMe(await api.me().catch(() => GUEST));
  }, []);

  useEffect(() => {
    void refreshMe();
    const onChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, [refreshMe]);

  async function signOut() {
    await api.logout().catch(() => undefined);
    await refreshMe();
    window.location.hash = "#/";
  }

  const active = route.page === "repo" ? "repos" : route.page;

  return (
    <div className="shell">
      <header className="topbar">
        <a className="brand" href="#/">
          Repo<span>Pilot</span>
        </a>
        <nav className="nav" aria-label="Main">
          {NAV.filter((item) => !item.adminOnly || me.admin).map((item) => (
            <a
              key={item.page}
              href={item.href}
              aria-current={active === item.page ? "page" : undefined}
            >
              {item.label}
            </a>
          ))}
        </nav>
        {me.auth_enabled && (
          <div className="account">
            {me.admin ? (
              <button type="button" className="link-button" onClick={() => void signOut()}>
                Sign out
              </button>
            ) : (
              <a href="#/login" aria-current={active === "login" ? "page" : undefined}>
                Admin sign in
              </a>
            )}
          </div>
        )}
      </header>
      <main>
        {route.page === "repos" && <Repos isAdmin={me.admin} />}
        {route.page === "repo" && <RepoView id={route.id} />}
        {route.page === "classify" && <Classify />}
        {route.page === "dashboard" &&
          (me.admin ? (
            <Dashboard />
          ) : (
            <div className="empty">
              The dashboard is for admins. <a href="#/login">Sign in</a>
            </div>
          ))}
        {route.page === "login" && (
          <Login
            onSignedIn={() => {
              void refreshMe();
              window.location.hash = "#/";
            }}
          />
        )}
      </main>
    </div>
  );
}
