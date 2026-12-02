import { useEffect, useState } from "react";

import { Classify } from "./components/Classify";
import { Dashboard } from "./components/Dashboard";
import { RepoView } from "./components/RepoView";
import { Repos } from "./components/Repos";

// Hash routes (#/repo/3) so FastAPI's JSON routes like /repos/3 never clash with the UI.
export type Route =
  | { page: "repos" }
  | { page: "repo"; id: number }
  | { page: "classify" }
  | { page: "dashboard" };

export function parseRoute(hash: string): Route {
  const repo = /^#\/repo\/(\d+)$/.exec(hash);
  if (repo) return { page: "repo", id: Number(repo[1]) };
  if (hash === "#/classify") return { page: "classify" };
  if (hash === "#/dashboard") return { page: "dashboard" };
  return { page: "repos" };
}

const NAV: { href: string; label: string; page: Route["page"] }[] = [
  { href: "#/", label: "Repositories", page: "repos" },
  { href: "#/classify", label: "Classify issue", page: "classify" },
  { href: "#/dashboard", label: "Dashboard", page: "dashboard" },
];

export function App() {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));

  useEffect(() => {
    const onChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const active = route.page === "repo" ? "repos" : route.page;

  return (
    <div className="shell">
      <header className="topbar">
        <a className="brand" href="#/">
          Repo<span>Pilot</span>
        </a>
        <nav className="nav" aria-label="Main">
          {NAV.map((item) => (
            <a
              key={item.page}
              href={item.href}
              aria-current={active === item.page ? "page" : undefined}
            >
              {item.label}
            </a>
          ))}
        </nav>
      </header>
      <main>
        {route.page === "repos" && <Repos />}
        {route.page === "repo" && <RepoView id={route.id} />}
        {route.page === "classify" && <Classify />}
        {route.page === "dashboard" && <Dashboard />}
      </main>
    </div>
  );
}
