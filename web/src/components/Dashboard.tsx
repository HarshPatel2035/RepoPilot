import { useCallback, useEffect, useState } from "react";

import { api, type Stats, type StatsRow, type Trace } from "../api";
import { formatInt, formatMs, formatPct, formatUsd, lastDays, shortDate } from "../format";
import { BarChart, LineChart } from "./charts";

const RANGES = [7, 14, 30];
const RECENT = 25;
const ERROR_RATE_ALERT = 0.05;

export function Dashboard() {
  const [days, setDays] = useState(14);
  const [stats, setStats] = useState<Stats | null>(null);
  const [traces, setTraces] = useState<Trace[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [s, t] = await Promise.all([api.stats(days), api.traces(RECENT)]);
      setStats(s);
      setTraces(t);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load metrics");
    }
  }, [days]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="stack">
      <div>
        <div className="eyebrow">Observability</div>
        <h1>Latency, cost and errors</h1>
        <p className="lede">
          Every Ask, Agent and Draft request is traced: timings, tokens, estimated LLM cost and the
          agent's tool steps. Prometheus metrics are at <code>/metrics</code>.
        </p>
      </div>

      <div className="row">
        <div className="segmented" role="group" aria-label="Time range">
          {RANGES.map((r) => (
            <button key={r} type="button" aria-pressed={days === r} onClick={() => setDays(r)}>
              {r} days
            </button>
          ))}
        </div>
        <button type="button" onClick={() => void load()}>
          Refresh
        </button>
      </div>

      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}
      {stats && stats.total.requests === 0 && (
        <div className="empty">
          No traced requests in the last {days} days. Ask a repository something to see data here.
        </div>
      )}
      {stats && stats.total.requests > 0 && <Overview stats={stats} />}
      {traces.length > 0 && <RecentTraces traces={traces} />}
    </div>
  );
}

function Overview({ stats }: { stats: Stats }) {
  const { total } = stats;
  const days = lastDays(stats.days);
  const byDay = new Map(stats.daily.map((row) => [String(row.day).slice(0, 10), row]));
  const rows = days.map((d) => byDay.get(d));
  const labels = days.map(shortDate);
  const isAlerting = total.error_rate > ERROR_RATE_ALERT;

  return (
    <>
      <section className="kpis" aria-label="Totals">
        <Kpi label={`Requests, ${stats.days} days`} value={formatInt(total.requests)} isHero />
        <Kpi
          label="Error rate"
          value={formatPct(total.error_rate)}
          badge={isAlerting ? { tone: "critical", text: "above 5%" } : { tone: "good", text: "ok" }}
        />
        <Kpi label="p50 latency" value={formatMs(total.p50_latency_ms)} />
        <Kpi label="p95 latency" value={formatMs(total.p95_latency_ms)} />
        <Kpi label="LLM tokens" value={formatInt(total.tokens)} />
        <Kpi label="Estimated cost" value={formatUsd(total.cost_usd)} />
      </section>

      <div className="grid-2">
        <section className="panel" aria-labelledby="req-heading">
          <h2 id="req-heading">Requests per day</h2>
          <BarChart
            labels={labels}
            values={rows.map((r) => r?.requests ?? 0)}
            name="Requests"
            format={(n) => formatInt(n)}
          />
        </section>
        <section className="panel" aria-labelledby="cost-heading">
          <h2 id="cost-heading">Estimated LLM cost per day</h2>
          <BarChart
            labels={labels}
            values={rows.map((r) => r?.cost_usd ?? 0)}
            name="Cost"
            format={formatUsd}
          />
        </section>
      </div>

      <section className="panel" aria-labelledby="lat-heading">
        <h2 id="lat-heading">Latency per day</h2>
        <LineChart
          title="p50 and p95 latency per day"
          labels={labels}
          format={formatMs}
          series={[
            { name: "p50", color: "var(--series-1)", values: rows.map((r) => r?.p50_latency_ms ?? null) },
            { name: "p95", color: "var(--series-2)", values: rows.map((r) => r?.p95_latency_ms ?? null) },
          ]}
        />
        <details>
          <summary>Show the daily numbers as a table</summary>
          <DailyTable days={days} rows={rows} />
        </details>
      </section>

      <section className="panel" aria-labelledby="endpoint-heading">
        <h2 id="endpoint-heading">By endpoint</h2>
        <StatsTable rows={stats.by_endpoint} keyLabel="Endpoint" keyOf={(r) => r.endpoint ?? ""} />
      </section>
    </>
  );
}

interface KpiProps {
  label: string;
  value: string;
  isHero?: boolean;
  badge?: { tone: string; text: string };
}

function Kpi({ label, value, isHero, badge }: KpiProps) {
  return (
    <div className={`kpi${isHero ? " hero" : ""}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {badge && <span className={`badge ${badge.tone}`}>{badge.text}</span>}
    </div>
  );
}

function DailyTable({ days, rows }: { days: string[]; rows: (StatsRow | undefined)[] }) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Day (UTC)</th>
            <th className="num">Requests</th>
            <th className="num">Errors</th>
            <th className="num">p50</th>
            <th className="num">p95</th>
            <th className="num">Cost</th>
          </tr>
        </thead>
        <tbody>
          {days.map((day, i) => (
            <tr key={day}>
              <td>{day}</td>
              <td className="num">{formatInt(rows[i]?.requests ?? 0)}</td>
              <td className="num">{formatInt(rows[i]?.errors ?? 0)}</td>
              <td className="num">{formatMs(rows[i]?.p50_latency_ms)}</td>
              <td className="num">{formatMs(rows[i]?.p95_latency_ms)}</td>
              <td className="num">{formatUsd(rows[i]?.cost_usd ?? 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

interface StatsTableProps {
  rows: StatsRow[];
  keyLabel: string;
  keyOf: (row: StatsRow) => string;
}

function StatsTable({ rows, keyLabel, keyOf }: StatsTableProps) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>{keyLabel}</th>
            <th className="num">Requests</th>
            <th className="num">Error rate</th>
            <th className="num">p50</th>
            <th className="num">p95</th>
            <th className="num">Tokens</th>
            <th className="num">Cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={keyOf(row)}>
              <td className="mono">{keyOf(row)}</td>
              <td className="num">{formatInt(row.requests)}</td>
              <td className="num">{formatPct(row.error_rate)}</td>
              <td className="num">{formatMs(row.p50_latency_ms)}</td>
              <td className="num">{formatMs(row.p95_latency_ms)}</td>
              <td className="num">{formatInt(row.tokens)}</td>
              <td className="num">{formatUsd(row.cost_usd)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RecentTraces({ traces }: { traces: Trace[] }) {
  return (
    <section className="panel" aria-labelledby="traces-heading">
      <h2 id="traces-heading">Recent requests</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>When</th>
              <th>Endpoint</th>
              <th>Question</th>
              <th>Status</th>
              <th className="num">Latency</th>
              <th className="num">LLM calls</th>
              <th className="num">Tokens</th>
              <th className="num">Cost</th>
            </tr>
          </thead>
          <tbody>
            {traces.map((t) => (
              <tr key={t.id}>
                <td className="mono">{new Date(t.created_at).toLocaleString()}</td>
                <td className="mono">{t.endpoint}</td>
                <td title={t.question}>
                  {t.question.length > 70 ? `${t.question.slice(0, 70)}…` : t.question}
                  {t.steps.length > 0 && <div className="muted">{t.steps.length} tool steps</div>}
                </td>
                <td>
                  <span className={`badge ${t.status === "ok" ? "good" : "critical"}`}>
                    {t.status === "ok" ? "ok" : (t.error ?? "error")}
                  </span>
                </td>
                <td className="num">{formatMs(t.latency_ms)}</td>
                <td className="num">{t.llm_calls}</td>
                <td className="num">{formatInt(t.input_tokens + t.output_tokens)}</td>
                <td className="num">{formatUsd(t.cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
