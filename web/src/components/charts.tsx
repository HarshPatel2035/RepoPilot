// Small hand-built SVG charts: one axis each, thin marks, recessive grid, hover tooltips.
import { type MouseEvent, useEffect, useRef, useState } from "react";

const HEIGHT = 190;
const MARGIN = { top: 14, right: 44, bottom: 26, left: 52 };
const TICKS = 4;
const MAX_BAR = 26;
const BAR_GAP = 2; // surface gap between adjacent bars
const RADIUS = 4; // rounded data end, square at the baseline

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

/** A round axis maximum, so gridlines land on readable numbers. */
export function niceMax(value: number): number {
  if (value <= 0) return 1;
  const magnitude = 10 ** Math.floor(Math.log10(value));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * magnitude >= value) ?? 10;
  return step * magnitude;
}

function labelEvery(count: number, innerWidth: number): number {
  return Math.max(1, Math.ceil(count / Math.max(1, Math.floor(innerWidth / 64))));
}

interface Tip {
  x: number;
  y: number;
  title: string;
  lines: string[];
}

function Tooltip({ tip }: { tip: Tip | null }) {
  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: tip.x, top: tip.y }} role="status">
      <strong>{tip.title}</strong>
      {tip.lines.map((line) => (
        <div key={line}>{line}</div>
      ))}
    </div>
  );
}

function Grid({ max, innerW, innerH, format }: GridProps) {
  return (
    <g>
      <g className="grid">
        {Array.from({ length: TICKS + 1 }, (_, i) => {
          const y = innerH - (innerH * i) / TICKS;
          return <line key={i} x1={0} x2={innerW} y1={y} y2={y} />;
        })}
      </g>
      <g className="axis">
        {Array.from({ length: TICKS + 1 }, (_, i) => (
          <text key={i} x={-8} y={innerH - (innerH * i) / TICKS} dy="0.32em" textAnchor="end">
            {format((max * i) / TICKS)}
          </text>
        ))}
      </g>
    </g>
  );
}

interface GridProps {
  max: number;
  innerW: number;
  innerH: number;
  format: (n: number) => string;
}

function XLabels({ labels, x, innerH, innerW }: XLabelsProps) {
  const every = labelEvery(labels.length, innerW);
  return (
    <g className="axis">
      {labels.map((label, i) =>
        // Count back from the newest day so it is always labelled and never collides.
        (labels.length - 1 - i) % every === 0 ? (
          <text key={label} x={x(i)} y={innerH + 18} textAnchor="middle">
            {label}
          </text>
        ) : null,
      )}
    </g>
  );
}

interface XLabelsProps {
  labels: string[];
  x: (i: number) => number;
  innerH: number;
  innerW: number;
}

function barPath(x: number, y: number, w: number, h: number): string {
  const r = Math.min(RADIUS, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

interface BarChartProps {
  labels: string[];
  values: number[];
  name: string;
  format: (n: number) => string;
  color?: string;
}

export function BarChart({ labels, values, name, format, color = "var(--series-1)" }: BarChartProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<Tip | null>(null);
  const innerW = Math.max(width - MARGIN.left - MARGIN.right, 40);
  const innerH = HEIGHT - MARGIN.top - MARGIN.bottom;
  const max = niceMax(Math.max(0, ...values));
  const band = innerW / Math.max(values.length, 1);
  const barW = Math.max(2, Math.min(MAX_BAR, band - BAR_GAP));
  const x = (i: number) => band * i + band / 2;

  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg height={HEIGHT} role="img" aria-label={`${name} per day, bar chart`}>
        <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
          <Grid max={max} innerW={innerW} innerH={innerH} format={format} />
          {values.map((v, i) => {
            const h = (v / max) * innerH;
            return h > 0 ? (
              <path key={i} d={barPath(x(i) - barW / 2, innerH - h, barW, h)} fill={color} />
            ) : null;
          })}
          {values.map((v, i) => (
            <rect
              key={`hit-${i}`}
              x={band * i}
              y={0}
              width={band}
              height={innerH}
              fill="transparent"
              onMouseEnter={() =>
                setTip({
                  x: MARGIN.left + x(i),
                  y: MARGIN.top + innerH - (v / max) * innerH,
                  title: labels[i],
                  lines: [`${name}: ${format(v)}`],
                })
              }
            />
          ))}
          <XLabels labels={labels} x={x} innerH={innerH} innerW={innerW} />
        </g>
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

export interface LineSeries {
  name: string;
  color: string;
  values: (number | null)[];
}

interface LineChartProps {
  labels: string[];
  series: LineSeries[];
  format: (n: number) => string;
  title: string;
}

export function LineChart({ labels, series, format, title }: LineChartProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const innerW = Math.max(width - MARGIN.left - MARGIN.right, 40);
  const innerH = HEIGHT - MARGIN.top - MARGIN.bottom;
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const max = niceMax(Math.max(0, ...all));
  const n = labels.length;
  const x = (i: number) => (n <= 1 ? innerW / 2 : (innerW * i) / (n - 1));
  const y = (v: number) => innerH - (v / max) * innerH;

  function path(values: (number | null)[]): string {
    let d = "";
    let pen = false;
    values.forEach((v, i) => {
      if (v == null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${x(i)},${y(v)} `;
      pen = true;
    });
    return d.trim();
  }

  function onMove(event: MouseEvent<SVGRectElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const i = n <= 1 ? 0 : Math.round(((event.clientX - box.left) / box.width) * (n - 1));
    setHover(Math.min(n - 1, Math.max(0, i)));
  }

  const tip: Tip | null =
    hover == null
      ? null
      : {
          x: MARGIN.left + x(hover),
          y: MARGIN.top + Math.min(...series.map((s) => y(s.values[hover] ?? 0))),
          title: labels[hover],
          lines: series.map((s) => {
            const v = s.values[hover];
            return `${s.name}: ${v == null ? "no requests" : format(v)}`;
          }),
        };

  return (
    <div className="chart" ref={ref} onMouseLeave={() => setHover(null)}>
      <div className="legend" aria-hidden="true">
        {series.map((s) => (
          <span key={s.name}>
            <i style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
      <svg height={HEIGHT} role="img" aria-label={`${title}, line chart`}>
        <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
          <Grid max={max} innerW={innerW} innerH={innerH} format={format} />
          {series.map((s) => (
            <path key={s.name} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={2} />
          ))}
          {series.map((s) =>
            s.values.map((v, i) =>
              v != null && (n === 1 || hover === i || isIsolated(s.values, i)) ? (
                <circle
                  key={`${s.name}-${i}`}
                  cx={x(i)}
                  cy={y(v)}
                  r={4}
                  fill={s.color}
                  stroke="var(--surface-1)"
                  strokeWidth={2}
                />
              ) : null,
            ),
          )}
          {series.map((s) => {
            const last = lastIndex(s.values);
            return last == null ? null : (
              <text
                key={`label-${s.name}`}
                className="direct-label"
                x={x(last) + 8}
                y={y(s.values[last] as number)}
                dy="0.32em"
              >
                {s.name}
              </text>
            );
          })}
          {hover != null && (
            <line
              x1={x(hover)}
              x2={x(hover)}
              y1={0}
              y2={innerH}
              stroke="var(--border-strong)"
              strokeDasharray="3 3"
            />
          )}
          <rect width={innerW} height={innerH} fill="transparent" onMouseMove={onMove} />
          <XLabels labels={labels} x={x} innerH={innerH} innerW={innerW} />
        </g>
      </svg>
      <Tooltip tip={tip} />
    </div>
  );
}

function lastIndex(values: (number | null)[]): number | null {
  for (let i = values.length - 1; i >= 0; i--) if (values[i] != null) return i;
  return null;
}

/** A point with no neighbours draws no line, so it needs a marker to be seen at all. */
function isIsolated(values: (number | null)[], i: number): boolean {
  return values[i - 1] == null && values[i + 1] == null;
}
