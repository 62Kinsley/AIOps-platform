// Charts in plain SVG and CSS, after the dataviz specs: thin bars (<= 24 px) with a
// rounded data end and a square baseline end, a 2 px surface gap between adjacent bars,
// hairline grid, a legend for two or more series, a hover tooltip, and a table view.

import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

export const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

export function StatTile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}

/** A card with a title, a note, and a chart that can be switched to its table. */
export function ChartCard(props: {
  title: string;
  note?: ReactNode;
  chart: ReactNode;
  table: ReactNode;
  busy?: boolean;
}) {
  const [asTable, setAsTable] = useState(false);
  return (
    <section className={`card${props.busy ? " loading" : ""}`}>
      <div className="card-head">
        <div>
          <h2>{props.title}</h2>
          {props.note && <p className="note">{props.note}</p>}
        </div>
        <button className="link-button" onClick={() => setAsTable(!asTable)}>
          {asTable ? "Chart" : "Table"}
        </button>
      </div>
      {asTable ? <div className="table-wrap">{props.table}</div> : props.chart}
    </section>
  );
}

export interface Bar {
  key: string;
  label: string;
  value: number | null;
  muted?: boolean;
}

/** One measure, one bar per row: a label, the bar, and its value at the tip. */
export function HBars(props: {
  title?: string;
  bars: Bar[];
  max?: number;
  format: (value: number | null) => string;
}) {
  const max = props.max ?? Math.max(...props.bars.map((b) => b.value ?? 0), 1e-9);
  return (
    <div>
      {props.title && <p className="panel-title">{props.title}</p>}
      <div className="hbars" role="list">
        {props.bars.map((bar) => (
          <div
            key={bar.key}
            className="hbars-row"
            role="listitem"
            tabIndex={0}
            aria-label={`${bar.label}: ${props.format(bar.value)}`}
          >
            <span className="hbars-label" title={bar.label}>
              {bar.label}
            </span>
            <span className="hbars-track">
              {bar.value !== null && (
                <div
                  className={`hbars-bar${bar.muted ? " muted" : ""}`}
                  style={{ width: `${Math.max(0, Math.min(1, bar.value / max)) * 100}%` }}
                />
              )}
            </span>
            <span className="hbars-value">{props.format(bar.value)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(600);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(element);
    setWidth(element.getBoundingClientRect().width);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

export interface Series {
  key: string;
  label: string;
  values: (number | null)[]; // one per category
}

/** Grouped columns on a 0-1 scale: categories along x, up to four series side by side. */
export function GroupedColumns(props: {
  categories: string[];
  categoryLabels?: string[];
  series: Series[];
  format: (value: number | null) => string;
  height?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ x: number; y: number; text: ReactNode } | null>(null);
  const height = props.height ?? 220;
  const margin = { top: 8, right: 8, bottom: 40, left: 40 };
  const plotW = Math.max(width - margin.left - margin.right, 100);
  const plotH = height - margin.top - margin.bottom;
  const n = props.series.length;
  const band = plotW / Math.max(props.categories.length, 1);
  const gap = 2;
  const barW = Math.max(4, Math.min(24, (band * 0.7 - gap * (n - 1)) / Math.max(n, 1)));
  const groupW = n * barW + (n - 1) * gap;
  const y = (v: number) => margin.top + plotH * (1 - v);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="chart" ref={ref} onPointerLeave={() => setHover(null)}>
      {n > 1 && (
        <div className="legend">
          {props.series.map((s, i) => (
            <span key={s.key}>
              <span className="swatch" style={{ background: SERIES[i] }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
      <svg width={width} height={height} role="img" aria-label="grouped column chart">
        <g className="axis">
          {ticks.map((t) => (
            <g key={t}>
              <line
                x1={margin.left}
                x2={margin.left + plotW}
                y1={y(t)}
                y2={y(t)}
                stroke={t === 0 ? "var(--baseline)" : "var(--grid)"}
                strokeWidth={1}
                shapeRendering="crispEdges"
              />
              <text x={margin.left - 8} y={y(t) + 4} textAnchor="end">
                {props.format(t)}
              </text>
            </g>
          ))}
          {props.categories.map((c, ci) => (
            <text
              key={c}
              x={margin.left + band * ci + band / 2}
              y={height - margin.bottom + 18}
              textAnchor="middle"
            >
              {props.categoryLabels?.[ci] ?? c}
            </text>
          ))}
        </g>
        {props.categories.map((c, ci) =>
          props.series.map((s, si) => {
            const value = s.values[ci];
            if (value === null || value === undefined) return null;
            const x = margin.left + band * ci + (band - groupW) / 2 + si * (barW + gap);
            const top = y(value);
            const h = Math.max(0, y(0) - top);
            const r = Math.min(4, h, barW / 2);
            // rounded at the data end (top), square at the baseline
            const path = `M${x},${y(0)} V${top + r} Q${x},${top} ${x + r},${top} H${x + barW - r} Q${
              x + barW
            },${top} ${x + barW},${top + r} V${y(0)} Z`;
            const text = (
              <>
                <strong>{props.format(value)}</strong> {s.label}
                <br />
                <span className="note">{props.categoryLabels?.[ci] ?? c}</span>
              </>
            );
            return (
              <g key={`${c}-${s.key}`}>
                <path d={path} fill={SERIES[si]} />
                {/* the hit target: the whole slot of the bar, taller than the bar itself */}
                <rect
                  x={x - gap / 2}
                  y={margin.top}
                  width={barW + gap}
                  height={plotH}
                  fill="transparent"
                  tabIndex={0}
                  aria-label={`${s.label}, ${c}: ${props.format(value)}`}
                  onPointerMove={(e) => {
                    const box = ref.current!.getBoundingClientRect();
                    setHover({ x: e.clientX - box.left + 12, y: e.clientY - box.top - 12, text });
                  }}
                  onFocus={() => setHover({ x: x + barW + 8, y: top, text })}
                  onBlur={() => setHover(null)}
                />
              </g>
            );
          }),
        )}
      </svg>
      {hover && (
        <div
          className="tooltip"
          style={{ left: Math.min(hover.x, width - 160), top: Math.max(0, hover.y - 40) }}
        >
          {hover.text}
        </div>
      )}
    </div>
  );
}

export interface Column<T> {
  key: string;
  title: string;
  numeric?: boolean;
  render: (row: T) => ReactNode;
}

export function DataTable<T>(props: { columns: Column<T>[]; rows: T[]; rowKey: (row: T) => string }) {
  return (
    <table>
      <thead>
        <tr>
          {props.columns.map((c) => (
            <th key={c.key} className={c.numeric ? "num" : undefined}>
              {c.title}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {props.rows.map((row) => (
          <tr key={props.rowKey(row)}>
            {props.columns.map((c) => (
              <td key={c.key} className={c.numeric ? "num" : undefined}>
                {c.render(row)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** ✓ or ✗ with a word: a status never shown by color alone. */
export function Outcome({ right, label }: { right: boolean | null | undefined; label?: string }) {
  if (right === null || right === undefined) return <span className="note">–</span>;
  return (
    <span className={right ? "ok" : "bad"}>
      <span className="mark" aria-hidden>
        {right ? "✓" : "✗"}
      </span>{" "}
      {label ?? (right ? "right" : "wrong")}
    </span>
  );
}
