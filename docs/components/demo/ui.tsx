'use client';

import { useEffect, useId, useRef, useState, type FormEvent, type MouseEvent, type ReactNode } from 'react';
import styles from './demo.module.css';

/** Categorical colors that follow the theme. Pair them with a shape or a label, never color alone. */
export const SERIES = ['#236a9d', '#c65f46', '#378665', '#9a6ab1', '#a5690f', '#327f89', '#b65a78', '#6d7f35']
  .map((light, index) => `var(--viz-series-${index + 1}, ${light})`);
export const NOISE = 'var(--viz-noise)';

/** toFixed without a negative zero, and with a dash for missing values. */
export function fixed(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const text = value.toFixed(digits);
  return Number(text) === 0 ? text.replace('-', '') : text;
}

/** Controls on top, then the output. `pending` dims stale output instead of removing it. */
export function DemoLayout({ controls, hint, error, pending, children }: {
  controls?: ReactNode; hint?: ReactNode; error?: string | null; pending?: boolean; children: ReactNode;
}) {
  return (
    <div className={styles.layout}>
      {controls && <div className={styles.controls}>{controls}</div>}
      {hint && <p className={styles.hint}>{hint}</p>}
      {error && <p className={styles.error} role="alert">{error}</p>}
      <div className={styles.output} data-pending={pending || undefined} aria-busy={pending || undefined}>{children}</div>
    </div>
  );
}

/** Turns a `{ id: 'Label' }` record into the options of a SelectControl. */
export const toOptions = <Key extends string>(names: Record<Key, string>) =>
  (Object.entries(names) as [Key, string][]).map(([value, label]) => ({ value, label }));

export function SelectControl<Value extends string>({ label, value, options, onChange }: {
  label: string; value: Value; options: readonly { value: Value; label: string }[]; onChange(value: NoInfer<Value>): void;
}) {
  return (
    <label className={styles.control}>
      <span>{label}</span>
      <select value={value} onChange={event => onChange(event.target.value as Value)}>
        {options.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}
      </select>
    </label>
  );
}

export function RangeControl({ label, value, min, max, step = 1, format = String, onChange }: {
  label: string; value: number; min: number; max: number; step?: number; format?: (value: number) => string; onChange(value: number): void;
}) {
  const id = useId();
  return (
    <div className={styles.control}>
      <div className={styles.rangeHeading}><label htmlFor={id}>{label}</label><output htmlFor={id}>{format(value)}</output></div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-valuetext={format(value)}
        onChange={event => onChange(Number(event.target.value))} />
    </div>
  );
}

export function CheckControl({ label, checked, onChange }: { label: string; checked: boolean; onChange(checked: boolean): void }) {
  return (
    <label className={styles.check}>
      <input type="checkbox" checked={checked} onChange={event => onChange(event.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

export function Button({ children, onClick, disabled, pressed }: {
  children: ReactNode; onClick(): void; disabled?: boolean; pressed?: boolean;
}) {
  return <button type="button" className={styles.button} onClick={onClick} disabled={disabled} aria-pressed={pressed}>{children}</button>;
}

export function ButtonRow({ children }: { children: ReactNode }) {
  return <div className={styles.buttonRow}>{children}</div>;
}

/** Pass live={false} while an animation changes the values, or a screen reader has to read out every step. */
export function Metrics({ items, live = true }: { items: { label: string; value: ReactNode; note?: string }[]; live?: boolean }) {
  return (
    <dl className={styles.metrics} aria-live={live ? 'polite' : 'off'}>
      {items.map(({ label, value, note }) => (
        <div key={label}><dt>{label}</dt><dd>{value}{note && <small> {note}</small>}</dd></div>
      ))}
    </dl>
  );
}

export function Card({ title, children }: { title?: string; children: ReactNode }) {
  return <div className={styles.card}>{title && <p className={styles.cardTitle}>{title}</p>}{children}</div>;
}

/** Two cards side by side where the container is wide enough. */
export function Columns({ children }: { children: ReactNode }) {
  return <div className={styles.columns}>{children}</div>;
}

export type LegendItem = { label: string; color?: string; shape?: 'circle' | 'diamond' | 'square' | 'line' | 'dashed' | 'ring' };
export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <ul className={styles.legend}>
      {items.map(({ label, color, shape = 'circle' }) => (
        <li key={label}>{color && <i data-shape={shape} style={{ color }} aria-hidden="true" />}{label}</li>
      ))}
    </ul>
  );
}

export type Domain = readonly [number, number];
export type PlotScale = { x(value: number): number; y(value: number): number; width: number; height: number; left: number; top: number };

const VIEW = { width: 560, left: 44, right: 12, top: 12, bottom: 38 };

/** Width of an element in CSS pixels, so that an SVG can use it as viewBox width and keep its text at full size on phones. */
export function useWidth<E extends Element>(initial: number, min = 240, max = 760) {
  const ref = useRef<E>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(Math.round(Math.max(min, Math.min(max, entry.contentRect.width))));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [min, max]);
  return [ref, width] as const;
}

function ticksFor([low, high]: Domain, count: number) {
  const span = high - low;
  if (!(span > 0)) return [low];
  const rough = span / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map(factor => factor * power).find(candidate => candidate >= rough)!;
  const ticks: number[] = [];
  // Counting in steps keeps rounding errors from adding up, which would label zero as -2.8e-17.
  for (let index = Math.ceil(low / step - 1e-9); index * step <= high + step * 1e-9; index++) ticks.push(Number((index * step).toPrecision(12)) + 0);
  return ticks;
}

/** An SVG plot with axes. `children` draws marks with the given scale; `onPick` makes the plot area clickable. */
export function Plot({ title, xDomain, yDomain, xLabel, yLabel, height = 360, onPick, children }: {
  title: string; xDomain: Domain; yDomain: Domain; xLabel?: string; yLabel?: string; height?: number;
  onPick?(x: number, y: number): void; children(scale: PlotScale): ReactNode;
}) {
  const id = useId().replaceAll(':', '');
  const [ref, viewWidth] = useWidth<SVGSVGElement>(VIEW.width);
  const width = viewWidth - VIEW.left - VIEW.right;
  const innerHeight = height - VIEW.top - VIEW.bottom;
  // Rounded so that Node.js and the browser print the same attribute.
  const round = (value: number) => Math.round(value * 1000) / 1000;
  const scale: PlotScale = {
    left: VIEW.left, top: VIEW.top, width, height: innerHeight,
    x: value => round(VIEW.left + (value - xDomain[0]) / (xDomain[1] - xDomain[0]) * width),
    y: value => round(VIEW.top + (yDomain[1] - value) / (yDomain[1] - yDomain[0]) * innerHeight),
  };

  function pick(event: MouseEvent<SVGRectElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    onPick?.(
      xDomain[0] + (event.clientX - bounds.left) / bounds.width * (xDomain[1] - xDomain[0]),
      yDomain[1] - (event.clientY - bounds.top) / bounds.height * (yDomain[1] - yDomain[0]),
    );
  }

  return (
    <svg ref={ref} className={styles.plot} viewBox={`0 0 ${viewWidth} ${height}`} role="img" aria-label={title}>
      <defs><clipPath id={id}><rect x={VIEW.left} y={VIEW.top} width={width} height={innerHeight} /></clipPath></defs>
      <g className={styles.grid}>
        {ticksFor(xDomain, 6).map(tick => <line key={`x${tick}`} x1={scale.x(tick)} x2={scale.x(tick)} y1={VIEW.top} y2={VIEW.top + innerHeight} />)}
        {ticksFor(yDomain, 5).map(tick => <line key={`y${tick}`} x1={VIEW.left} x2={VIEW.left + width} y1={scale.y(tick)} y2={scale.y(tick)} />)}
      </g>
      <g clipPath={`url(#${id})`}>{children(scale)}</g>
      <rect x={VIEW.left} y={VIEW.top} width={width} height={innerHeight} className={styles.plotArea}
        onClick={onPick && pick} style={onPick ? { cursor: 'crosshair' } : { pointerEvents: 'none' }} />
      <g className={styles.axis}>
        {ticksFor(xDomain, 6).map(tick => <text key={`x${tick}`} x={scale.x(tick)} y={VIEW.top + innerHeight + 14} textAnchor="middle">{tick}</text>)}
        {ticksFor(yDomain, 5).map(tick => <text key={`y${tick}`} x={VIEW.left - 6} y={scale.y(tick) + 4} textAnchor="end">{tick}</text>)}
        {xLabel && <text x={VIEW.left + width / 2} y={height - 6} textAnchor="middle">{xLabel}</text>}
        {yLabel && <text transform={`translate(11 ${VIEW.top + innerHeight / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>}
      </g>
    </svg>
  );
}

/** A mark whose shape changes with the series index, so groups differ without color. */
export function Mark({ x, y, series, size = 4, hollow, title }: {
  x: number; y: number; series: number; size?: number; hollow?: boolean; title?: string;
}) {
  const color = series < 0 ? NOISE : SERIES[series % SERIES.length];
  const paint = {
    fill: hollow ? 'var(--color-fd-background)' : color,
    stroke: hollow ? color : 'var(--color-fd-background)',
    strokeWidth: hollow ? 1.8 : 0.8,
  };
  const s = size;
  const shapes = [
    <circle r={s} {...paint} key="c" />,
    <path d={`M0 ${-s * 1.3}L${s * 1.3} 0 0 ${s * 1.3} ${-s * 1.3} 0Z`} {...paint} key="d" />,
    <rect x={-s * 0.9} y={-s * 0.9} width={s * 1.8} height={s * 1.8} {...paint} key="s" />,
    <path d={`M0 ${-s * 1.2}L${s * 1.2} ${s}H${-s * 1.2}Z`} {...paint} key="t" />,
  ];
  return (
    <g transform={`translate(${x} ${y})`}>
      {series < 0
        ? <path d={`M${-s * 0.8} ${-s * 0.8}L${s * 0.8} ${s * 0.8}M${s * 0.8} ${-s * 0.8}L${-s * 0.8} ${s * 0.8}`} stroke={color} strokeWidth={1.6} />
        : shapes[series % shapes.length]}
      {title && <title>{title}</title>}
    </g>
  );
}

/** Keyboard alternative to clicking a plot. Every plot with `onPick` needs one. */
export function CoordinateForm({ xDomain, yDomain, xLabel = 'x', yLabel = 'y', disabled, onAdd }: {
  xDomain: Domain; yDomain: Domain; xLabel?: string; yLabel?: string; disabled?: boolean; onAdd(x: number, y: number): void;
}) {
  const [values, setValues] = useState({ x: '0', y: '0' });
  function submit(event: FormEvent) {
    event.preventDefault();
    onAdd(Number(values.x), Number(values.y));
  }
  return (
    <details className={styles.coordinates}>
      <summary>Enter coordinates</summary>
      <form onSubmit={submit}>
        <label>{xLabel}<input type="number" min={xDomain[0]} max={xDomain[1]} step="any" required value={values.x}
          onChange={event => setValues({ ...values, x: event.target.value })} /></label>
        <label>{yLabel}<input type="number" min={yDomain[0]} max={yDomain[1]} step="any" required value={values.y}
          onChange={event => setValues({ ...values, y: event.target.value })} /></label>
        <button type="submit" className={styles.button} disabled={disabled}>Add point</button>
      </form>
    </details>
  );
}

export function DataTable({ caption, columns, rows }: { caption: string; columns: string[]; rows: ReactNode[][] }) {
  return (
    <div className={styles.tableWrap} tabIndex={0} role="region" aria-label={caption}>
      <table className={styles.table}>
        <thead><tr>{columns.map(column => <th scope="col" key={column}>{column}</th>)}</tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

/** A matrix as a table with shaded cells. Values stay readable text. */
export function Heatmap({ caption, columns, rows, format = value => String(value) }: {
  caption: string; columns: string[]; rows: { label: string; values: number[] }[]; format?(value: number): string;
}) {
  const largest = Math.max(1e-12, ...rows.flatMap(row => row.values.map(Math.abs)));
  return (
    <div className={styles.tableWrap} tabIndex={0} role="region" aria-label={caption}>
      <table className={styles.heatmap}>
        <thead><tr><th scope="col"><span className={styles.srOnly}>Row</span></th>{columns.map((column, index) => <th scope="col" key={index}>{column}</th>)}</tr></thead>
        <tbody>{rows.map((row, index) => (
          <tr key={index}>
            <th scope="row">{row.label}</th>
            {row.values.map((value, column) => {
              const strength = Math.round(Math.abs(value) / largest * 70);
              const color = value < 0 ? 'var(--viz-orange)' : 'var(--viz-blue)';
              return <td key={column} style={{ background: `color-mix(in srgb, ${color} ${strength / 2}%, transparent)` }}>{format(value)}</td>;
            })}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export { styles as demoStyles };

/**
 * Colored regions of a predicted grid (top row first, see gridPoints), one path per label.
 * `fills` maps a label to its color; labels without one stay unpainted.
 */
export function Regions({ scale, grid, columns, rows, fills }: {
  scale: PlotScale; grid: ArrayLike<number>; columns: number; rows: number; fills: Record<number, string>;
}) {
  return (
    <g transform={`translate(${scale.left} ${scale.top}) scale(${scale.width / columns} ${scale.height / rows})`} shapeRendering="crispEdges">
      {Object.entries(fills).map(([key, fill]) => {
        const label = Number(key);
        let path = '';
        for (let row = 0; row < rows; row++) {
          for (let column = 0; column < columns; column++) {
            if (grid[row * columns + column] !== label) continue;
            const start = column;
            while (column < columns && grid[row * columns + column] === label) column++;
            path += `M${start} ${row}H${column}v1H${start}Z`;
          }
        }
        return <path key={key} d={path} fill={`color-mix(in srgb, ${fill} 20%, var(--color-fd-background))`} />;
      })}
    </g>
  );
}

/** The contour (x - mean)' covariance^-1 (x - mean) = radius^2 of a 2D Gaussian. */
export function Ellipse({ scale, mean, covariance, radius, color, dashed }: {
  scale: PlotScale; mean: number[]; covariance: number[][]; radius: number; color: string; dashed?: boolean;
}) {
  const [[a, b], [, c]] = covariance;
  // Cholesky factor maps the unit circle to the ellipse.
  const l11 = Math.sqrt(Math.max(a, 0));
  const l21 = l11 > 0 ? b / l11 : 0;
  const l22 = Math.sqrt(Math.max(c - l21 * l21, 0));
  const points = Array.from({ length: 73 }, (_, index) => {
    const angle = index / 72 * 2 * Math.PI;
    const u = radius * Math.cos(angle);
    const v = radius * Math.sin(angle);
    return `${scale.x(mean[0] + l11 * u)},${scale.y(mean[1] + l21 * u + l22 * v)}`;
  });
  return <polyline points={points.join(' ')} fill="none" stroke={color} strokeWidth={2} strokeDasharray={dashed ? '6 4' : undefined} />;
}
