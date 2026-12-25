import { useId, type ReactNode } from 'react';
import type { Domain, PlotScale } from '../../ui';
import styles from './parts.module.css';

export type Tick = { at: number; label: string };

const VIEW = { width: 300, left: 40, right: 8, top: 8, bottom: 32 };
const round = (value: number) => Math.round(value * 1000) / 1000;

export const evenTicks = (values: number[]): Tick[] => values.map(at => ({ at, label: String(at) }));

/** A plot for half of the demo's width, or for a phone, where the kit's Plot would shrink its labels to 6px. */
export function SmallPlot({ title, xDomain, yDomain, xTicks, yTicks, xLabel, yLabel, height = 260, children }: {
  title: string; xDomain: Domain; yDomain: Domain; xTicks: Tick[]; yTicks: Tick[]; xLabel?: string; yLabel?: string; height?: number;
  children(scale: PlotScale): ReactNode;
}) {
  const id = useId().replaceAll(':', '');
  const left = yTicks.length || yLabel ? VIEW.left : VIEW.right;
  const width = VIEW.width - left - VIEW.right;
  const innerHeight = height - VIEW.top - (xTicks.length || xLabel ? VIEW.bottom : VIEW.top);
  const bottom = VIEW.top + innerHeight;
  const scale: PlotScale = {
    left, top: VIEW.top, width, height: innerHeight,
    x: value => round(left + (value - xDomain[0]) / (xDomain[1] - xDomain[0]) * width),
    y: value => round(VIEW.top + (yDomain[1] - value) / (yDomain[1] - yDomain[0]) * innerHeight),
  };
  return (
    <svg className={styles.plot} viewBox={`0 0 ${VIEW.width} ${height}`} role="img" aria-label={title}>
      <defs><clipPath id={id}><rect x={left} y={VIEW.top} width={width} height={innerHeight} /></clipPath></defs>
      <g className={styles.grid}>
        {xTicks.map(({ at }) => <line key={`x${at}`} x1={scale.x(at)} x2={scale.x(at)} y1={VIEW.top} y2={bottom} />)}
        {yTicks.map(({ at }) => <line key={`y${at}`} x1={left} x2={left + width} y1={scale.y(at)} y2={scale.y(at)} />)}
      </g>
      <g clipPath={`url(#${id})`}>{children(scale)}</g>
      <rect className={styles.frame} x={left} y={VIEW.top} width={width} height={innerHeight} />
      {xTicks.map(({ at, label }) => <text key={`x${at}`} x={scale.x(at)} y={bottom + 12} textAnchor="middle">{label}</text>)}
      {yTicks.map(({ at, label }) => <text key={`y${at}`} x={left - 4} y={scale.y(at) + 3.5} textAnchor="end">{label}</text>)}
      {xLabel && <text x={left + width / 2} y={height - 5} textAnchor="middle">{xLabel}</text>}
      {yLabel && <text transform={`translate(10 ${VIEW.top + innerHeight / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>}
    </svg>
  );
}

/** A label inside the plot area. */
export function PlotLabel({ x, y, children }: { x: number; y: number; children: ReactNode }) {
  return <text className={styles.inside} x={x} y={y}>{children}</text>;
}

export function Line({ scale, points, color, dashed, width = 1.8 }: {
  scale: PlotScale; points: readonly (readonly [number, number])[]; color: string; dashed?: boolean; width?: number;
}) {
  return (
    <polyline points={points.map(([x, y]) => `${scale.x(x)},${scale.y(y)}`).join(' ')} fill="none" stroke={color}
      strokeWidth={width} strokeLinejoin="round" strokeDasharray={dashed ? '5 3.5' : undefined} />
  );
}

/** A matrix as an image: darker blue is larger, orange cells with a stroke are negative. */
export function PixelGrid({ title, values, peak }: { title: string; values: number[][]; peak: number }) {
  const columns = values[0].length;
  return (
    <svg className={styles.pixels} viewBox={`0 0 ${columns} ${values.length}`} role="img" aria-label={title} shapeRendering="crispEdges">
      {values.flatMap((row, y) => row.map((value, x) => {
        const strength = Math.round(Math.min(1, Math.abs(value) / peak) * 100);
        if (!strength) return null;
        const color = value < 0 ? 'var(--viz-orange)' : 'var(--viz-blue)';
        return (
          <g key={`${x} ${y}`}>
            <rect x={x} y={y} width={1} height={1} fill={`color-mix(in srgb, ${color} ${strength}%, var(--color-fd-background))`} />
            {value < 0 && strength >= 4 && <path d={`M${x + 0.25} ${y + 0.5}h0.5`} stroke="var(--color-fd-foreground)" strokeWidth={0.12} />}
          </g>
        );
      }))}
    </svg>
  );
}

export function Tiles({ children }: { children: ReactNode }) {
  return <div className={styles.tiles}>{children}</div>;
}

export function Tile({ caption, off, children }: { caption: string; off?: boolean; children: ReactNode }) {
  return <div className={styles.tile} data-off={off || undefined}>{children}<p className={styles.caption}>{caption}</p></div>;
}
