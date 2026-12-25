'use client';

import { useState, type ReactNode } from 'react';
import { Mark, RangeControl, SERIES } from '../../ui';
import styles from './manifold.module.css';
import type { Edge, Points } from './shared';

// Two plots fit next to each other, so the text is sized for half the width of the kit's Plot.
const WIDTH = 300;
const HEIGHT = 230;
const MARGIN = { side: 26, top: 18, bottom: 28 };

/** Sequential color of a position between 0 and 1. The theme tokens keep it readable in light and dark mode. */
export function rampColor(share: number) {
  const [from, to, part] = share < 0.5 ? [SERIES[0], SERIES[2], share * 2] : [SERIES[2], SERIES[4], share * 2 - 1];
  return `color-mix(in oklab, ${to} ${Math.round(part * 10) * 10}%, ${from})`;
}

/** Scales values to 0..1. */
export function toShares(values: number[]) {
  const low = Math.min(...values);
  const span = Math.max(...values) - low;
  return values.map(value => span > 1e-12 ? (value - low) / span : 0.5);
}

const LANDMARKS = 5;

/** The samples closest to five equally spaced positions, to follow the order without color. */
export function findLandmarks(shares: number[]) {
  return Array.from({ length: LANDMARKS }, (_, step) => {
    const target = step / (LANDMARKS - 1);
    const sample = shares.reduce((best, share, index) => Math.abs(share - target) < Math.abs(shares[best] - target) ? index : best, 0);
    return { sample, text: String(step + 1) };
  });
}

export function RampLegend({ from, to }: { from: string; to: string }) {
  return (
    <p className={styles.ramp}>
      <span>{from}</span>
      <i style={{ background: `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map(rampColor).join(', ')})` }} aria-hidden="true" />
      <span>{to}</span>
    </p>
  );
}

export type PanelProps = {
  title: string;
  points: Points;
  /** Fill of each point. */
  shares?: number[];
  /** Shape of each point, and its color where `shares` is not given. */
  series?: number[];
  /** Tooltip of each point. */
  describe?(index: number): string;
  labels?: { sample: number; text: string }[];
  edges?: Edge[];
  warnings?: Edge[];
  /** Points far from the viewer are drawn first and smaller. */
  depth?: number[];
  /** Half the width of the data range. Set it where the range must not change with the points. */
  extent?: number;
  /** Stretch each axis to the plot instead of keeping distances comparable. */
  stretch?: boolean;
  focus?: { sample: number; neighbors: number[] };
  xLabel?: string;
  yLabel?: string;
};

/** A scatter plot without ticks, for coordinates whose unit has no meaning. */
export function Panel({
  title, points, shares, series, describe, labels = [], edges = [], warnings = [], depth, extent, stretch, focus, xLabel, yLabel,
}: PanelProps) {
  const range = (axis: number) => {
    if (extent) return { middle: 0, half: extent };
    const values = points.map(point => point[axis]);
    const low = Math.min(...values);
    const high = Math.max(...values);
    return { middle: (low + high) / 2, half: Math.max((high - low) / 2, 1e-9) };
  };
  const xRange = range(0);
  const yRange = range(1);
  const innerWidth = WIDTH - 2 * MARGIN.side;
  const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const shared = Math.min(innerWidth / 2 / xRange.half, innerHeight / 2 / yRange.half);
  const xUnit = stretch ? innerWidth / 2 / xRange.half : shared;
  const yUnit = stretch ? innerHeight / 2 / yRange.half : shared;
  const round = (value: number) => Math.round(value * 10) / 10;
  const placed = points.map(point => [
    round(WIDTH / 2 + (point[0] - xRange.middle) * xUnit),
    round(MARGIN.top + innerHeight / 2 - (point[1] - yRange.middle) * yUnit),
  ]);
  const near = depth && toShares(depth);
  const order = points.map((_, index) => index);
  if (near) order.sort((a, b) => near[a] - near[b]);
  const path = (list: Edge[]) => list.map(([a, b]) => `M${placed[a].join(' ')}L${placed[b].join(' ')}`).join('');

  return (
    <svg className={styles.panel} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={title}>
      {edges.length > 0 && <path d={path(edges)} className={styles.edges} />}
      {warnings.length > 0 && <path d={path(warnings)} className={styles.warning} />}
      {focus && <path d={path(focus.neighbors.map(other => [focus.sample, other]))} className={styles.focus} />}
      {order.map(index => {
        const [x, y] = placed[index];
        const size = near ? 2 + 1.7 * near[index] : 3.2;
        return shares
          ? (
            <g key={index} transform={`translate(${x} ${y})`} fill={rampColor(shares[index])} stroke="var(--color-fd-background)" strokeWidth={0.6}>
              {series?.[index] ? <path d={`M0 ${-size * 1.5}L${size * 1.5} 0 0 ${size * 1.5} ${-size * 1.5} 0Z`} /> : <circle r={size} />}
              {describe && <title>{describe(index)}</title>}
            </g>
          )
          : <Mark key={index} x={x} y={y} series={series?.[index] ?? 0} size={size} title={describe?.(index)} />;
      })}
      {focus && <circle cx={placed[focus.sample][0]} cy={placed[focus.sample][1]} r={7.5} className={styles.focus} />}
      {labels.map(({ sample, text }) => {
        const [x, y] = placed[sample];
        // Keeps the label of a point at the upper edge inside the picture.
        return <text key={text} x={x} y={Math.max(13, y - 6)} textAnchor="middle" className={styles.label}>{text}</text>;
      })}
      {xLabel && <text x={WIDTH / 2} y={HEIGHT - 6} textAnchor="middle" className={styles.text}>{xLabel}</text>}
      {yLabel && <text transform={`translate(11 ${HEIGHT / 2}) rotate(-90)`} textAnchor="middle" className={styles.text}>{yLabel}</text>}
    </svg>
  );
}

const TILT = 14 * Math.PI / 180;

/** Orthographic view of 3D points. The third coordinate points up, and the picture turns around it. */
export function Scene({ X, initialAngle = 20, children, ...panel }: Omit<PanelProps, 'points' | 'depth' | 'extent'> & {
  X: Points; initialAngle?: number; children?: ReactNode;
}) {
  const [degrees, setDegrees] = useState(initialAngle);
  const angle = degrees * Math.PI / 180;
  const center = [0, 1, 2].map(axis => X.reduce((sum, row) => sum + row[axis], 0) / X.length);
  const centered = X.map(row => row.map((value, axis) => value - center[axis]));
  // Fixed for every angle, so that turning does not zoom.
  const extent = Math.max(...centered.map(([x, y, z]) => Math.max(Math.hypot(x, y), Math.abs(z) * Math.cos(TILT) + Math.hypot(x, y) * Math.sin(TILT))));
  const turned = centered.map(([x, y, z]) => {
    const away = -x * Math.sin(angle) + y * Math.cos(angle);
    return { point: [x * Math.cos(angle) + y * Math.sin(angle), z * Math.cos(TILT) + away * Math.sin(TILT)], near: -away };
  });
  return (
    <>
      <Panel {...panel} points={turned.map(({ point }) => point)} depth={turned.map(({ near }) => near)} extent={extent} />
      {children}
      <RangeControl label="Turn the view" value={degrees} min={-90} max={90} step={5} format={value => `${value}°`} onChange={setDegrees} />
    </>
  );
}
