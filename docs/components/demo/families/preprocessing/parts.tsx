import type { ReactNode } from 'react';
import { demoStyles, Mark, type Domain, type PlotScale } from '../../ui';

export const percent = (value: number) => `${Math.round(value * 100)}%`;

/** A domain around zero that holds every value and is not smaller than `least` on each side. */
export function around(values: number[], least: number): Domain {
  const reach = Math.max(least, ...values.map(value => Math.abs(value) * 1.05));
  return [-reach, reach];
}

export function Curve({ scale, x, y, color, dashed, width = 2 }: {
  scale: PlotScale; x: readonly number[]; y: readonly number[]; color: string; dashed?: boolean; width?: number;
}) {
  return (
    <polyline points={x.map((value, index) => `${scale.x(value)},${scale.y(y[index])}`).join(' ')}
      fill="none" stroke={color} strokeWidth={width} strokeDasharray={dashed ? '6 4' : undefined} />
  );
}

/** A vertical line over the full height of a plot. */
export function Marker({ scale, x, color, dashed }: { scale: PlotScale; x: number; color: string; dashed?: boolean }) {
  return (
    <line x1={scale.x(x)} x2={scale.x(x)} y1={scale.top} y2={scale.top + scale.height}
      stroke={color} strokeWidth={2} strokeDasharray={dashed ? '6 4' : undefined} />
  );
}

/** Height of the highest stack that Dots draws, for the y domain. */
export function tallestStack(values: number[]) {
  const counts = new Map<number, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return Math.max(1, ...counts.values());
}

/** One dot per item, stacked where values are equal. The y domain counts items. */
export function Dots({ scale, items }: { scale: PlotScale; items: { value: number; series?: number; hollow?: boolean }[] }) {
  const counts = new Map<number, number>();
  const size = Math.min(5, (scale.y(0) - scale.y(1)) / 2);
  return items.map(({ value, series = 0, hollow }, index) => {
    const level = counts.get(value) ?? 0;
    counts.set(value, level + 1);
    return <Mark key={index} x={scale.x(value)} y={scale.y(level + 0.5)} series={series} size={size} hollow={hollow} title={String(value)} />;
  });
}

export function TextControl({ label, value, onChange }: { label: string; value: string; onChange(value: string): void }) {
  return (
    <label className={demoStyles.control}>
      <span>{label}</span>
      <input type="text" value={value} spellCheck={false} autoComplete="off" onChange={event => onChange(event.target.value)} />
    </label>
  );
}

export type PickerProps = { picker: ReactNode };
