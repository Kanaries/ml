import type { CSSProperties, ReactNode } from 'react';
import { demoStyles, SERIES } from '../../ui';
import styles from './selection.module.css';

export type BarItem = {
  label: string;
  note?: string;
  value: number;
  /** Half-width of the line that marks the spread around the value. */
  spread?: number;
  /** Text at the end of the row. It carries everything the bar shows. */
  text: ReactNode;
  /** Outline instead of a filled bar, for items that were not chosen. */
  hollow?: boolean;
  series?: number;
};

/** Horizontal bars with a shared scale that starts at zero, or below it when a value is negative. */
export function BarList({ label, items, max = 0 }: { label: string; items: BarItem[]; max?: number }) {
  const high = Math.max(max, 1e-9, ...items.map(item => item.value + (item.spread ?? 0)));
  const low = Math.min(0, ...items.map(item => item.value - (item.spread ?? 0)));
  const position = (value: number) => (value - low) / (high - low) * 100;
  const span = (from: number, to: number): CSSProperties => ({ left: `${position(from)}%`, width: `${position(to) - position(from)}%` });
  return (
    <ul className={styles.bars} aria-label={label} style={{ '--zero': `${position(0)}%` } as CSSProperties}>
      {items.map(({ label: name, note, value, spread, text, hollow, series = 0 }) => (
        <li key={name}>
          <span>{name}{note && <small>{note}</small>}</span>
          <span className={styles.track} aria-hidden="true">
            <span className={styles.bar} data-hollow={hollow || undefined}
              style={{ ...span(Math.min(0, value), Math.max(0, value)), '--bar': SERIES[series] } as CSSProperties} />
            {spread !== undefined && <span className={styles.spread} style={span(value - spread, value + spread)} />}
          </span>
          <span className={styles.value}>{text}</span>
        </li>
      ))}
    </ul>
  );
}

/** A remark below the content of a card. */
export function Note({ children }: { children: ReactNode }) {
  return <div className={styles.note}><p className={demoStyles.hint}>{children}</p></div>;
}

const ROW = 27;
const BOX = 20;
const MAP = { width: 360, input: 60, blockLeft: 92, blockWidth: 146, outputLeft: 270, outputWidth: 88 };

/** Lines from input columns through transformer blocks to output columns, all in library order. */
export function ColumnMapping({ title, inputs, blocks }: {
  title: string; inputs: string[]; blocks: { label: string; inputs: number[]; outputs: string[] }[];
}) {
  const outputCount = blocks.reduce((sum, block) => sum + block.outputs.length, 0);
  const rows = Math.max(inputs.length, blocks.length, outputCount);
  // Each group is centered in the height of the tallest one.
  const center = (index: number, count: number) => 24 + (index + 0.5 + (rows - count) / 2) * ROW;
  const curve = (x1: number, y1: number, x2: number, y2: number) => `M${x1} ${y1}C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}`;
  let output = 0;
  return (
    <svg className={styles.mapping} viewBox={`0 0 ${MAP.width} ${24 + rows * ROW}`} role="img" aria-label={title}>
      <text className={styles.muted} x={MAP.input / 2} y={12} textAnchor="middle">Input</text>
      <text className={styles.muted} x={MAP.blockLeft + MAP.blockWidth / 2} y={12} textAnchor="middle">Transformer</text>
      <text className={styles.muted} x={MAP.outputLeft + MAP.outputWidth / 2} y={12} textAnchor="middle">Output, in order</text>
      {blocks.map((block, index) => {
        const color = SERIES[index % SERIES.length];
        const y = center(index, blocks.length);
        const right = MAP.blockLeft + MAP.blockWidth;
        return (
          <g key={block.label} stroke={color} strokeWidth={1.6} fill="none">
            {block.inputs.map(input => <path key={input} d={curve(MAP.input, center(input, inputs.length), MAP.blockLeft, y)} />)}
            {block.outputs.map(label => {
              const target = center(output++, outputCount);
              return (
                <g key={label}>
                  <path d={curve(right, y, MAP.outputLeft, target)} />
                  <rect x={MAP.outputLeft} y={target - BOX / 2} width={MAP.outputWidth} height={BOX} rx={4} />
                  <text x={MAP.outputLeft + MAP.outputWidth / 2} y={target + 4} textAnchor="middle" stroke="none">{label}</text>
                </g>
              );
            })}
            <rect x={MAP.blockLeft} y={y - BOX / 2} width={MAP.blockWidth} height={BOX} rx={4} />
            <text x={MAP.blockLeft + MAP.blockWidth / 2} y={y + 4} textAnchor="middle" stroke="none">{block.label}</text>
          </g>
        );
      })}
      {inputs.map((label, index) => (
        <g key={label}>
          <rect x={0.5} y={center(index, inputs.length) - BOX / 2} width={MAP.input} height={BOX} rx={4} stroke="var(--color-fd-muted-foreground)" />
          <text x={MAP.input / 2} y={center(index, inputs.length) + 4} textAnchor="middle">{label}</text>
        </g>
      ))}
      {outputCount === 0 && <text className={styles.muted} x={MAP.outputLeft + MAP.outputWidth / 2} y={center(0, 1) + 4} textAnchor="middle">no columns</text>}
    </svg>
  );
}
