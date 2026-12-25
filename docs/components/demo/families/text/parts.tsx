'use client';

import { useId, type ReactNode } from 'react';
import { fixed, RangeControl, SERIES } from '../../ui';
import { alphaOf, MAX_LENGTH } from './shared';
import styles from './text.module.css';

export { styles as textStyles };

/** Several short documents, one per line. */
export function DocumentsField({ label, value, limit, rows = 5, onChange }: {
  label: string; value: string; limit: number; rows?: number; onChange(value: string): void;
}) {
  const id = useId();
  const lines = value.split('\n').filter(line => line.trim());
  const tooLong = lines.slice(0, limit).some(line => line.trim().length > MAX_LENGTH);
  return (
    <div className={styles.field}>
      <label htmlFor={id}>{label}</label>
      <textarea id={id} rows={rows} value={value} maxLength={limit * (MAX_LENGTH + 1)} spellCheck={false} autoComplete="off" aria-describedby={`${id}-note`}
        onChange={event => onChange(event.target.value)} />
      <span className={styles.note} id={`${id}-note`}>
        One per line, {Math.min(lines.length, limit)} of {limit} used.
        {lines.length > limit && ` Only the first ${limit} lines are read.`}
        {tooLong && ` Longer lines are cut at ${MAX_LENGTH} characters.`}
      </span>
    </div>
  );
}

export function TextField({ label, value, note, onChange }: { label: string; value: string; note?: ReactNode; onChange(value: string): void }) {
  const id = useId();
  return (
    <div className={styles.field}>
      <label htmlFor={id}>{label}</label>
      <input id={id} type="text" value={value} maxLength={MAX_LENGTH} spellCheck={false} autoComplete="off" aria-describedby={note ? `${id}-note` : undefined}
        onChange={event => onChange(event.target.value)} />
      {note && <span className={styles.note} id={`${id}-note`}>{note}</span>}
    </div>
  );
}

/** Alpha on a logarithmic scale. `exponent` is the power of ten. */
export function AlphaControl({ exponent, onChange }: { exponent: number; onChange(exponent: number): void }) {
  return <RangeControl label="Smoothing alpha" value={exponent} min={-2} max={1} step={0.5} format={value => String(alphaOf(value))} onChange={onChange} />;
}

export type Bar = { label: string; note?: string; value: number };

/** Labeled bars. With `sides`, bars grow left for negative and right for positive values. */
export function Bars({ items, sides, digits = 2 }: { items: Bar[]; sides?: [string, string]; digits?: number }) {
  const largest = Math.max(1e-12, ...items.map(({ value }) => Math.abs(value)));
  return (
    <div>
      {sides && <p className={styles.sides} aria-hidden="true"><span /><span><span>← {sides[0]}</span><span>{sides[1]} →</span></span><span /></p>}
      <ul className={styles.bars}>
        {items.map(({ label, note, value }) => {
          const width = Math.abs(value) / largest * (sides ? 50 : 100);
          return (
            <li key={label}>
              <span>{label}{note && <small>{note}</small>}</span>
              <span className={styles.track} data-diverging={sides ? '' : undefined} aria-hidden="true">
                <i style={{ width: `${width}%`, left: `${sides ? (value < 0 ? 50 - width : 50) : 0}%`, background: SERIES[sides && value > 0 ? 1 : 0] }} />
              </span>
              <b>{sides && value > 0 && Number(fixed(value, digits)) !== 0 ? '+' : ''}{fixed(value, digits)}</b>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
