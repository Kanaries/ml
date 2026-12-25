'use client';

import { useEffect, useId, useState, type KeyboardEvent } from 'react';
import type { DemoViewProps } from '../../types';
import { Button, ButtonRow, DemoLayout, SelectControl } from '../../ui';
import type { OutputLine } from './execute';
import { runCell, type CellResult } from './runCell';
import styles from './runnable.module.css';
import { getSnippets } from './shared';

const TAGS = { log: null, warn: 'Warning: ', error: 'Error: ', note: null };

function Line({ level, text, tag = TAGS[level] }: OutputLine & { tag?: string | null }) {
  return <div className={styles.line} data-level={level} data-aligned={text.includes('\n') || undefined}>{tag && <span className={styles.tag}>{tag}</span>}{text || ' '}</div>;
}

type Run = { source: string; byReader: boolean };

export default function RunnableView({ id }: DemoViewProps) {
  const snippets = getSnippets(id);
  const [selected, setSelected] = useState('0');
  const [sources, setSources] = useState(() => snippets.map(snippet => snippet.code));
  // Each run is a new object, so running the same source again starts a new run.
  const [run, setRun] = useState<Run>(() => ({ source: snippets[0].code, byReader: false }));
  const [done, setDone] = useState<{ run: Run; result: CellResult } | null>(null);
  const ids = useId();

  useEffect(() => runCell(run.source, result => setDone({ run, result })), [run]);

  const index = Number(selected);
  const source = sources[index];
  const pending = done?.run !== run;
  const result = done?.result;

  function start(next: string) {
    setRun({ source: next, byReader: true });
  }
  function edit(next: string) {
    setSources(current => current.map((text, position) => position === index ? next : text));
  }
  function select(next: string) {
    setSelected(next);
    start(sources[Number(next)]);
  }
  function reset() {
    edit(snippets[index].code);
    start(snippets[index].code);
  }
  function onKeyDown(event: KeyboardEvent) {
    if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    start(source);
  }

  const time = result && (result.ms < 0.1 ? 'less than 0.1' : result.ms < 10 ? result.ms.toFixed(1) : Math.round(result.ms));
  const status = pending ? 'Running…'
    : source !== run.source ? 'The code has changed since this output. Run it again.'
      : result?.error ? 'Stopped with an error.' : `Finished in ${time} ms.`;

  return (
    <DemoLayout
      controls={snippets.length > 1 && (
        <SelectControl label="Example" value={selected} onChange={select}
          options={snippets.map(({ label }, position) => ({ value: String(position), label }))} />
      )}
      hint={snippets[index].note}
    >
      <div className={styles.cell}>
        <label className={styles.source}>
          <span>JavaScript</span>
          {/* Tab moves on to the Run button instead of indenting, so the keyboard is never trapped. */}
          <textarea className={styles.editor} value={source} rows={snippets[index].code.split('\n').length} wrap="off"
            spellCheck={false} autoCapitalize="off" autoCorrect="off" autoComplete="off"
            aria-label="Editable JavaScript code" aria-describedby={`${ids}-keys`}
            onChange={event => edit(event.target.value)} onKeyDown={onKeyDown} />
        </label>
        <ButtonRow>
          <Button onClick={() => start(source)}>Run</Button>
          <Button onClick={reset}>Reset</Button>
          <span id={`${ids}-keys`} className={styles.status}>Ctrl+Enter or Cmd+Enter also runs the code.</span>
        </ButtonRow>
        {/* The run at page load is not announced; the reader's own runs are. */}
        <div className={styles.console} role="region" aria-label="Output" tabIndex={0}
          aria-live={run.byReader ? 'polite' : 'off'} aria-busy={pending} data-pending={pending || undefined}>
          {result?.lines.map((line, position) => <Line key={position} {...line} />)}
          {result?.error && <Line level="error" text={result.error} tag={null} />}
          {result && !result.lines.length && !result.error && <p className={styles.empty}>Nothing was printed before the code ended. Use console.log to see a value, and await everything that finishes later.</p>}
        </div>
        <p className={styles.status}>{status} Printed numbers are rounded.</p>
      </div>
    </DemoLayout>
  );
}
