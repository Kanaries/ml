'use client';

import { LazyMount } from './LazyMount';
import { registry } from './registry';
import styles from './demo.module.css';

/** The live demo of an API page. Its title and summary are part of the static HTML. */
export function AlgorithmDemo({ id }: { id: string }) {
  const demo = registry.get(id);
  if (!demo) throw new Error(`No interactive demo is registered under "${id}".`);
  return (
    <section className={styles.root} aria-label={demo.meta.title}>
      <header className={styles.header}>
        <strong>{demo.meta.title}</strong>
        <p>{demo.meta.summary}</p>
      </header>
      <LazyMount name={id} load={demo.load} props={{ id }} />
    </section>
  );
}
