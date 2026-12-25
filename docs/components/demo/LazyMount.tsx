'use client';

import { Component, lazy, Suspense, useEffect, useMemo, useRef, useState, type ComponentType, type CSSProperties, type ReactNode } from 'react';
import heights from './heights.json';
import styles from './demo.module.css';

class DemoBoundary extends Component<{ children: ReactNode; onRetry(): void }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className={styles.placeholder} role="alert">
        <p>This demo could not start. The guide and API reference on this page still apply.</p>
        <button type="button" className={styles.button} onClick={this.props.onRetry}>Try again</button>
      </div>
    );
  }
}

function DemoPlaceholder() {
  return (
    <div className={styles.placeholder}>
      <p className={styles.loading}>Loading the interactive demo…</p>
      <noscript>This demo runs in your browser and needs JavaScript.</noscript>
    </div>
  );
}

/** True once the reader has scrolled or used the page, so that it must not be moved any more. */
let readerActed = false;
if (typeof window !== 'undefined') {
  for (const type of ['wheel', 'touchstart', 'keydown', 'pointerdown']) {
    window.addEventListener(type, () => { readerActed = true; }, { once: true, passive: true });
  }
}

/** A demo that grew above the heading in the URL pushed it away: bring it back. */
function restoreHashTarget(mount: HTMLElement) {
  if (readerActed || !window.location.hash) return;
  const target = document.getElementById(decodeURIComponent(window.location.hash.slice(1)));
  if (target && mount.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING) target.scrollIntoView();
}

/**
 * Loads and mounts a component when it comes near the viewport, so a page loads the library only for a demo in reach.
 * `heights.json` holds its measured height in a docs column and on a phone. That space is reserved until the content fills it.
 */
export function LazyMount<Props extends object>({ name, load, props }: {
  name: string; load: () => Promise<{ default: ComponentType<Props> }>; props: Props;
}) {
  const mount = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [settled, setSettled] = useState(false);
  const [attempt, setAttempt] = useState(0);
  // React keeps the result of a failed import, so another attempt needs a new lazy component.
  const View = useMemo(() => lazy(load) as unknown as ComponentType<Props>, [load, attempt]);

  useEffect(() => {
    const element = mount.current;
    if (!element || visible) return;
    if (typeof IntersectionObserver === 'undefined') {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) setVisible(true);
    }, { rootMargin: '400px 0px' });
    observer.observe(element);
    return () => observer.disconnect();
  }, [visible]);

  useEffect(() => {
    const outer = mount.current;
    const inner = content.current;
    if (!visible || settled || !outer || !inner || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      // The placeholder fills the reserved space as well, so wait until it is gone.
      if (inner.querySelector(`.${styles.placeholder}`)) return;
      if (inner.offsetHeight < parseFloat(getComputedStyle(outer).minHeight) * 0.95) return;
      setSettled(true);
      restoreHashTarget(outer);
    });
    observer.observe(inner);
    return () => observer.disconnect();
  }, [visible, settled]);

  function retry() {
    setAttempt(current => current + 1);
    // The button disappears: keep the keyboard focus at the demo.
    mount.current?.focus();
  }

  const [wide, narrow] = (heights as Record<string, number[]>)[name] ?? [520, 760];
  return (
    <div ref={mount} tabIndex={-1} data-demo={name} className={styles.mount} data-settled={settled || undefined}
      style={{ '--demo-height': `${wide}px`, '--demo-height-narrow': `${narrow}px` } as CSSProperties}>
      <div ref={content}>
        {visible
          ? <DemoBoundary key={attempt} onRetry={retry}><Suspense fallback={<DemoPlaceholder />}><View {...props} /></Suspense></DemoBoundary>
          : <DemoPlaceholder />}
      </div>
    </div>
  );
}
