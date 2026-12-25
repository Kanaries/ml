/** One entry of a family's demos.json. Scripts read the JSON directly, so keep it plain data. */
export type DemoMeta = {
  /** Unique across all families. Used as <AlgorithmDemo id="..." /> in MDX. */
  id: string;
  /** Page that embeds it: relative to content/docs/apis without the extension, or `playground/<slug>` for a landing page. */
  page: string;
  title: string;
  /** Server-rendered above the demo and reused in the agent-readable Markdown. */
  summary: string;
};

/**
 * Contract of families/<name>/engine.ts.
 * Engines are pure: no React, no DOM, no Date or Math.random. They run in a Web Worker in the
 * browser and in Node.js in the tests, so inputs and outputs must survive structuredClone.
 *
 * Only engine.ts imports @kanaries/ml. View.tsx takes constants, data makers and types from
 * shared.ts; a value import from engine.ts would load the library on the main thread as well.
 */
export type DemoEngine<Input = unknown, Output = unknown> = {
  run(input: Input): Output;
  /** Default, every variant, and the slider extremes. The smoke test runs each one. */
  smokeInputs(id: string): Input[];
};

export type DemoViewProps = { id: string };
