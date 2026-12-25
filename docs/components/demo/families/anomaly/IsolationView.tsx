'use client';

import { useEffect, useMemo, useState } from 'react';
import {
  Button, ButtonRow, Card, Columns, DataTable, DemoLayout, demoStyles, fixed, Legend, Mark, Metrics, Plot, RangeControl,
  SelectControl, SERIES, toOptions, useWidth, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import {
  cutsOf, DOMAIN, ILLUSTRATED_TREES, isolationDatasetNames, makeIsolationSamples, STABILITY_SEEDS, TREE_COUNTS,
  type Cut, type ForestInput, type ForestOutput, type IsolationDataset, type Sample, type TreeInput, type TreeOutput,
} from './shared';

const DATASETS = toOptions(isolationDatasetNames);
const STEP_MS = 900;
/** Lower ends of the score steps. The first step is everything below them. */
const STEPS = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7];
const stepFill = (step: number) => `color-mix(in srgb, ${SERIES[4]} ${10 + step * 10}%, var(--color-fd-background))`;
/** Keeps the full-width plots from filling a wide screen. */
const CENTERED = { maxWidth: '40rem', marginInline: 'auto' };
const percent = (value: number) => `${Math.round(value * 100)}%`;
const countTrees = (count: number) => `${count} ${count === 1 ? 'tree' : 'trees'}`;
const countCuts = (count: number) => `${count} ${count === 1 ? 'cut' : 'cuts'}`;

// The two points under comparison keep their mark in every plot.
const CHOSEN = 3;
const REFERENCE = 2;

type Focus = { index: number; series: number; name: string; short: string };

function nearestSample(samples: Sample[], x: number, y: number) {
  let best = 0;
  samples.forEach((sample, index) => {
    if (Math.hypot(sample.x - x, sample.y - y) < Math.hypot(samples[best].x - x, samples[best].y - y)) best = index;
  });
  return best;
}

/** Keeps a label readable on top of marks and fills. */
const LABEL = {
  fill: 'currentColor', stroke: 'var(--color-fd-background)', strokeWidth: 3, paintOrder: 'stroke', strokeLinejoin: 'round', fontWeight: 700,
} as const;

function FocusMark({ sample, focus, scale }: { sample: Sample; focus: Focus; scale: PlotScale }) {
  const x = scale.x(sample.x);
  const y = scale.y(sample.y);
  const flip = x > scale.left + scale.width - 90;
  return (
    <g>
      <circle cx={x} cy={y} r={14} fill="none" stroke={SERIES[focus.series]} strokeWidth={2.5} />
      <Mark x={x} y={y} series={focus.series} size={6.5} title={focus.name} />
      <text {...LABEL} x={x + (flip ? -20 : 20)} y={y + 7} textAnchor={flip ? 'end' : 'start'} fontSize={20}>{focus.short}</text>
    </g>
  );
}

/** One branch of the illustrated tree: the cuts so far, and the box that still holds the point. */
function CutsPlot({ samples, focus, cuts, step, onPick }: {
  samples: Sample[]; focus: Focus | null; cuts: Cut[]; step: number; onPick(x: number, y: number): void;
}) {
  const shown = cuts.slice(0, step);
  const last = shown.at(-1);
  const box = last?.after ?? { x: DOMAIN, y: DOMAIN };
  return (
    <Plot title={`Random cuts around ${focus?.name ?? 'the typical inlier'}`} xDomain={DOMAIN} yDomain={DOMAIN} height={490} xLabel="Feature 1" yLabel="Feature 2" onPick={onPick}>
      {scale => <>
        <path fill="var(--color-fd-muted)" fillRule="evenodd" opacity={0.75}
          d={`M${scale.left} ${scale.top}h${scale.width}v${scale.height}h${-scale.width}ZM${scale.x(box.x[0])} ${scale.y(box.y[1])}H${scale.x(box.x[1])}V${scale.y(box.y[0])}H${scale.x(box.x[0])}Z`} />
        {samples.map(({ x, y }, index) => {
          const inside = x >= box.x[0] && x <= box.x[1] && y >= box.y[0] && y <= box.y[1];
          return <g key={index} opacity={inside ? 1 : 0.35}><Mark x={scale.x(x)} y={scale.y(y)} series={0} size={4.4} /></g>;
        })}
        {shown.map(({ feature, value, before }, index) => {
          const ends = feature === 0
            ? { x1: scale.x(value), x2: scale.x(value), y1: scale.y(before.y[0]), y2: scale.y(before.y[1]) }
            : { x1: scale.x(before.x[0]), x2: scale.x(before.x[1]), y1: scale.y(value), y2: scale.y(value) };
          return <line key={index} {...ends} stroke="currentColor" strokeWidth={index === shown.length - 1 ? 2.6 : 1.2} />;
        })}
        {focus && <FocusMark sample={samples[focus.index]} focus={focus} scale={scale} />}
      </>}
    </Plot>
  );
}

function describe(cuts: Cut[], step: number, total: number) {
  if (step === 0) return `Before the first cut, all ${total} observations share one box.`;
  const { feature, value, left } = cuts[Math.min(step, cuts.length) - 1];
  if (step >= cuts.length) return `Alone after ${countCuts(cuts.length)}. The last one was Feature ${feature + 1} at ${fixed(value)}.`;
  return `Cut ${step}: Feature ${feature + 1} at ${fixed(value)}. ${left} observations still share the box.`;
}

function ScoreMap({ scale, output }: { scale: PlotScale; output: ForestOutput }) {
  const { fills, border } = useMemo(() => {
    const { gridScores, gridFlags, columns, rows } = output;
    const paths = ['', ...STEPS.map(() => '')];
    let line = '';
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const cell = row * columns + column;
        paths[STEPS.filter(low => gridScores[cell] >= low).length] += `M${column} ${row}h1v1h-1Z`;
        if (column + 1 < columns && gridFlags[cell] !== gridFlags[cell + 1]) line += `M${column + 1} ${row}v1`;
        if (row + 1 < rows && gridFlags[cell] !== gridFlags[cell + columns]) line += `M${column} ${row + 1}h1`;
      }
    }
    return { fills: paths, border: line };
  }, [output]);
  return (
    <g transform={`translate(${scale.left} ${scale.top}) scale(${scale.width / output.columns} ${scale.height / output.rows})`}>
      {fills.map((d, index) => <path key={index} d={d} fill={stepFill(index)} shapeRendering="crispEdges" />)}
      <path d={border} fill="none" stroke="currentColor" strokeWidth={2} vectorEffect="non-scaling-stroke" />
    </g>
  );
}

const CHART = { left: 78, right: 14, top: 8, row: 30, low: 0.25, high: 1 };

/** For each tree count, the span of scores that forests with different seeds give the two points. */
function StabilityChart({ stability, focuses, trees }: { stability: ForestOutput['stability']; focuses: Focus[]; trees: number }) {
  const [ref, width] = useWidth<SVGSVGElement>(560);
  const bottom = CHART.top + TREE_COUNTS.length * CHART.row;
  const x = (score: number) =>
    Math.round((CHART.left + (score - CHART.low) / (CHART.high - CHART.low) * (width - CHART.left - CHART.right)) * 100) / 100;
  return (
    <svg ref={ref} className={demoStyles.plot} viewBox={`0 0 ${width} ${bottom + 38}`} role="img"
      aria-label={`Lowest and highest score of ${focuses.map(focus => focus.name).join(' and ')} by number of trees`}>
      <g className={demoStyles.grid}>
        {[0.4, 0.6, 0.8, 1].map(tick => <line key={tick} x1={x(tick)} x2={x(tick)} y1={CHART.top} y2={bottom} />)}
      </g>
      {TREE_COUNTS.map((count, row) => {
        const y = CHART.top + (row + 0.5) * CHART.row;
        return (
          <g key={count}>
            {count === trees && <rect x={0} y={y - CHART.row / 2} width={width} height={CHART.row} fill="var(--color-fd-muted)" rx={4} />}
            <text x={CHART.left - 10} y={y + 4} textAnchor="end" fill="currentColor" fontSize={12} fontWeight={count === trees ? 700 : 400}>
              {countTrees(count)}
            </text>
            {focuses.map(({ index, series, name }, position) => {
              const low = stability[row].low[index];
              const high = stability[row].high[index];
              const offset = y + (position ? 6 : -6);
              return (
                <g key={series}>
                  <title>{`${name}, ${countTrees(count)}: ${fixed(low)} to ${fixed(high)}`}</title>
                  <line x1={x(low)} x2={x(high)} y1={offset} y2={offset} stroke={SERIES[series]} strokeWidth={3} />
                  <Mark x={x(low)} y={offset} series={series} size={3.6} />
                  <Mark x={x(high)} y={offset} series={series} size={3.6} />
                </g>
              );
            })}
          </g>
        );
      })}
      <g className={demoStyles.axis}>
        {[0.4, 0.6, 0.8, 1].map(tick => <text key={tick} x={x(tick)} y={bottom + 14} textAnchor="middle">{tick}</text>)}
        <text x={(CHART.left + width - CHART.right) / 2} y={bottom + 32} textAnchor="middle">Anomaly score</text>
      </g>
    </svg>
  );
}

export function IsolationDemo() {
  const [dataset, setDataset] = useState<IsolationDataset>('cluster');
  const [chosen, setChosen] = useState(0);
  const [treesIndex, setTreesIndex] = useState(TREE_COUNTS.indexOf(100));
  const [contamination, setContamination] = useState(0.05);
  const [seed, setSeed] = useState(8);
  /** null shows every cut. */
  const [step, setStep] = useState<number | null>(null);
  const [running, setRunning] = useState(false);

  const trees = TREE_COUNTS[treesIndex];
  const forestInput = useMemo<ForestInput>(() => ({ kind: 'forest', dataset, trees, contamination }), [dataset, trees, contamination]);
  const treeInput = useMemo<TreeInput>(() => ({ kind: 'tree', dataset, seed }), [dataset, seed]);
  const forest = useEngine<ForestInput, ForestOutput>('anomaly', forestInput);
  const illustration = useEngine<TreeInput, TreeOutput>('anomaly', treeInput);

  // Indexes belong to the data they were computed from, so after a change of dataset the old points stay with the old result.
  const shownDataset = forest.output?.dataset ?? dataset;
  const samples = useMemo(() => makeIsolationSamples(shownDataset), [shownDataset]);
  const drawn = illustration.output?.dataset === shownDataset ? illustration.output : null;
  const typical = forest.output?.typical ?? null;
  const nameOf = (index: number) => samples[index].planted ? `Outlier ${'ABCDE'[index]}` : index === typical ? 'Typical inlier' : `Observation ${index + 1}`;
  const focusOf = (index: number, series: number): Focus =>
    ({ index, series, name: nameOf(index), short: samples[index].planted ? 'ABCDE'[index] : index === typical ? 'Typical' : String(index + 1) });
  const focuses = [focusOf(chosen, CHOSEN)];
  if (typical !== null) focuses.push(focusOf(chosen === typical ? 0 : typical, REFERENCE));

  const tree = drawn?.tree;
  const branches = focuses.map(focus => tree ? cutsOf(tree, samples[focus.index]) : []);
  const total = Math.max(...branches.map(cuts => cuts.length));
  const shown = Math.min(step ?? total, total);
  const playing = running && shown < total;

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => setStep(shown + 1), STEP_MS);
    return () => clearTimeout(timer);
  }, [playing, shown]);

  function goTo(next: number | null) {
    setRunning(false);
    setStep(next);
  }
  function choose(index: number) {
    if (dataset !== shownDataset) return;
    setChosen(index);
    goTo(null);
  }
  const pick = (x: number, y: number) => choose(nearestSample(samples, x, y));

  const others = samples.flatMap((sample, index) => sample.planted || index === typical ? [] : [index]);
  const points = [0, 1, 2, 3, 4, ...(typical === null ? [] : [typical]), ...others].map(index => ({ value: String(index), label: nameOf(index) }));
  const flagged = forest.output?.flags.filter(Boolean).length;
  const found = forest.output?.flags.filter((flag, index) => flag && samples[index].planted).length;
  const row = (label: string, value: (index: number) => string) => [label, ...focuses.map(focus => value(focus.index))];
  const rangeOf = (index: number, countIndex: number) =>
    forest.output && `${fixed(forest.output.stability[countIndex].low[index])} to ${fixed(forest.output.stability[countIndex].high[index])}`;

  return (
    <DemoLayout
      pending={forest.pending || illustration.pending} error={forest.error ?? illustration.error}
      controls={<>
        <SelectControl label="Dataset" value={dataset} options={DATASETS} onChange={value => { setDataset(value); setChosen(0); goTo(null); }} />
        <SelectControl label="Point to isolate" value={String(chosen)} options={points} onChange={value => choose(Number(value))} />
        <RangeControl label="Number of trees" value={treesIndex} min={0} max={TREE_COUNTS.length - 1} format={index => countTrees(TREE_COUNTS[index])} onChange={setTreesIndex} />
        <RangeControl label="Contamination" value={contamination} min={0.01} max={0.2} step={0.01} format={percent} onChange={setContamination} />
      </>}
      hint={<>Click a point in any plot to select it, then play the cuts. The unshaded box still holds the point. The tree drawn here
        is an illustration: the library keeps its trees private, so this demo grows its own by the same rule, without a depth limit.
        The score map, the scores and the labels come from <code>Ensemble.IsolationForest</code>.</>}
    >
      <ButtonRow>
        <Button disabled={!tree} onClick={() => {
          if (playing) goTo(shown);
          else { setStep(shown === total ? 0 : shown); setRunning(true); }
        }}>{playing ? 'Pause' : 'Play the cuts'}</Button>
        <Button disabled={!tree || shown === 0} onClick={() => goTo(shown - 1)}>Previous cut</Button>
        <Button disabled={!tree || shown === total} onClick={() => goTo(shown + 1)}>Next cut</Button>
        <Button onClick={() => { setSeed(current => current + 1); goTo(null); }}>New random tree</Button>
      </ButtonRow>
      <Columns>
        {focuses.map((focus, index) => (
          <Card key={focus.series} title={tree ? `${focus.name}: ${countCuts(branches[index].length)} in this tree` : focus.name}>
            <CutsPlot samples={samples} focus={focus} cuts={branches[index]} step={shown} onPick={pick} />
            <p aria-live={playing ? 'off' : 'polite'}>{tree ? describe(branches[index], shown, samples.length) : 'Growing the tree.'}</p>
          </Card>
        ))}
        {typical === null && (
          <Card title="Typical inlier">
            <CutsPlot samples={samples} focus={null} cuts={[]} step={0} onPick={pick} />
            <p>Fitting the forest.</p>
          </Card>
        )}
      </Columns>
      <Card title={`Cuts from ${ILLUSTRATED_TREES} illustrated trees, the other rows from ${countTrees(forest.output?.trees ?? trees)} of the library`}>
        <DataTable caption="The two points compared" columns={['', ...focuses.map(focus => focus.name)]} rows={[
          row('Average cuts', index => fixed(drawn?.averageCuts[index], 1)),
          row('Path length', index => fixed(forest.output?.pathLengths[index], 1)),
          row('Anomaly score', index => fixed(forest.output?.scores[index])),
          row('Label', index => forest.output ? forest.output.flags[index] ? 'outlier' : 'inlier' : '—'),
        ]} />
      </Card>
      <Card title="Anomaly score of every position">
        <div style={CENTERED}><Plot title="Anomaly score map with the outlier boundary" xDomain={DOMAIN} yDomain={DOMAIN} height={440} xLabel="Feature 1" yLabel="Feature 2" onPick={pick}>
          {scale => <>
            {forest.output && <ScoreMap scale={scale} output={forest.output} />}
            {samples.map(({ x, y }, index) => {
              const flag = forest.output?.flags[index];
              return <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={flag ? 1 : 0} size={flag ? 4.6 : 3.4} />;
            })}
            {focuses.map(({ index, series }) => (
              <circle key={series} cx={scale.x(samples[index].x)} cy={scale.y(samples[index].y)} r={9} fill="none" stroke={SERIES[series]} strokeWidth={2} />
            ))}
            {samples.map(({ x, y, planted }, index) => (planted || focuses.some(focus => focus.index === index)) && (
              <text key={index} {...LABEL} x={scale.x(x)} y={scale.y(y) - 13} textAnchor="middle" fontSize={14}>{focusOf(index, 0).short}</text>
            ))}
          </>}
        </Plot></div>
        <Legend items={[
          { label: `Score below ${STEPS[0].toFixed(2)}`, color: stepFill(0), shape: 'square' },
          ...STEPS.map((low, index) => ({
            label: index + 1 < STEPS.length ? `${low.toFixed(2)} to ${STEPS[index + 1].toFixed(2)}` : `${low.toFixed(2)} and more`,
            color: stepFill(index + 1), shape: 'square' as const,
          })),
          { label: 'Outlier boundary', color: 'currentColor', shape: 'line' },
          { label: 'Called inlier', color: SERIES[0] },
          { label: 'Called outlier', color: SERIES[1], shape: 'diamond' },
        ]} />
      </Card>
      <Metrics items={[
        { label: 'Called outliers', value: flagged ?? '—', note: `of ${samples.length} observations` },
        { label: 'Planted outliers found', value: found ?? '—', note: 'of 5 (A to E)' },
      ]} />
      <Card title={`Lowest and highest score over ${STABILITY_SEEDS} forests that differ only in their seed`}>
        {forest.output && <>
          <div style={CENTERED}><StabilityChart stability={forest.output.stability} focuses={focuses} trees={trees} /></div>
          <Legend items={focuses.map(({ name, series }) => ({ label: `${name} (${series === REFERENCE ? 'squares' : 'triangles'})`, color: SERIES[series], shape: 'line' }))} />
          <p>{`${focuses[0].name} scores ${rangeOf(chosen, 0)} with a single tree and ${rangeOf(chosen, TREE_COUNTS.length - 1)} with ${TREE_COUNTS.at(-1)} trees.`}</p>
        </>}
      </Card>
    </DemoLayout>
  );
}
