'use client';

import { useMemo, useState } from 'react';
import {
  Button, ButtonRow, Card, DataTable, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
  type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { Curve, Dots, Marker, percent, tallestStack, TextControl, type PickerProps } from './parts';
import {
  criterionNames,
  type Counts, type Criterion, type ImpurityInput, type ImpurityOutput, type Node, type SummaryInput, type SummaryOutput,
} from './shared';

const topicNames = { impurity: 'entropy and gini', summary: 'mean and mode' } as const;
const TOPICS = toOptions(topicNames);
const CRITERIA = toOptions(criterionNames);
const SHARES = Array.from({ length: 101 }, (_, index) => index / 100);
const presets: [string, [number, number, number, number]][] = [
  ['Useful split', [24, 6, 6, 24]],
  ['Perfect split', [30, 0, 0, 30]],
  ['Useless split', [20, 20, 10, 10]],
];

/** The nodes on the curve. Nodes that lie too close for two labels share one. */
function NodeMarks({ scale, nodes }: { scale: PlotScale; nodes: { name: string; node: Node | null; series: number }[] }) {
  const labels: { x: number; y: number; share: number; names: string[] }[] = [];
  const marks = nodes.flatMap(({ name, node, series }) => {
    if (!node) return [];
    const share = node.probabilities[0];
    const x = scale.x(share);
    const y = scale.y(node.impurity);
    const near = labels.find(label => Math.abs(label.x - x) < 48 && Math.abs(label.y - y) < 14);
    if (near) near.names.push(name);
    else labels.push({ x, y, share, names: [name] });
    return [<Mark key={name} x={x} y={y} series={series} size={6} />];
  });
  return <>
    {marks}
    {labels.map(({ x, y, share, names }) => (
      <text key={names[0]} x={x} y={y - 11} fontSize={12} fontWeight={650} fill="currentColor"
        textAnchor={share < 0.1 ? 'start' : share > 0.9 ? 'end' : 'middle'}>{names.join(', ')}</text>
    ))}
  </>;
}

function ImpurityDemo({ picker }: PickerProps) {
  const [criterion, setCriterion] = useState<Criterion>('entropy');
  const [counts, setCounts] = useState(presets[0][1]);
  const input = useMemo<ImpurityInput>(() => ({
    kind: 'impurity', criterion, left: [counts[0], counts[1]], right: [counts[2], counts[3]],
  }), [criterion, counts]);
  const { output, error, pending } = useEngine<ImpurityInput, ImpurityOutput>('preprocessing', input);
  const set = (index: number) => (value: number) => setCounts(current => current.map((count, i) => i === index ? value : count) as typeof counts);
  // The previous numbers stay while the next ones are computed, so they keep their name and scale.
  const drawn = output?.criterion ?? criterion;
  const top = drawn === 'entropy' ? 1 : 0.5;
  const size = (node: Node | null | undefined) => node ? node.counts[0] + node.counts[1] : 0;
  const row = (name: string, node: Node | null) => {
    const [a, b]: Counts = node?.counts ?? [0, 0];
    return [name, a, b, node ? node.probabilities.map(value => fixed(value)).join(', ') : '—', fixed(node?.impurity, 3)];
  };
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <SelectControl label="Measure" value={criterion} options={CRITERIA} onChange={setCriterion} />
        <RangeControl label="Left node, class A" value={counts[0]} min={0} max={40} onChange={set(0)} />
        <RangeControl label="Left node, class B" value={counts[1]} min={0} max={40} onChange={set(1)} />
        <RangeControl label="Right node, class A" value={counts[2]} min={0} max={40} onChange={set(2)} />
        <RangeControl label="Right node, class B" value={counts[3]} min={0} max={40} onChange={set(3)} />
      </>}
      hint="A decision tree compares the impurity of a node with the weighted average of its two children. The gain is the length of the vertical line. In version 1.2.0, entropy returns NaN for a list that contains a 0, so this demo passes only the classes that have rows."
    >
      <ButtonRow>
        {presets.map(([name, preset]) => <Button key={name} pressed={preset.every((value, index) => value === counts[index])} onClick={() => setCounts(preset)}>{name}</Button>)}
      </ButtonRow>
      <Card>
        <Plot title={`${criterionNames[drawn]} by share of class A`} xDomain={[-0.02, 1.02]} yDomain={[-0.06 * top, 1.15 * top]}
          xLabel="Share of class A in the node" yLabel={criterionNames[drawn]} height={300}>
          {scale => output && <>
            <Curve scale={scale} x={SHARES} y={output.curve} color="var(--color-fd-muted-foreground)" width={1.6} />
            {output.left && output.right && (
              <Curve scale={scale} x={[output.left.probabilities[0], output.right.probabilities[0]]} y={[output.left.impurity, output.right.impurity]}
                color={SERIES[0]} dashed width={1.5} />
            )}
            {output.parent && output.gain !== null && (
              <Curve scale={scale} x={[output.parent.probabilities[0], output.parent.probabilities[0]]} y={[output.parent.impurity, output.parent.impurity - output.gain]}
                color={SERIES[2]} width={4} />
            )}
            <NodeMarks scale={scale} nodes={[
              { name: 'Left', node: output.left, series: 0 },
              { name: 'Right', node: output.right, series: 2 },
              { name: 'Parent', node: output.parent, series: 1 },
            ]} />
          </>}
        </Plot>
        <Legend items={[
          { label: `${criterionNames[drawn]} of two classes`, color: 'var(--color-fd-muted-foreground)', shape: 'line' },
          { label: 'Weighted averages of the children (dashed)', color: SERIES[0], shape: 'line' },
          { label: 'Gain (thick)', color: SERIES[2], shape: 'line' },
        ]} />
      </Card>
      {output && <DataTable caption="Counts, probabilities and impurity of each node"
        columns={['Node', 'Class A', 'Class B', 'freqs2Probs', criterionNames[drawn]]}
        rows={[row('Parent', output.parent), row('Left', output.left), row('Right', output.right)]} />}
      <Metrics items={[
        { label: 'Impurity of the parent', value: fixed(output?.parent?.impurity, 3), note: `${size(output?.parent)} rows` },
        { label: 'Gain of the split', value: fixed(output?.gain, 3), note: output?.parent?.impurity && output.gain !== null ? `${percent(output.gain / output.parent.impurity)} of the parent impurity` : undefined },
      ]} />
    </DemoLayout>
  );
}

const MAX_VALUES = 60;
const LIMIT = 1e6;

function parse(text: string) {
  const entries = text.split(/[\s,;]+/).filter(Boolean);
  const valid = entries.map(Number).filter(value => Math.abs(value) <= LIMIT);
  const values = valid.slice(0, MAX_VALUES);
  return { values, ignored: entries.length - values.length };
}

function SummaryDemo({ picker }: PickerProps) {
  const [text, setText] = useState('2, 3, 3, 4, 4, 4, 5, 6');
  const [extra, setExtra] = useState(60);
  const { values, ignored } = useMemo(() => parse(text), [text]);
  const input = useMemo<SummaryInput>(() => ({ kind: 'summary', values, extra }), [values, extra]);
  const { output, error, pending } = useEngine<SummaryInput, SummaryOutput>('preprocessing', input);
  const all = [...values, extra];
  const [low, high] = [Math.min(...all), Math.max(...all)];
  const margin = (high - low) * 0.04 || 1;
  const mode = output?.after;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <TextControl label="Numbers, separated by commas" value={text} onChange={setText} />
        <RangeControl label="Add one more value" value={extra} min={0} max={100} onChange={setExtra} />
      </>}
      hint="Move the added value away from the others. The mean follows it. The mode stays where it is, unless the added value is itself among the most frequent numbers. Add another 3 to the first list to see that."
    >
      {ignored > 0 && <p>{ignored} {ignored === 1 ? 'entry' : 'entries'} ignored. Use up to {MAX_VALUES} numbers between -1,000,000 and 1,000,000.</p>}
      <Card>
        <Plot title="The numbers with their mean and mode" xDomain={[low - margin, high + margin]} yDomain={[0, Math.max(4, tallestStack(all)) + 0.5]} xLabel="Value" yLabel="Count" height={220}>
          {scale => <>
            <Dots scale={scale} items={all.map((value, index) => ({ value, series: index === values.length ? 1 : 0 }))} />
            {output?.before && <Marker scale={scale} x={output.before.mean} color="currentColor" dashed />}
            {output && <Marker scale={scale} x={output.after.mean} color={SERIES[2]} />}
          </>}
        </Plot>
        <Legend items={[
          { label: 'Your numbers', color: SERIES[0] },
          { label: 'Added value', color: SERIES[1], shape: 'diamond' },
          { label: 'Mean of all (solid)', color: SERIES[2], shape: 'line' },
          { label: 'Mean without the added value (dashed)', color: 'currentColor', shape: 'line' },
        ]} />
      </Card>
      <Metrics items={[
        { label: 'Mean', value: fixed(output?.after.mean), note: output?.before ? `was ${fixed(output.before.mean)} without it` : undefined },
        { label: 'Mode', value: mode?.mode ?? '—', note: output?.before ? `was ${output.before.mode} without it` : undefined },
        { label: 'Count of the mode', value: mode?.modeCount ?? '—', note: mode && (mode.tied > 1 ? `times, like ${mode.tied - 1} other ${mode.tied === 2 ? 'number' : 'numbers'}. The first in the list wins.` : mode.modeCount > 1 ? 'times' : 'time') },
      ]} />
    </DemoLayout>
  );
}

export function StatDemo() {
  const [topic, setTopic] = useState<keyof typeof topicNames>('impurity');
  const picker = <SelectControl label="Functions" value={topic} options={TOPICS} onChange={setTopic} />;
  return topic === 'impurity' ? <ImpurityDemo picker={picker} /> : <SummaryDemo picker={picker} />;
}
