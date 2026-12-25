'use client';

import { useMemo, useState } from 'react';
import {
  Button, Card, DataTable, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { Dots, Marker, percent, tallestStack, type PickerProps } from './parts';
import {
  classNames, SEEDS, splitNames,
  type DrawInput, type DrawOutput, type SplitInput, type SplitMode, type SplitOutput,
} from './shared';

const functionNames = { split: 'trainTestSplit', draw: 'std (random subset)' } as const;
const FUNCTIONS = toOptions(functionNames);
const MODES = toOptions(splitNames);
const PER_ROW = 20;
const CELL = 28;

/** The rows in their original order. Held-out rows are filled and boxed. */
function Rows({ labels, test }: { labels: number[]; test: boolean[] }) {
  return (
    <svg viewBox={`0 0 ${PER_ROW * CELL} ${Math.ceil(labels.length / PER_ROW) * CELL}`} width="100%" role="img"
      aria-label={`${labels.length} rows in their original order, ${test.filter(Boolean).length} of them held out`}>
      {labels.map((label, index) => {
        const x = index % PER_ROW * CELL;
        const y = Math.floor(index / PER_ROW) * CELL;
        return (
          <g key={index}>
            {test[index] && <rect x={x + 2} y={y + 2} width={CELL - 4} height={CELL - 4} rx={5} fill="var(--color-fd-muted)" stroke="currentColor" strokeWidth={1.4} />}
            <Mark x={x + CELL / 2} y={y + CELL / 2} series={label} size={5.5} hollow={!test[index]}
              title={`Row ${index + 1}, class ${classNames[label]}, ${test[index] ? 'test' : 'training'}`} />
          </g>
        );
      })}
    </svg>
  );
}

function SplitDemo({ picker }: PickerProps) {
  const [mode, setMode] = useState<SplitMode>('shuffle');
  const [testSize, setTestSize] = useState(0.25);
  const [randomState, setRandomState] = useState(1);
  const input = useMemo<SplitInput>(() => ({ kind: 'split', mode, testSize, randomState }), [mode, testSize, randomState]);
  const { output, error, pending } = useEngine<SplitInput, SplitOutput>('preprocessing', input);
  const held = output?.test.filter(Boolean).length ?? 0;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <SelectControl label="Order of the rows" value={mode} options={MODES} onChange={setMode} />
        <RangeControl label="testSize" value={testSize} min={0.1} max={0.6} step={0.05} format={value => value.toFixed(2)} onChange={setTestSize} />
        <RangeControl label="randomState" value={randomState} min={1} max={SEEDS} onChange={setRandomState} />
      </>}
      hint="The rows are sorted by class. Set shuffle to false: the last rows become the test set, and the training rows then lack most or all of class C. The same randomState always gives the same split."
    >
      {output && <>
        <Card title="Rows in their original order">
          <Rows labels={output.labels} test={output.test} />
          <Legend items={[
            { label: 'Class A', color: SERIES[0] },
            { label: 'Class B', color: SERIES[1], shape: 'diamond' },
            { label: 'Class C', color: SERIES[2], shape: 'square' },
            { label: 'Filled and boxed: test row' },
            { label: 'Hollow: training row' },
          ]} />
        </Card>
        <DataTable caption="Rows per class in each part" columns={['Class', 'All rows', 'Training rows', 'Test rows']}
          rows={classNames.map((name, label) => {
            const all = output.labels.filter(value => value === label).length;
            const test = output.labels.filter((value, index) => value === label && output.test[index]).length;
            const total = output.labels.length;
            return [name, `${all} (${percent(all / total)})`, `${all - test} (${percent((all - test) / (total - held))})`, `${test} (${percent(test / held)})`];
          })} />
        <Card title={`Accuracy of 5 nearest neighbors for randomState 1 to ${SEEDS}, one dot per split`}>
          <Plot title="Test accuracy per random state" xDomain={[-0.03, 1.03]} yDomain={[0, Math.max(8, tallestStack(output.accuracies)) + 1]}
            xLabel="Accuracy on the test rows" yLabel="Splits" height={200}>
            {scale => <>
              <Dots scale={scale} items={output.accuracies.map(value => ({ value }))} />
              <Marker scale={scale} x={output.accuracy} color={SERIES[1]} dashed />
            </>}
          </Plot>
          <Legend items={[{ label: 'This split (dashed)', color: SERIES[1], shape: 'line' }]} />
        </Card>
        <Metrics items={[
          { label: 'Accuracy of this split', value: percent(output.accuracy), note: `of ${held} test rows` },
          { label: `Lowest and highest of ${SEEDS} splits`, value: `${percent(Math.min(...output.accuracies))} to ${percent(Math.max(...output.accuracies))}` },
        ]} />
      </>}
    </DemoLayout>
  );
}

const BINS = 32;
const MINUTES = [0, 36] as const;

function DrawDemo({ picker }: PickerProps) {
  const [size, setSize] = useState(8);
  const [seed, setSeed] = useState(1);
  const input = useMemo<DrawInput>(() => ({ kind: 'draw', size, seed }), [size, seed]);
  const { output, error, pending } = useEngine<DrawInput, DrawOutput>('preprocessing', input);
  const width = (MINUTES[1] - MINUTES[0]) / BINS;
  const bins = Array<number>(BINS).fill(0);
  output?.sampleMeans.forEach(value => { bins[Math.min(BINS - 1, Math.floor((value - MINUTES[0]) / width))]++; });
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <RangeControl label="Sample size" value={size} min={1} max={40} onChange={setSize} />
        <Button onClick={() => setSeed(current => current + 1)}>Draw again</Button>
      </>}
      hint="std draws without replacement, so no waiting time is used twice. Larger samples give means that vary less, and a sample of all 40 values has the mean of the array."
    >
      {output && <>
        <Card title="40 waiting times, filled when drawn">
          <Plot title="Values of the array and the drawn sample" xDomain={MINUTES} yDomain={[0, tallestStack(output.values) + 0.5]} xLabel="Minutes" yLabel="Values" height={170}>
            {scale => <>
              <Dots scale={scale} items={output.values.map((value, index) => ({ value, hollow: !output.picked[index] }))} />
              <Marker scale={scale} x={output.mean} color="currentColor" />
              <Marker scale={scale} x={output.sampleMean} color={SERIES[1]} dashed />
            </>}
          </Plot>
          <Legend items={[
            { label: 'Drawn', color: SERIES[0] },
            { label: 'Not drawn', color: SERIES[0], shape: 'ring' },
            { label: 'Mean of the array', color: 'currentColor', shape: 'line' },
            { label: 'Mean of the sample (dashed)', color: SERIES[1], shape: 'line' },
          ]} />
        </Card>
        <Card title="Means of 300 samples of this size">
          <Plot title="Histogram of sample means" xDomain={MINUTES} yDomain={[0, Math.max(...bins) * 1.05]} xLabel="Mean of a sample, in minutes" yLabel="Samples" height={170}>
            {scale => <>
              {bins.map((count, index) => count > 0 && (
                <rect key={index} x={scale.x(MINUTES[0] + index * width)} width={Math.max(1, scale.x(width) - scale.x(0) - 1)}
                  y={scale.y(count)} height={scale.y(0) - scale.y(count)} fill={SERIES[0]} />
              ))}
              <Marker scale={scale} x={output.mean} color="currentColor" />
            </>}
          </Plot>
        </Card>
        <Metrics items={[
          { label: 'Mean of the array', value: fixed(output.mean, 1), note: 'minutes, 40 values' },
          { label: 'Mean of this sample', value: fixed(output.sampleMean, 1), note: `minutes, ${output.picked.filter(Boolean).length} values` },
          { label: 'Range of 300 sample means', value: `${fixed(Math.min(...output.sampleMeans), 1)} to ${fixed(Math.max(...output.sampleMeans), 1)}`, note: 'minutes' },
        ]} />
      </>}
    </DemoLayout>
  );
}

export function SamplingDemo() {
  const [name, setName] = useState<keyof typeof functionNames>('split');
  const picker = <SelectControl label="Function" value={name} options={FUNCTIONS} onChange={setName} />;
  return name === 'split' ? <SplitDemo picker={picker} /> : <DrawDemo picker={picker} />;
}
