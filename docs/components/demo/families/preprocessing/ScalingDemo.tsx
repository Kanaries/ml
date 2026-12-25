'use client';

import { useMemo, useState } from 'react';
import {
  Button, Card, DataTable, DemoLayout, demoStyles, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
  type Domain,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { percent } from './parts';
import { scalerNames, type ScaleInput, type ScaleOutput, type Scaler } from './shared';

const SCALERS = toOptions(scalerNames);

const dollars = (value: number) => `$${value.toLocaleString('en-US')}`;
/** Three significant digits, without an exponent for the sizes that occur here. */
const short = (value: number) => value >= 100 ? value.toFixed(0) : Number(value.toPrecision(2)).toString();

/** A window around the rows with the same scale on both axes. The wrong income alone may fall outside. */
function frame(rows: number[][], height: number): [Domain, Domain] {
  // Width of the plot area divided by its height, from the margins of Plot.
  const aspect = 504 / (height - 50);
  const span = [0, 1].map(column => {
    const values = rows.slice(column === 0 ? 1 : 0).map(row => row[column]);
    return [Math.min(...values), Math.max(...values)];
  });
  const half = Math.max((span[0][1] - span[0][0]) / aspect, span[1][1] - span[1][0]) * 0.55 || 1;
  const [x, y] = span.map(([low, high]) => (low + high) / 2);
  return [[x - half * aspect, x + half * aspect], [y - half, y + half]];
}

function Customers({ title, rows, labels, height, format }: {
  title: string; rows: number[][]; labels: number[]; height: number; format(value: number): string;
}) {
  const [xDomain, yDomain] = frame(rows, height);
  const outside = rows[0][0] > xDomain[1] || rows[0][0] < xDomain[0];
  return (
    <Card title={title}>
      <Plot title={title} xDomain={xDomain} yDomain={yDomain} xLabel="Income" yLabel="Age" height={height}>
        {scale => rows.map((row, index) => (
          <g key={index}>
            <Mark x={scale.x(row[0])} y={scale.y(row[1])} series={labels[index]} />
            {index === 0 && <circle cx={scale.x(row[0])} cy={scale.y(row[1])} r={9} fill="none" stroke="currentColor" strokeWidth={1.4} />}
          </g>
        ))}
      </Plot>
      <p className={demoStyles.hint}>{outside ? `The wrong income is off the plot, at ${format(rows[0][0])}.` : 'The wrong income is circled.'}</p>
    </Card>
  );
}

export function ScalingDemo() {
  const [scaler, setScaler] = useState<Scaler>('standard');
  const [income, setIncome] = useState(60000);
  const [neighbors, setNeighbors] = useState(7);
  const [seed, setSeed] = useState(1);
  const input = useMemo<ScaleInput>(() => ({ kind: 'scale', scaler, income, neighbors, seed }), [scaler, income, neighbors, seed]);
  const { output, error, pending } = useEngine<ScaleInput, ScaleOutput>('preprocessing', input);
  const accuracy = (name: Scaler) => output ? percent(output.results.find(result => result.scaler === name)!.accuracy) : '—';
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Scaler" value={scaler} options={SCALERS} onChange={setScaler} />
        <RangeControl label="Wrong income" value={income} min={5000} max={100000} step={5000} format={dollars} onChange={setIncome} />
        <RangeControl label="Neighbors" value={neighbors} min={1} max={25} step={2} onChange={setNeighbors} />
        <Button onClick={() => setSeed(current => current + 1)}>New customers</Button>
      </>}
      hint="Both columns decide equally who buys. One unit is equally long on both axes, which is how a Euclidean distance sees the rows. When the points form a line, the distance depends almost only on one of the columns."
    >
      {output && <>
        <Customers title="Before: raw values" rows={output.raw} labels={output.labels} height={170} format={dollars} />
        <Customers title={output.scaler === 'none' ? 'After: unchanged' : `After: ${scalerNames[output.scaler]}`} rows={output.scaled} labels={output.labels} height={310}
          format={output.scaler === 'none' ? dollars : fixed} />
      </>}
      <Legend items={[
        { label: 'Does not buy', color: SERIES[0] },
        { label: 'Buys', color: SERIES[1], shape: 'diamond' },
        { label: 'Wrong income', color: 'currentColor', shape: 'ring' },
      ]} />
      <Metrics items={[
        { label: 'Accuracy on raw values', value: accuracy('none'), note: 'of 400 new customers' },
        { label: scaler === 'none' ? 'Accuracy without scaling' : `Accuracy with ${scalerNames[scaler]}`, value: accuracy(scaler), note: 'of 400 new customers' },
      ]} />
      {output && <Card title="All scalers on the same data. The spread is the width of the middle half of a column.">
        <DataTable caption="Spread of the scaled columns and accuracy per scaler"
          columns={['Scaler', 'Accuracy', 'Income spread', 'Age spread']}
          rows={output.results.map(result => [scalerNames[result.scaler], percent(result.accuracy), short(result.income), short(result.age)])} />
      </Card>}
    </DemoLayout>
  );
}
