'use client';

import { useMemo, useState } from 'react';
import { Card, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, type Domain } from '../../ui';
import { useEngine } from '../../useEngine';
import { Curve, percent } from './parts';
import styles from './preprocessing.module.css';
import { datasetCode, generators, initialValues, type DatasetInput, type DatasetOutput, type Generator } from './shared';

const GENERATORS = (Object.keys(generators) as Generator[]).map(value => ({ value, label: value }));

/** The usual window of a generator, widened when a point falls outside. */
function widen([low, high]: Domain, values: number[]): Domain {
  const [least, most] = [Math.min(...values), Math.max(...values)];
  return [least < low ? Math.floor(least) : low, most > high ? Math.ceil(most) : high];
}

export function DatasetsDemo() {
  const [generator, setGenerator] = useState<Generator>('makeMoons');
  const [size, setSize] = useState(200);
  const [randomState, setRandomState] = useState(42);
  const [values, setValues] = useState(() => initialValues('makeMoons'));
  const input = useMemo<DatasetInput>(() => ({ kind: 'dataset', generator, size, randomState, values }), [generator, size, randomState, values]);
  const { output, error, pending } = useEngine<DatasetInput, DatasetOutput>('preprocessing', input);
  const { options } = generators[generator];
  // The previous picture stays while the next one is computed, so its frame has to stay as well.
  const drawn = output?.generator ?? generator;
  const { domain } = generators[drawn];
  const regression = drawn === 'makeRegression';
  const horizontal = output?.X.map(row => row[0]) ?? [];
  const vertical = (regression ? output?.y : output?.X.map(row => row[1])) ?? [];
  const xDomain = widen(domain[0], horizontal);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Generator" value={generator} options={GENERATORS} onChange={value => { setGenerator(value); setValues(initialValues(value)); }} />
        <RangeControl label="nSamples" value={size} min={40} max={400} step={20} onChange={setSize} />
        {options.map(({ key, label, min, max, step }) => (
          <RangeControl key={`${generator}-${key}`} label={label} value={values[key]} min={min} max={max} step={step}
            onChange={value => setValues(current => ({ ...current, [key]: value }))} />
        ))}
        <RangeControl label="randomState" value={randomState} min={1} max={60} onChange={setRandomState} />
      </>}
      hint={generator === 'makeRegression'
        ? 'One feature and a numeric target. noise is the standard deviation around the true line, whose slope is returned in coef.'
        : 'Shape and color show the label y. Change a parameter and compare the accuracy of both models on held-out rows.'}
    >
      <Card>
        <Plot title={`Data from ${drawn}`} xDomain={xDomain} yDomain={widen(domain[1], vertical)}
          xLabel={regression ? 'X' : 'Feature 1'} yLabel={regression ? 'y' : 'Feature 2'}>
          {scale => output && <>
            {horizontal.map((x, index) => (
              // Mark has four shapes, so hollow ones tell a fifth and sixth cluster apart without color.
              <Mark key={index} x={scale.x(x)} y={scale.y(vertical[index])} series={regression ? 0 : output.y[index]} size={3.6} hollow={!regression && output.y[index] > 3} />
            ))}
            {output.line && <Curve scale={scale} x={xDomain} y={xDomain.map(x => output.line!.intercept + output.line!.slope * x)} color={SERIES[1]} />}
          </>}
        </Plot>
        {regression && <Legend items={[{ label: 'Sample', color: SERIES[0] }, { label: 'True line: bias + coef * X', color: SERIES[1], shape: 'line' }]} />}
      </Card>
      <pre className={styles.code} tabIndex={0} role="region" aria-label="Code that reproduces the picture"><code>{datasetCode(input)}</code></pre>
      <Metrics items={output?.line
        ? [
          { label: 'True slope (coef)', value: fixed(output.line.slope, 1) },
          { label: 'Slope found by LinearRegression', value: fixed(output.line.estimate, 1), note: `from ${output.X.length} rows` },
        ]
        : [
          { label: 'LogisticRegression (linear)', value: output?.accuracy ? percent(output.accuracy.linear) : '—', note: `of ${output?.testRows ?? 0} test rows` },
          { label: '5 nearest neighbors', value: output?.accuracy ? percent(output.accuracy.neighbors) : '—', note: `of ${output?.testRows ?? 0} test rows` },
        ]} />
    </DemoLayout>
  );
}
