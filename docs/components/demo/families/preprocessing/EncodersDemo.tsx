'use client';

import { useMemo, useState } from 'react';
import {
  Button, Card, Columns, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { around, Curve, Marker, type PickerProps } from './parts';
import {
  extrapolationNames, knotNames, SPLINE_DOMAIN,
  type EncodeInput, type EncodeOutput, type Extrapolation, type Knots, type SplineInput, type SplineOutput,
} from './shared';

const transformerNames = { spline: 'SplineTransformer', target: 'TargetEncoder' } as const;
const TRANSFORMERS = toOptions(transformerNames);
const KNOTS = toOptions(knotNames);
const EXTRAPOLATIONS = toOptions(extrapolationNames);

function SplineDemo({ picker }: PickerProps) {
  const [knots, setKnots] = useState(7);
  const [degree, setDegree] = useState(3);
  const [placement, setPlacement] = useState<Knots>('uniform');
  const [extrapolation, setExtrapolation] = useState<Extrapolation>('constant');
  const [seed, setSeed] = useState(1);
  const input = useMemo<SplineInput>(
    () => ({ kind: 'spline', knots, degree, placement, extrapolation, seed }),
    [knots, degree, placement, extrapolation, seed],
  );
  const { output, error, pending } = useEngine<SplineInput, SplineOutput>('preprocessing', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <RangeControl label="nKnots" value={knots} min={2} max={15} onChange={setKnots} />
        <RangeControl label="degree" value={degree} min={0} max={3} onChange={setDegree} />
        <SelectControl label="knots" value={placement} options={KNOTS} onChange={setPlacement} />
        <SelectControl label="extrapolation" value={extrapolation} options={EXTRAPOLATIONS} onChange={setExtrapolation} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="Both models are linear. One gets x itself, the other the spline columns of x. Degree 0 gives steps, 1 straight pieces, 3 a smooth curve. Outside the vertical lines there is no data, and extrapolation decides what happens."
    >
      <Card>
        <Plot title="Linear model on spline columns and on x" xDomain={SPLINE_DOMAIN} yDomain={[-3, 6]} xLabel="x" yLabel="y" height={310}>
          {scale => output && <>
            {output.samples.map(([x, y], index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={-1} size={2.6} />)}
            {output.range.map((x, index) => <Marker key={index} scale={scale} x={x} color="var(--color-fd-border)" />)}
            <Curve scale={scale} x={output.grid} y={output.truth} color="currentColor" dashed width={1.4} />
            <Curve scale={scale} x={output.grid} y={output.line} color={SERIES[1]} />
            <Curve scale={scale} x={output.grid} y={output.spline} color={SERIES[0]} width={2.6} />
          </>}
        </Plot>
        <Legend items={[
          { label: 'RidgeRegression on spline columns (curved)', color: SERIES[0], shape: 'line' },
          { label: 'LinearRegression on x (straight)', color: SERIES[1], shape: 'line' },
          { label: 'True curve (dashed)', color: 'currentColor', shape: 'line' },
          { label: 'Crosses: training rows' },
        ]} />
      </Card>
      <Card title="The columns that SplineTransformer creates from x">
        <Plot title="Spline basis functions" xDomain={SPLINE_DOMAIN} yDomain={[0, 1.05]} xLabel="x" height={170}>
          {scale => output?.basis.map((values, index) =>
            <Curve key={index} scale={scale} x={output.grid} y={values} color={SERIES[index % SERIES.length]} dashed={index % 2 === 1} />)}
        </Plot>
      </Card>
      <Metrics items={[
        { label: 'Columns made from x', value: output?.basis.length ?? '—' },
        { label: 'Error with spline columns', value: fixed(output?.rmse.spline), note: 'RMSE to the true curve' },
        { label: 'Error of the straight line', value: fixed(output?.rmse.line), note: 'RMSE to the true curve' },
      ]} />
    </DemoLayout>
  );
}

function Encoded({ title, encoded, output, series }: { title: string; encoded: number[] | undefined; output: EncodeOutput | null; series: number }) {
  // The same axes in both plots, so that their shapes can be compared.
  const xDomain = around(output ? [...output.naive, ...output.crossFitted] : [], 1.2);
  return (
    <Card title={title}>
      <Plot title={title} xDomain={xDomain} yDomain={around(output?.target ?? [], 3.5)} xLabel="Encoded city" yLabel="Target">
        {scale => encoded?.map((value, index) => <Mark key={index} x={scale.x(value)} y={scale.y(output!.target[index])} series={series} size={3.2} />)}
      </Plot>
    </Card>
  );
}

function TargetDemo({ picker }: PickerProps) {
  const [categories, setCategories] = useState(60);
  const [effect, setEffect] = useState(0);
  const [smooth, setSmooth] = useState(2);
  const [seed, setSeed] = useState(1);
  const input = useMemo<EncodeInput>(() => ({ kind: 'encode', categories, effect, smooth, seed }), [categories, effect, smooth, seed]);
  const { output, error, pending } = useEngine<EncodeInput, EncodeOutput>('preprocessing', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {picker}
        <RangeControl label="Cities" value={categories} min={2} max={120} onChange={setCategories} />
        <RangeControl label="Real city effect" value={effect} min={0} max={2} step={0.1} format={value => value ? value.toFixed(1) : 'none'} onChange={setEffect} />
        <RangeControl label="smooth" value={smooth} min={0} max={50} onChange={setSmooth} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="At first the city has no effect on the target. With few rows per city, the mean of a city still contains the target of each row, so the first plot shows a relation. fitTransform encodes each row from the other folds."
    >
      <Columns>
        <Encoded title="fit, then transform the same rows" encoded={output?.naive} output={output} series={1} />
        <Encoded title="fitTransform with cross-fitting" encoded={output?.crossFitted} output={output} series={0} />
      </Columns>
      <Metrics items={[
        { label: 'fit, then transform', value: fixed(output?.correlation.naive), note: 'correlation with the target' },
        { label: 'fitTransform', value: fixed(output?.correlation.crossFitted), note: 'correlation with the target' },
        { label: 'What new rows show', value: fixed(output?.correlation.fresh), note: 'correlation in 1500 new rows' },
      ]} />
    </DemoLayout>
  );
}

export function EncodersDemo() {
  const [transformer, setTransformer] = useState<keyof typeof transformerNames>('spline');
  const picker = <SelectControl label="Transformer" value={transformer} options={TRANSFORMERS} onChange={setTransformer} />;
  return transformer === 'spline' ? <SplineDemo picker={picker} /> : <TargetDemo picker={picker} />;
}
