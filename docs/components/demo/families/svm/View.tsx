'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, ButtonRow, Card, CoordinateForm, DemoLayout, demoStyles, fixed, Legend, Mark, Metrics, Plot,
  RangeControl, SelectControl, SERIES, toOptions, type LegendItem, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import type { Line, Polygon } from './contours';
import {
  HOLDOUT_SIZE, X_DOMAIN, Y_DOMAIN, cValues, datasetNames, gammaValues, kernelNames, trainingSamples,
  type Dataset, type Input, type Kernel, type Label, type Output, type Refit, type Removal, type Sample,
} from './shared';

const DATASETS = toOptions(datasetNames);
const KERNELS = toOptions(kernelNames);
const MAX_ADDED = 20;
const BEFORE = SERIES[4];
const tint = (label: Label) => `color-mix(in srgb, ${SERIES[label]} 18%, var(--color-fd-background))`;
const classNames = ['Class 0', 'Class 1'] as const;

const change = (value: number) => value < 0.0001 ? 'less than 0.0001' : `at most ${fixed(value, value < 0.1 ? 4 : 2)}`;
const share = (value: number) => value > 0 && value < 0.001 ? 'less than 0.1%' : `${fixed(value * 100, 1)}%`;

function toPath(lines: (Line | Polygon)[], scale: PlotScale, close = '') {
  return lines.map(line => {
    let path = '';
    for (let i = 0; i < line.length; i += 2) path += `${i ? 'L' : 'M'}${scale.x(line[i])} ${scale.y(line[i + 1])}`;
    return path + close;
  }).join('');
}

function changeText({ largestChange, interceptOnly }: Refit) {
  const size = `The decision function between the margin lines changed by ${change(largestChange)}.`;
  if (largestChange < 0.001 || !interceptOnly) return size;
  return `${size} Only the intercept moved: with these settings a range of intercepts is equally good, and the solver takes the middle of the range.`;
}

function status({ input: { removal }, count, full, refit }: Output) {
  const support = full.support.length;
  if (removal === 'others' && refit) {
    if (!refit.removed.length) return `All ${count} training points are support vectors with these settings, so there is nothing to remove.`;
    return `Refitted without the ${refit.removed.length} points that are not support vectors: ${share(refit.changedArea)} of the plot changed class. ${changeText(refit)}`;
  }
  if (removal === 'support') {
    return refit
      ? `Refitted without the ${support} support vectors: ${share(refit.changedArea)} of the plot changed class, and other points became support vectors. ${changeText(refit)}`
      : 'Without the support vectors fewer than two classes are left, so there is nothing to fit. The plot still shows the model of all points.';
  }
  if (removal === 'last' && refit) {
    const isSupport = full.support.includes(count - 1);
    const balanced = isSupport && refit.largestChange < 0.001 ? ' The support vectors on the margin lines balanced it with other weights.' : '';
    return `Your last point is ${isSupport ? 'a support vector' : 'not a support vector'}. It changed the class of ${share(refit.changedArea)} of the plot. ${changeText(refit)}${balanced}`;
  }
  return `${support} of ${count} training points are support vectors. The other ${count - support} do not appear in the decision function.`;
}

export default function SvmView(_props: DemoViewProps) {
  const [dataset, setDataset] = useState<Dataset>('outlier');
  const [kernel, setKernel] = useState<Kernel>('linear');
  const [cIndex, setCIndex] = useState(cValues('linear').indexOf(1));
  const [gammaIndex, setGammaIndex] = useState(gammaValues('rbf').indexOf(1));
  const [added, setAdded] = useState<Sample[]>([]);
  const [label, setLabel] = useState<Label>(0);
  const [removed, setRemoved] = useState<'none' | 'others' | 'support'>('none');

  const gammas = gammaValues(kernel);
  const cs = cValues(kernel);
  const c = cs[Math.min(cIndex, cs.length - 1)];
  const gamma = gammas[Math.min(gammaIndex, gammas.length - 1)];
  const removal: Removal = removed === 'none' && added.length ? 'last' : removed;
  const input = useMemo<Input>(
    () => ({ dataset, added, kernel, c, gamma, removal }),
    [dataset, added, kernel, c, gamma, removal],
  );
  const { output, error, pending } = useEngine<Input, Output>('svm', input);
  // The result of the previous input stays while the next one is computed, so everything drawn belongs to its input.
  const drawn = output?.input ?? input;
  const samples = useMemo(() => trainingSamples(drawn.dataset, drawn.added), [drawn]);

  const refit = output && drawn.removal !== 'last' ? output.refit : null;
  const shown = refit ?? output?.full;
  const support = new Set(shown?.support);
  const gone = new Set(refit?.removed);
  const total = output ? output.count - gone.size : 0;

  function add(x: number, y: number) {
    if (x < X_DOMAIN[0] || x > X_DOMAIN[1] || y < Y_DOMAIN[0] || y > Y_DOMAIN[1] || added.length >= MAX_ADDED) return;
    setAdded(current => [...current, { x, y, label }]);
    setRemoved('none');
  }

  const legend: LegendItem[] = [
    { label: classNames[0], color: SERIES[0] },
    { label: classNames[1], color: SERIES[1], shape: 'diamond' },
    { label: 'Support vector', color: 'currentColor', shape: 'ring' },
    { label: 'Decision line, f = 0 (solid)', color: 'currentColor', shape: 'line' },
    { label: 'Margin lines, f = -1 and +1 (dashed)', color: 'currentColor', shape: 'line' },
    { label: 'Shading: predicted class' },
    ...refit ? [
      { label: 'Decision line of all points (wide band)', color: BEFORE, shape: 'line' as const },
      { label: 'Small hollow marks: removed points' },
    ] : [],
  ];

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Dataset" value={dataset} options={DATASETS} onChange={value => { setDataset(value); setAdded([]); setRemoved('none'); }} />
        <SelectControl label="Kernel" value={kernel} options={KERNELS} onChange={setKernel} />
        <RangeControl label="C" value={cs.indexOf(c)} min={0} max={cs.length - 1} format={index => String(cs[index])} onChange={setCIndex} />
        {kernel !== 'linear' && <RangeControl label="Gamma" value={gammas.indexOf(gamma)} min={0} max={gammas.length - 1}
          format={index => String(gammas[index])} onChange={setGammaIndex} />}
      </>}
      hint="Click the plot to add a point. Try one far behind the margin line of its own class, then one between the dashed lines, and compare what moves."
    >
      <Card>
        <Plot title={`Decision line, margin lines and support vectors of an SVC with the ${drawn.kernel} kernel`}
          xDomain={X_DOMAIN} yDomain={Y_DOMAIN} xLabel="Feature 1" yLabel="Feature 2" height={428} onPick={add}>
          {scale => <>
            {shown && <>
              <rect x={scale.left} y={scale.top} width={scale.width} height={scale.height} fill={tint(0)} />
              <path d={toPath(shown.positive, scale, 'Z')} fill={tint(1)} shapeRendering="crispEdges" />
              {refit && <path d={toPath(output!.full.zero, scale)} fill="none" stroke={BEFORE} strokeWidth={9} strokeOpacity={0.6} />}
              <path d={toPath([...shown.lower, ...shown.upper], scale)} fill="none" stroke="currentColor" strokeWidth={1.4} strokeDasharray="6 4" />
              <path d={toPath(shown.zero, scale)} fill="none" stroke="currentColor" strokeWidth={2.2} />
            </>}
            {samples.map((sample, index) => (
              <g key={index} opacity={gone.has(index) ? 0.45 : 1}>
                <Mark x={scale.x(sample.x)} y={scale.y(sample.y)} series={sample.label} size={gone.has(index) ? 2.4 : 3.8} hollow={gone.has(index)} />
                {support.has(index) && <circle cx={scale.x(sample.x)} cy={scale.y(sample.y)} r={8} fill="none" stroke="currentColor" strokeWidth={1.5} />}
              </g>
            ))}
          </>}
        </Plot>
        <Legend items={legend} />
      </Card>
      {output && <p className={demoStyles.hint} aria-live="polite">{status(output)}</p>}
      <ButtonRow>
        <Button pressed={removed === 'others'} onClick={() => setRemoved('others')}>Remove points that are not support vectors</Button>
        <Button pressed={removed === 'support'} onClick={() => setRemoved('support')}>Remove the support vectors instead</Button>
        <Button onClick={() => setRemoved('none')} disabled={removed === 'none'}>Put all points back</Button>
      </ButtonRow>
      <Metrics items={[
        { label: 'Support vectors', value: shown?.support.length ?? '—', note: output ? `of ${total} points` : undefined },
        drawn.kernel === 'rbf'
          ? { label: 'Reach of a point, 1 / √gamma', value: fixed(1 / Math.sqrt(drawn.gamma)), note: 'axis units' }
          : { label: 'Margin width, 2 / ‖w‖', value: fixed(shown?.marginWidth), note: drawn.kernel === 'linear' ? 'axis units' : 'linear kernel only' },
        { label: 'Inside the margin or misclassified', value: shown?.violations ?? '—', note: output ? `of ${total} points` : undefined },
        { label: 'Holdout accuracy', value: shown ? `${fixed(shown.holdoutAccuracy * 100, 1)}%` : '—', note: `on ${HOLDOUT_SIZE} new points` },
      ]} />
      <ButtonRow>
        <span>New points:</span>
        {classNames.map((name, index) => (
          <Button key={name} pressed={label === index} onClick={() => setLabel(index as Label)}>{name}</Button>
        ))}
        <Button onClick={() => setAdded(current => current.slice(0, -1))} disabled={!added.length}>Undo last point</Button>
        <span>{added.length} of {MAX_ADDED} added</span>
      </ButtonRow>
      <CoordinateForm xDomain={X_DOMAIN} yDomain={Y_DOMAIN} xLabel="Feature 1" yLabel="Feature 2" disabled={added.length >= MAX_ADDED} onAdd={add} />
    </DemoLayout>
  );
}
