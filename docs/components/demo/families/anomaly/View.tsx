'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, ButtonRow, Card, Columns, CoordinateForm, DataTable, DemoLayout, Ellipse, fixed, Heatmap, Legend, Mark, Metrics, Plot,
  RangeControl, Regions, SelectControl, SERIES, toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { IsolationDemo } from './IsolationView';
import {
  CUTOFF, DOMAIN, datasetNames, detectorNames, estimatorNames, makeSamples,
  type CovarianceInput, type CovarianceOutput, type Dataset, type DetectInput, type DetectOutput, type Detector,
  type Estimator, type Fitted, type RobustInput, type RobustOutput, type Sample,
} from './shared';

const percent = (value: number) => `${Math.round(value * 100)}%`;
const DETECTORS = toOptions(detectorNames);
const DATASETS = toOptions(datasetNames);
const ESTIMATORS = toOptions(estimatorNames);
const MAX_ADDED = 20;

const INLIER = SERIES[0];
const OUTLIER = SERIES[1];

function Samples({ samples, flags, scale }: { samples: Sample[]; flags: boolean[] | undefined; scale: { x(v: number): number; y(v: number): number } }) {
  return samples.map(({ x, y, planted }, index) => (
    <g key={index}>
      <Mark x={scale.x(x)} y={scale.y(y)} series={flags?.[index] ? 1 : 0} size={flags?.[index] ? 4.4 : 3.4} />
      {planted && <circle cx={scale.x(x)} cy={scale.y(y)} r={8} fill="none" stroke="currentColor" strokeWidth={1.2} />}
    </g>
  ));
}

const LEGEND = [
  { label: 'Called inlier', color: INLIER },
  { label: 'Called outlier', color: OUTLIER, shape: 'diamond' as const },
  { label: 'Planted outlier', color: 'currentColor', shape: 'ring' as const },
];

function DetectorDemo({ initial }: { initial: Detector }) {
  const [detector, setDetector] = useState<Detector>(initial);
  const [dataset, setDataset] = useState<Dataset>(initial === 'lof' ? 'density' : 'ellipse');
  const [neighbors, setNeighbors] = useState(20);
  const [contamination, setContamination] = useState(0.05);
  const [added, setAdded] = useState<Sample[]>([]);
  const samples = useMemo(() => [...makeSamples(dataset, 7), ...added], [dataset, added]);
  const input = useMemo<DetectInput>(
    () => ({ kind: 'detect', detector, samples, neighbors, contamination }),
    [detector, samples, neighbors, contamination],
  );
  const { output, error, pending } = useEngine<DetectInput, DetectOutput>('anomaly', input);
  const planted = samples.filter(sample => sample.planted).length;
  const found = samples.filter((sample, index) => sample.planted && output?.flags[index]).length;
  const flagged = output?.flags.filter(Boolean).length ?? 0;

  function add(x: number, y: number) {
    if (Math.abs(x) <= DOMAIN[1] && Math.abs(y) <= DOMAIN[1]) {
      setAdded(current => current.length < MAX_ADDED ? [...current, { x, y, planted: false }] : current);
    }
  }

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Detector" value={detector} options={DETECTORS} onChange={setDetector} />
        <SelectControl label="Dataset" value={dataset} options={DATASETS} onChange={value => { setDataset(value); setAdded([]); }} />
        {detector === 'lof' && <RangeControl label="Neighbors" value={neighbors} min={2} max={50} onChange={setNeighbors} />}
        <RangeControl label="Contamination" value={contamination} min={0.01} max={0.2} step={0.01} format={percent} onChange={setContamination} />
      </>}
      hint="Click the plot to add an observation. The shaded area is where the fitted model would call a new point an outlier."
    >
      <Card>
        <Plot title={`${detectorNames[detector]} outlier region`} xDomain={DOMAIN} yDomain={DOMAIN} xLabel="Feature 1" yLabel="Feature 2" onPick={add}>
          {scale => <>
            {output && <Regions scale={scale} grid={output.grid} columns={output.columns} rows={output.rows} fills={{ 1: OUTLIER }} />}
            <Samples samples={samples} flags={output?.flags} scale={scale} />
          </>}
        </Plot>
        <Legend items={LEGEND} />
      </Card>
      <ButtonRow>
        <Button onClick={() => setAdded(current => current.slice(0, -1))} disabled={!added.length}>Undo last point</Button>
        <span>{added.length} of {MAX_ADDED} points added</span>
      </ButtonRow>
      <CoordinateForm xDomain={DOMAIN} yDomain={DOMAIN} xLabel="Feature 1" yLabel="Feature 2" disabled={added.length >= MAX_ADDED} onAdd={add} />
      <Metrics items={[
        { label: 'Flagged', value: output ? flagged : '—', note: `of ${samples.length}` },
        { label: 'Planted outliers found', value: output ? found : '—', note: `of ${planted}` },
        { label: 'Other points flagged', value: output ? flagged - found : '—' },
      ]} />
    </DemoLayout>
  );
}

function RobustDemo() {
  const [share, setShare] = useState(0.15);
  const [seed, setSeed] = useState(1);
  const input = useMemo<RobustInput>(() => ({ kind: 'robust', share, seed }), [share, seed]);
  const { output, error, pending } = useEngine<RobustInput, RobustOutput>('anomaly', input);
  const caught = (fit: Fitted) => output!.samples.filter((sample, index) => sample.planted && fit.flags[index]).length;
  const marked = (fit: Fitted) => output!.samples.filter((sample, index) => !sample.planted && fit.flags[index]).length;
  const planted = output?.samples.filter(sample => sample.planted).length ?? 0;
  const clean = (output?.samples.length ?? 0) - planted;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Share of outliers" value={share} min={0} max={0.4} step={0.05} format={percent} onChange={setShare} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="Both ellipses use the cutoff that holds 97.5% of Gaussian data if the covariance is exact. A point outside the robust ellipse is drawn as an outlier. MinCovDet estimates from the most compact part of the sample, so with few outliers its ellipse comes out somewhat small and also marks clean points."
    >
      <Card>
        <Plot title="Robust and empirical covariance ellipses" xDomain={DOMAIN} yDomain={DOMAIN} xLabel="Feature 1" yLabel="Feature 2">
          {scale => output && <>
            <Samples samples={output.samples} flags={output.robust.flags} scale={scale} />
            <Ellipse scale={scale} mean={output.empirical.location} covariance={output.empirical.covariance} radius={Math.sqrt(CUTOFF)} color={SERIES[4]} dashed />
            <Ellipse scale={scale} mean={output.robust.location} covariance={output.robust.covariance} radius={Math.sqrt(CUTOFF)} color={SERIES[2]} />
          </>}
        </Plot>
        <Legend items={[
          { label: 'MinCovDet (solid)', color: SERIES[2], shape: 'line' },
          { label: 'EmpiricalCovariance (dashed)', color: SERIES[4], shape: 'dashed' },
          ...LEGEND,
        ]} />
      </Card>
      <Metrics items={[
        { label: 'Outliers caught by MinCovDet', value: output ? caught(output.robust) : '—', note: `of ${planted}` },
        { label: 'Caught by EmpiricalCovariance', value: output ? caught(output.empirical) : '—', note: `of ${planted}` },
        { label: 'Clean points marked by MinCovDet', value: output ? marked(output.robust) : '—', note: `of ${clean}` },
        { label: 'Marked by EmpiricalCovariance', value: output ? marked(output.empirical) : '—', note: `of ${clean}` },
      ]} />
    </DemoLayout>
  );
}

const names = Array.from({ length: 8 }, (_, index) => `x${index + 1}`);
const toRows = (matrix: number[][]) => matrix.map((values, index) => ({ label: names[index], values }));

function CovarianceDemo() {
  const [estimator, setEstimator] = useState<Estimator>('ledoitWolf');
  const [size, setSize] = useState(24);
  const [shrinkage, setShrinkage] = useState(0.2);
  const [alpha, setAlpha] = useState(0.15);
  const [seed, setSeed] = useState(1);
  const input = useMemo<CovarianceInput>(
    () => ({ kind: 'covariance', estimator, size, shrinkage, alpha, seed }),
    [estimator, size, shrinkage, alpha, seed],
  );
  const { output, error, pending } = useEngine<CovarianceInput, CovarianceOutput>('anomaly', input);
  const best = output && Math.min(...output.errors.map(entry => entry.error));
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Estimator" value={estimator} options={ESTIMATORS} onChange={setEstimator} />
        <RangeControl label="Samples" value={size} min={10} max={200} step={2} onChange={setSize} />
        <RangeControl label="ShrunkCovariance shrinkage" value={shrinkage} min={0} max={1} step={0.05} format={value => value.toFixed(2)} onChange={setShrinkage} />
        <RangeControl label="GraphicalLasso alpha" value={alpha} min={0.02} max={0.5} step={0.01} format={value => value.toFixed(2)} onChange={setAlpha} />
        <Button onClick={() => setSeed(current => current + 20)}>New sample</Button>
      </>}
      hint="Only neighboring variables depend on each other directly. With few samples the empirical estimate invents correlations; shrinkage removes part of them."
    >
      {output && <>
        <Columns>
          <Card title="True covariance"><Heatmap caption="True covariance" columns={names} rows={toRows(output.truth)} format={value => fixed(value, 1)} /></Card>
          <Card title={`Estimate of ${estimatorNames[estimator]}`}><Heatmap caption="Estimated covariance" columns={names} rows={toRows(output.estimate)} format={value => fixed(value, 1)} /></Card>
        </Columns>
        <Metrics items={[
          { label: 'Shrinkage used', value: output.shrinkage === null ? 'none' : output.shrinkage.toFixed(2) },
          { label: 'Pairs linked in the precision matrix', value: output.edges.kept, note: `of ${output.edges.possible}, ${output.edges.real} are real` },
        ]} />
        <Card title="Average error over 20 samples of this size (lower is better)">
          <DataTable caption="Error of each estimator" columns={['Estimator', 'Distance to the true covariance']}
            rows={output.errors.map(entry => [estimatorNames[entry.estimator], `${entry.error.toFixed(2)}${entry.error === best ? ' (lowest)' : ''}`])} />
        </Card>
      </>}
    </DemoLayout>
  );
}

export default function AnomalyView({ id }: DemoViewProps) {
  if (id === 'isolation-forest-paths') return <IsolationDemo />;
  if (id === 'min-cov-det') return <RobustDemo />;
  if (id === 'covariance-estimators') return <CovarianceDemo />;
  return <DetectorDemo initial={id === 'elliptic-envelope' ? 'envelope' : 'lof'} />;
}
