'use client';

import { useEffect, useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, ButtonRow, Card, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import styles from './neuralNetwork.module.css';
import { Boundary, LossChart, NEGATIVE, NetworkDiagram, Note, POSITIVE, ProbabilityMap, ProbabilityScale } from './parts';
import {
  ALPHAS, DEFAULTS, DOMAIN, HOLDOUT, activationNames, datasetNames, epochFrames,
  type Input, type Judged, type Output,
} from './shared';

const DATASETS = toOptions(datasetNames);
const ACTIVATIONS = toOptions(activationNames);
const shownNames = { train: 'Training points', holdout: 'Holdout points' } as const;
const SHOWN = toOptions(shownNames);
const FRAME_MS = 350;

const PRESETS: { label: string; config: Input }[] = [
  { label: 'No hidden layer', config: { ...DEFAULTS, layers: 0 } },
  { label: 'One hidden layer', config: DEFAULTS },
  { label: 'Two layers for spirals', config: { ...DEFAULTS, dataset: 'spiral', layers: 2 } },
  { label: 'Overfit 30 points', config: { ...DEFAULTS, dataset: 'blobs', size: 30, layers: 3, neurons: 12, alpha: 0, epochs: 400 } },
];
const sameNetwork = (a: Input, b: Input) =>
  (Object.keys(DEFAULTS) as (keyof Input)[]).every(key => key === 'seed' || a[key] === b[key]);

const percent = (value: number | undefined) => value === undefined ? '—' : `${(value * 100).toFixed(1)}%`;

function countParameters({ layers, neurons }: Input) {
  if (!layers) return 3;
  return 3 * neurons + (layers - 1) * neurons * (neurons + 1) + neurons + 1;
}

function Points({ points, hollow, scale }: { points: Judged[]; hollow: boolean; scale: { x(v: number): number; y(v: number): number } }) {
  return points.map(({ x, y, label, missed }, index) => (
    <g key={index}>
      <Mark x={scale.x(x)} y={scale.y(y)} series={label} size={hollow ? 2.8 : 3.8} hollow={hollow} />
      {missed && <circle cx={scale.x(x)} cy={scale.y(y)} r={hollow ? 6 : 7.5} fill="none" stroke="var(--color-fd-foreground)" strokeWidth={1.4} />}
    </g>
  ));
}

export default function NeuralNetworkView(_: DemoViewProps) {
  const [config, setConfig] = useState<Input>(DEFAULTS);
  const [shown, setShown] = useState<keyof typeof shownNames>('train');
  // Position in the training playback; null shows the finished fit.
  const [frame, setFrame] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);

  const frames = useMemo(() => epochFrames(config.epochs), [config.epochs]);
  const epochs = frame === null ? config.epochs : frames[frame];
  const input = useMemo<Input>(() => ({ ...config, epochs }), [config, epochs]);
  const { output, error, pending } = useEngine<Input, Output>('neuralNetwork', input);
  const ready = !pending && !error && output?.lossCurve.length === epochs;

  useEffect(() => {
    if (!playing || frame === null || !ready) return;
    const timer = setTimeout(() => {
      if (frame + 1 < frames.length - 1) {
        setFrame(frame + 1);
      } else {
        setFrame(null);
        setPlaying(false);
      }
    }, FRAME_MS);
    return () => clearTimeout(timer);
  }, [playing, frame, ready, frames]);

  function showFinished() {
    setFrame(null);
    setPlaying(false);
  }
  function change(next: Partial<Input>) {
    setConfig(current => ({ ...current, ...next }));
    showFinished();
  }
  function togglePlaying() {
    if (!playing && frame === null) setFrame(0);
    setPlaying(!playing);
  }

  // Labels of the output describe the fit on screen, which can be older than the controls.
  const fitted = output?.input ?? input;
  const inStep = output && { grid: output.grid, columns: output.columns, rows: output.rows };

  return (
    <DemoLayout
      pending={pending && !playing} error={error}
      controls={<>
        <SelectControl label="Dataset" value={config.dataset} options={DATASETS} onChange={dataset => change({ dataset })} />
        <RangeControl label="Training points" value={config.size} min={20} max={200} step={10} onChange={size => change({ size })} />
        <RangeControl label="Hidden layers" value={config.layers} min={0} max={3} onChange={layers => change({ layers })} />
        {config.layers > 0 && <>
          <RangeControl label="Neurons per layer" value={config.neurons} min={1} max={12} onChange={neurons => change({ neurons })} />
          <SelectControl label="Activation" value={config.activation} options={ACTIVATIONS} onChange={activation => change({ activation })} />
        </>}
        <RangeControl label="L2 alpha" value={ALPHAS.indexOf(config.alpha as typeof ALPHAS[number])} min={0} max={ALPHAS.length - 1}
          format={index => String(ALPHAS[index])} onChange={index => change({ alpha: ALPHAS[index] })} />
        <RangeControl label="Epochs" value={config.epochs} min={10} max={400} step={10} onChange={value => change({ epochs: value })} />
        <SelectControl label="Show on the map" value={shown} options={SHOWN} onChange={setShown} />
      </>}
      hint="Try the four examples below, then change one setting at a time. The holdout points come from the same source as the training points, and the network never sees them during training."
    >
      <ButtonRow>
        {PRESETS.map(({ label, config: preset }) => (
          <Button key={label} pressed={sameNetwork(config, preset)} onClick={() => change(preset)}>{label}</Button>
        ))}
      </ButtonRow>
      <ButtonRow>
        <Button onClick={togglePlaying}>{playing ? 'Pause' : frame === null ? 'Train from the start' : 'Resume training'}</Button>
        {frame !== null && <Button onClick={showFinished}>Skip to the end</Button>}
        <Button onClick={() => change({ seed: config.seed + 1 })}>New starting weights</Button>
        <span className={styles.status}>Epoch {epochs} of {config.epochs}, starting weights {config.seed}</span>
      </ButtonRow>
      <div className={styles.workspace}>
        <div className={styles.stack}>
          <Card title="Predicted probability and decision boundary">
            <ProbabilityScale />
            <Plot title={`Decision surface on ${datasetNames[fitted.dataset]}`} xDomain={DOMAIN} yDomain={DOMAIN} xLabel="Feature x1" yLabel="Feature x2" height={440}>
              {scale => output && inStep && <>
                <ProbabilityMap scale={scale} {...inStep} />
                <Points points={output[shown]} hollow={shown === 'holdout'} scale={scale} />
                {output.line && <Boundary scale={scale} {...inStep} grid={output.line.grid} dashed />}
                <Boundary scale={scale} {...inStep} />
              </>}
            </Plot>
            <Legend items={[
              { label: 'Class 0', color: SERIES[0] },
              { label: 'Class 1', color: SERIES[1], shape: 'diamond' },
              { label: 'Wrong class', color: 'currentColor', shape: 'ring' },
              { label: 'Boundary (solid)', color: 'var(--color-fd-foreground)', shape: 'line' },
              ...(fitted.layers ? [{ label: 'Without a hidden layer (dotted)', color: 'var(--color-fd-muted-foreground)', shape: 'line' as const }] : []),
            ]} />
          </Card>
          {/* Busy during playback, so that a screen reader is not told about every step. */}
          <div aria-busy={playing || undefined}>
            <Metrics items={[
              { label: 'Training accuracy', value: percent(output?.trainAccuracy), note: `of ${fitted.size} points` },
              { label: 'Holdout accuracy', value: percent(output?.holdoutAccuracy), note: `of ${HOLDOUT} points` },
              ...(fitted.layers ? [{ label: 'Holdout accuracy without a hidden layer', value: percent(output?.line?.accuracy) }] : []),
              { label: 'Holdout log loss', value: fixed(output?.holdoutLoss, 3), note: 'lower is better' },
              { label: 'Weights and biases', value: countParameters(fitted), note: `for ${fitted.size} points` },
            ]} />
          </div>
        </div>
        <div className={styles.charts}>
          <Card title="Training loss per epoch">
            {output && <LossChart curve={output.lossCurve} epochs={Math.max(config.epochs, output.lossCurve.length)} />}
            <Note>Cross-entropy plus the L2 penalty, averaged over the training batches of each epoch.</Note>
          </Card>
          {output?.weights && (
            <Card title="Network and its fitted weights">
              <NetworkDiagram weights={output.weights} />
              <Legend items={[
                { label: 'Positive weight (solid)', color: POSITIVE, shape: 'line' },
                { label: 'Negative weight (dashed)', color: NEGATIVE, shape: 'line' },
              ]} />
              <Note>
                {fitted.layers
                  ? 'A wider line is a larger weight, compared with the largest one in this network. Biases are not drawn.'
                  : 'MLPClassifier needs a hidden layer, so this is fitted with a single identity unit, which also gives a straight boundary. The two lines are the combined weights.'}
              </Note>
            </Card>
          )}
        </div>
      </div>
    </DemoLayout>
  );
}
