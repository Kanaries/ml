'use client';

import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  Button, ButtonRow, Card, DemoLayout, demoStyles, fixed, Legend, Mark, NOISE, Plot, RangeControl, SelectControl, SERIES, toOptions,
  type Domain, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import styles from './boosting.module.css';
import {
  CELL, DATA_END, DEFAULTS, GRID, modelNames, NOISE_LEVEL, ROUNDS, truth, X_DOMAIN,
  type Input, type Model, type Output, type Point,
} from './shared';

const MODELS = toOptions(modelNames);
const STEP_MS = 500;
const ENSEMBLE = SERIES[1];
const TREE = SERIES[2];
const TRAINING = SERIES[0];
const HOLDOUT = SERIES[3];
const TRUTH = GRID.map(truth);

/** A piecewise constant function on GRID, drawn with vertical jumps. */
function stepPath(values: number[], scale: PlotScale) {
  let path = '';
  values.forEach((value, index) => {
    if (index === 0) path += `M${scale.x(GRID[0] - CELL / 2)} ${scale.y(value)}`;
    else if (Math.abs(value - values[index - 1]) > 1e-9) path += `H${scale.x(GRID[index] - CELL / 2)}V${scale.y(value)}`;
  });
  return `${path}H${scale.x(X_DOMAIN[1])}`;
}

const linePath = (points: Point[], scale: PlotScale) =>
  points.map(({ x, y }, index) => `${index ? 'L' : 'M'}${scale.x(x)} ${scale.y(y)}`).join('');

const trees = (count: number) => `${count} ${count === 1 ? 'tree' : 'trees'}`;

function extent(values: number[], margin: number): Domain {
  return [Math.min(...values) - margin, Math.max(...values) + margin];
}

function NoData({ scale }: { scale: PlotScale }) {
  const left = scale.x(DATA_END);
  const right = scale.x(X_DOMAIN[1]);
  return (
    <>
      <rect x={left} y={scale.top} width={right - left} height={scale.height} fill="currentColor" opacity={0.06} />
      <g className={demoStyles.axis}><text x={(left + right) / 2} y={scale.top + 14} textAnchor="middle">no data here</text></g>
    </>
  );
}

function EnsemblePlot({ output, round, domain }: { output: Output; round: number; domain: Domain }) {
  return (
    <Card title={round === 0 ? 'Prediction before the first tree: a constant' : `Prediction after ${trees(round)}`}>
      <Plot title={`Ensemble prediction after ${trees(round)}, with the training data`} xDomain={X_DOMAIN} yDomain={domain} xLabel="x" yLabel="y" height={330}>
        {scale => <>
          <NoData scale={scale} />
          {output.holdout.map(({ x, y }, index) => <circle key={index} cx={scale.x(x)} cy={scale.y(y)} r={1.7} fill={NOISE} opacity={0.6} />)}
          <path d={linePath(GRID.map((x, index) => ({ x, y: TRUTH[index] })), scale)} fill="none" stroke="currentColor" strokeWidth={1.3} strokeDasharray="4 4" opacity={0.6} />
          {output.training.map(({ x, y }, index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={0} size={3.6} />)}
          <path d={stepPath(output.rounds[round].prediction, scale)} fill="none" stroke={ENSEMBLE} strokeWidth={2.4} />
        </>}
      </Plot>
      <Legend items={[
        { label: 'Ensemble prediction (solid)', color: ENSEMBLE, shape: 'line' },
        { label: 'True function (dashed)', color: 'currentColor', shape: 'line' },
        { label: 'Training point', color: TRAINING },
        { label: 'Holdout point (small)', color: NOISE },
      ]} />
    </Card>
  );
}

function TreePlot({ output, round, domain }: { output: Output; round: number; domain: Domain }) {
  const { learningRate } = output;
  const { tree } = output.rounds[round];
  // The tree of round r was fitted to what round r - 1 left over. Round 0 shows what tree 1 will see.
  const { residuals } = output.rounds[Math.max(0, round - 1)];
  return (
    <Card title={tree ? `Tree ${round}, fitted to the residuals of round ${round - 1}` : 'Residuals that tree 1 will be fitted to'}>
      <Plot title={tree ? `Residuals of round ${round - 1} and tree ${round}` : 'Residuals of the constant prediction'} xDomain={X_DOMAIN} yDomain={domain} xLabel="x" yLabel="Residual" height={230}>
        {scale => <>
          <NoData scale={scale} />
          <line x1={scale.left} x2={scale.left + scale.width} y1={scale.y(0)} y2={scale.y(0)} stroke="currentColor" strokeWidth={1} opacity={0.5} />
          {residuals.map((residual, index) => <Mark key={index} x={scale.x(output.training[index].x)} y={scale.y(residual)} series={0} size={3} hollow />)}
          {tree && <>
            <path d={stepPath(tree.values, scale)} fill="none" stroke={TREE} strokeWidth={2.2} />
            <path d={stepPath(tree.values.map(value => value * learningRate), scale)} fill="none" stroke={ENSEMBLE} strokeWidth={1.8} strokeDasharray="5 3" />
          </>}
        </>}
      </Plot>
      <Legend items={[
        { label: 'Residual of a training point', color: TRAINING, shape: 'ring' },
        { label: 'New tree (solid)', color: TREE, shape: 'line' },
        { label: `Part that is added, ${learningRate.toFixed(2)} of it (dashed)`, color: ENSEMBLE, shape: 'line' },
      ]} />
    </Card>
  );
}

function ErrorPlot({ output, round, onPick }: { output: Output; round: number; onPick(round: number): void }) {
  const { rounds, best } = output;
  const lowest = rounds[best].holdoutError;
  const highest = Math.max(...rounds.map(entry => Math.max(entry.trainingError, entry.holdoutError)));
  // The first rounds can be so far off that the rise after the best round would vanish.
  const top = Math.min(highest * 1.05, lowest * 3);
  const curve = (key: 'trainingError' | 'holdoutError') => rounds.map((entry, index) => ({ x: index, y: entry[key] }));
  return (
    <Card title={`Error by round${top < highest ? ' (the axis cuts off the first rounds)' : ''}`}>
      <Plot title={`Training and holdout error by round, lowest holdout error at round ${best}`} xDomain={[0, ROUNDS]} yDomain={[0, top]} xLabel="Round (trees)" yLabel="RMSE" height={230}
        onPick={x => onPick(Math.round(x))}>
        {scale => <>
          <line x1={scale.left} x2={scale.left + scale.width} y1={scale.y(NOISE_LEVEL)} y2={scale.y(NOISE_LEVEL)} stroke="currentColor" strokeWidth={1.2} strokeDasharray="2 4" opacity={0.7} />
          <line x1={scale.x(round)} x2={scale.x(round)} y1={scale.top} y2={scale.top + scale.height} stroke="currentColor" strokeWidth={1.4} />
          <path d={linePath(curve('trainingError'), scale)} fill="none" stroke={TRAINING} strokeWidth={2} strokeDasharray="7 3" />
          <path d={linePath(curve('holdoutError'), scale)} fill="none" stroke={HOLDOUT} strokeWidth={2.2} />
          <Mark x={scale.x(best)} y={scale.y(lowest)} series={3} size={5.5} title={`Lowest holdout error: round ${best}`} />
        </>}
      </Plot>
      <Legend items={[
        { label: 'Holdout error (solid)', color: HOLDOUT, shape: 'line' },
        { label: 'Training error (dashed)', color: TRAINING, shape: 'line' },
        { label: `Triangle: best round, ${best}` },
        { label: 'Vertical line: current round' },
        { label: `Dotted: noise in the data, ${NOISE_LEVEL.toFixed(2)}` },
      ]} />
    </Card>
  );
}

/** The Metrics of the kit, but silent for screen readers while the rounds play. */
function RoundMetrics({ playing, items }: { playing: boolean; items: { label: string; value: ReactNode; note?: string }[] }) {
  return (
    <dl className={demoStyles.metrics} aria-live={playing ? 'off' : 'polite'}>
      {items.map(({ label, value, note }, index) => (
        <div key={index}><dt>{label}</dt><dd>{value}{note && <small> {note}</small>}</dd></div>
      ))}
    </dl>
  );
}

export default function BoostingView() {
  const [model, setModel] = useState<Model>(DEFAULTS.model);
  const [learningRate, setLearningRate] = useState(DEFAULTS.learningRate);
  const [maxDepth, setMaxDepth] = useState(DEFAULTS.maxDepth);
  const [lambda, setLambda] = useState(DEFAULTS.lambda);
  const [seed, setSeed] = useState(DEFAULTS.seed);
  const [round, setRound] = useState(1);
  const [playing, setPlaying] = useState(false);
  const input = useMemo<Input>(() => ({ model, learningRate, maxDepth, lambda, seed }), [model, learningRate, maxDepth, lambda, seed]);
  const { output, error, pending } = useEngine<Input, Output>('boosting', input);

  useEffect(() => {
    // Wait for the result of the current settings, so that no round goes by unseen.
    if (!playing || pending) return;
    const timer = setTimeout(() => {
      setRound(round + 1);
      if (round + 1 >= ROUNDS) setPlaying(false);
    }, STEP_MS);
    return () => clearTimeout(timer);
  }, [playing, pending, round]);

  /** Fixed over the rounds, so that the residuals visibly shrink. */
  const domains = useMemo(() => output && {
    y: extent([...output.training, ...output.holdout].map(point => point.y).concat(TRUTH, output.rounds.flatMap(entry => entry.prediction)), 0.2),
    residual: extent([0, ...output.rounds.flatMap(entry => entry.residuals), ...output.rounds.flatMap(entry => entry.tree?.values ?? [])], 0.2),
  }, [output]);

  function goTo(next: number) {
    setPlaying(false);
    setRound(Math.max(0, Math.min(ROUNDS, next)));
  }

  function togglePlay() {
    if (!playing && round === ROUNDS) setRound(0);
    setPlaying(!playing);
  }

  const current = output?.rounds[round];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Model" value={model} options={MODELS} onChange={setModel} />
        <RangeControl label="Learning rate" value={learningRate} min={0.05} max={1} step={0.05} format={value => value.toFixed(2)} onChange={setLearningRate} />
        <RangeControl label="Tree depth" value={maxDepth} min={1} max={6} onChange={setMaxDepth} />
        {model === 'xgboost' && <RangeControl label="Lambda" value={lambda} min={0} max={20} onChange={setLambda} />}
        <Button onClick={() => setSeed(value => value + 1)}>New sample</Button>
      </>}
      hint={`Each round fits a tree to the residuals and adds a part of it to the prediction. Press Next round a few times, then compare the best round with round ${ROUNDS}. Click the error plot to jump to a round.`}
    >
      <div className={styles.stepper}>
        <ButtonRow>
          <Button onClick={() => goTo(round - 1)} disabled={round === 0}>Previous round</Button>
          <Button onClick={() => goTo(round + 1)} disabled={round === ROUNDS}>Next round</Button>
          <Button onClick={togglePlay}>{playing ? 'Pause' : 'Play'}</Button>
          <Button onClick={() => output && goTo(output.best)} disabled={!output || pending}>Go to the best round</Button>
        </ButtonRow>
        <RangeControl label="Round" value={round} min={0} max={ROUNDS} format={value => `${value} of ${ROUNDS}`} onChange={goTo} />
      </div>
      {output && current && domains && (
        <div className={styles.panels}>
          <div className={styles.stack}>
            <EnsemblePlot output={output} round={round} domain={domains.y} />
            <RoundMetrics playing={playing} items={[
              { label: `Training RMSE, round ${round}`, value: fixed(current.trainingError) },
              { label: `Holdout RMSE, round ${round}`, value: fixed(current.holdoutError) },
              { label: 'Best round on the holdout', value: output.best, note: `RMSE ${fixed(output.rounds[output.best].holdoutError)}` },
              { label: round === 0 ? 'Leaf values' : `Leaf values of tree ${round}`, value: current.tree ? current.tree.leafValues : 'no tree', note: current.tree ? `up to ${fixed(current.tree.largest)} in size` : undefined },
            ]} />
          </div>
          <div className={styles.stack}>
            <TreePlot output={output} round={round} domain={domains.residual} />
            <ErrorPlot output={output} round={round} onPick={goTo} />
          </div>
        </div>
      )}
    </DemoLayout>
  );
}
