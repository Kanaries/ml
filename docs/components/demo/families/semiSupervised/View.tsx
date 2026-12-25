'use client';

import { useMemo, useState, type ReactNode } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, Card, Columns, DataTable, DemoLayout, demoStyles, fixed, Legend, Mark, Metrics, NOISE, RangeControl, Regions,
  SelectControl, SERIES, toOptions, type LegendItem,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { Panel } from '../multiclass/parts';
import {
  ALPHAS, STEPS, baseNames, datasetNames, domains, graphNames,
  type Base, type Dataset, type Fitted, type Graph, type PropagateInput, type PropagateOutput, type Sample, type SelfTrainInput,
  type SelfTrainOutput, type SpreadInput, type SpreadOutput,
} from './shared';

const percent = (value: number, digits = 0) => `${fixed(value * 100, digits)}%`;
const DATASETS = toOptions(datasetNames);
const GRAPHS = toOptions(graphNames);
const BASES = toOptions(baseNames);
const FILLS: Record<number, string> = { 0: SERIES[0], 1: SERIES[1] };

const LEGEND: LegendItem[] = [
  { label: 'Class 0', color: SERIES[0] },
  { label: 'Class 1', color: SERIES[1], shape: 'diamond' },
  { label: 'Large and filled: labeled' },
  { label: 'Hollow: unlabeled, predicted right' },
  { label: 'Grey cross: unlabeled, predicted wrong' },
  { label: 'Background: what predict returns there' },
];

function Point({ sample, predicted, x, y }: { sample: Sample; predicted: number; x: number; y: number }) {
  if (sample.given !== -1) {
    const overruled = predicted === sample.given ? '' : `, overruled to ${predicted}`;
    return <>
      {sample.given !== sample.label && <circle cx={x} cy={y} r={11} fill="none" stroke="currentColor" strokeWidth={1.8} />}
      <Mark x={x} y={y} series={sample.given} size={6} title={`Labeled ${sample.given}${sample.given === sample.label ? '' : ', which is wrong'}${overruled}`} />
    </>;
  }
  if (predicted === -1) return <circle cx={x} cy={y} r={2.4} fill="var(--color-fd-background)" stroke={NOISE} />;
  return <Mark x={x} y={y} series={predicted === sample.label ? predicted : -1} size={2.8} hollow />;
}

function ResultPanel({ name, output, fitted }: {
  name: string; output: { dataset: Dataset; samples: Sample[]; columns: number; rows: number }; fitted: Fitted;
}) {
  const { x, y } = domains(output.dataset);
  // Labeled points last, so that nothing covers them.
  const order = output.samples.map((sample, index) => ({ sample, index })).sort((a, b) => Number(a.sample.given !== -1) - Number(b.sample.given !== -1));
  return (
    <Card title={name}>
      <Panel title={`${name}: predicted classes on ${datasetNames[output.dataset].toLowerCase()}`} xDomain={x} yDomain={y}>
        {scale => <>
          <Regions scale={scale} grid={fitted.grid} columns={output.columns} rows={output.rows} fills={FILLS} />
          {order.map(({ sample, index }) => (
            <Point key={index} sample={sample} predicted={fitted.predicted[index]} x={scale.x(sample.x)} y={scale.y(sample.y)} />
          ))}
        </>}
      </Panel>
    </Card>
  );
}

const accuracy = (label: string, correct: number, unlabeled: number) =>
  ({ label, value: percent(correct / unlabeled), note: `${correct} of ${unlabeled} unlabeled points` });

/** The controls that all three demos share, and their state. */
function useData(initialDataset: Dataset, initialPerClass: number, minimum: number) {
  const [dataset, setDataset] = useState<Dataset>(initialDataset);
  const [perClass, setPerClass] = useState(initialPerClass);
  const [seed, setSeed] = useState(1);
  const controls: ReactNode = <>
    <SelectControl label="Dataset" value={dataset} options={DATASETS} onChange={setDataset} />
    <RangeControl label="Labeled points per class" value={perClass} min={minimum} max={15} onChange={setPerClass} />
  </>;
  const redraw = <Button onClick={() => setSeed(current => current + 1)}>Label other points</Button>;
  return { dataset, perClass, seed, controls, redraw };
}

function PropagationDemo() {
  const { dataset, perClass, seed, controls, redraw } = useData('moons', 2, 1);
  const [graph, setGraph] = useState<Graph>('knn7');
  const [stepIndex, setStepIndex] = useState(STEPS.length - 1);
  const input = useMemo<PropagateInput>(
    () => ({ kind: 'propagate', dataset, graph, perClass, steps: STEPS[stepIndex], seed }),
    [dataset, graph, perClass, stepIndex, seed],
  );
  const { output, error, pending } = useEngine<PropagateInput, PropagateOutput>('semiSupervised', input);
  const unreached = output?.model.predicted.filter(label => label === -1).length ?? 0;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {controls}
        <SelectControl label="Similarity graph" value={graph} options={GRAPHS} onChange={setGraph} />
        <RangeControl label="Steps (maxIter)" value={stepIndex} min={0} max={STEPS.length - 1} format={index => `up to ${STEPS[index]}`} onChange={setStepIndex} />
        {redraw}
      </>}
      hint="Set the steps to 1 and raise them: in each step a point takes the average label of its neighbors, so labels travel along the shape. The points without a label are what makes the path. On the overlapping clusters, labels can leak from one class to the other."
    >
      {output && <>
        <Columns>
          <ResultPanel name="LabelPropagation" output={output} fitted={output.model} />
          <ResultPanel name="Labeled points only (1 nearest neighbor)" output={output} fitted={output.baseline} />
        </Columns>
        <Legend items={[...LEGEND, ...(unreached ? [{ label: `Small grey circle: no label has arrived (${unreached} points). The background is one step ahead and empty where predict finds none` }] : [])]} />
        <Metrics items={[
          accuracy('LabelPropagation', output.model.correct, output.unlabeled),
          accuracy('Labeled points only', output.baseline.correct, output.unlabeled),
          { label: 'Steps taken', value: output.steps, note: 'until settled or stopped' },
        ]} />
      </>}
    </DemoLayout>
  );
}

function SpreadingDemo() {
  const { dataset, perClass, seed, controls, redraw } = useData('moons', 8, 4);
  const [alphaIndex, setAlphaIndex] = useState(ALPHAS.length - 1);
  const [wrong, setWrong] = useState(3);
  const input = useMemo<SpreadInput>(
    () => ({ kind: 'spread', dataset, perClass, alpha: ALPHAS[alphaIndex], wrong, seed }),
    [dataset, perClass, alphaIndex, wrong, seed],
  );
  const { output, error, pending } = useEngine<SpreadInput, SpreadOutput>('semiSupervised', input);
  const wrongLabels = output?.samples.filter(({ given, label }) => given !== -1 && given !== label).length ?? 0;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {controls}
        <RangeControl label="Alpha" value={alphaIndex} min={0} max={ALPHAS.length - 1} format={index => ALPHAS[index].toFixed(2)} onChange={setAlphaIndex} />
        <RangeControl label="Wrong labels" value={wrong} min={0} max={3} onChange={setWrong} />
        {redraw}
      </>}
      hint="Alpha is the share of its label that a point takes from its neighbors; the rest is the label it was given. At a low alpha the given label outweighs the neighbors, so a wrong one stays. Close to 1 the neighbors can overrule it, and sometimes a right one too."
    >
      {output && <>
        <Columns>
          <ResultPanel name="LabelSpreading" output={output} fitted={output.model} />
          <ResultPanel name="LabelPropagation (given labels fixed)" output={output} fitted={output.propagation} />
        </Columns>
        <Legend items={[...LEGEND, { label: 'Labeled with the wrong class', color: 'currentColor', shape: 'ring' }]} />
        <Metrics items={[
          accuracy('LabelSpreading', output.model.correct, output.unlabeled),
          accuracy('LabelPropagation', output.propagation.correct, output.unlabeled),
          accuracy('1 nearest labeled point', output.baselineCorrect, output.unlabeled),
          { label: 'Wrong labels overruled', value: output.repaired, note: `of ${wrongLabels}` },
          { label: 'Right labels overruled', value: output.damaged, note: `of ${output.samples.length - output.unlabeled - wrongLabels}` },
        ]} />
      </>}
    </DemoLayout>
  );
}

const TERMINATIONS: Record<string, string> = {
  allLabeled: 'every point has a label',
  noChange: 'no remaining prediction exceeds the threshold',
  maxIter: 'the limit of 10 rounds is reached',
};

function SelfTrainingDemo() {
  const { dataset, perClass, seed, controls, redraw } = useData('rings', 4, 2);
  const [base, setBase] = useState<Base>('gaussianProcess');
  const [threshold, setThreshold] = useState(0.6);
  const input = useMemo<SelfTrainInput>(
    () => ({ kind: 'selfTrain', dataset, base, perClass, threshold, seed }),
    [dataset, base, perClass, threshold, seed],
  );
  const { output, error, pending } = useEngine<SelfTrainInput, SelfTrainOutput>('semiSupervised', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {controls}
        <SelectControl label="Base classifier" value={base} options={BASES} onChange={setBase} />
        <RangeControl label="Threshold" value={threshold} min={0.5} max={0.95} step={0.05} format={value => value.toFixed(2)} onChange={setThreshold} />
        {redraw}
      </>}
      hint="Self-training repeats what the base classifier believes, right or wrong. At a threshold of 0.5 every point gets its label in the first round, so later rounds cannot correct anything; at a high one the Gaussian process may add no point at all. Switch the base to GaussianNB: on the rings, its confident mistakes can feed the next round."
    >
      {output && <>
        <Columns>
          <ResultPanel name="SelfTrainingClassifier" output={output} fitted={output.model} />
          <ResultPanel name="Base classifier, labeled points only" output={output} fitted={output.baseline} />
        </Columns>
        <Legend items={LEGEND} />
        <Metrics items={[
          accuracy('SelfTrainingClassifier', output.model.correct, output.unlabeled),
          accuracy('Labeled points only', output.baseline.correct, output.unlabeled),
        ]} />
        {output.rounds.length > 0 && (
          <DataTable caption="Pseudo-labels added in each round" columns={['Round', 'Pseudo-labels added', 'Of these, right']}
            rows={output.rounds.map(({ added, correct }, index) => [index + 1, added, added ? `${correct} (${percent(correct / added)})` : '0'])} />
        )}
        <p className={demoStyles.hint}>
          {output.rounds.length ? 'Training ended because ' : 'No round added a pseudo-label, because '}
          {TERMINATIONS[output.termination] ?? output.termination}. Points left without a label: {output.left} of {output.unlabeled}.
        </p>
      </>}
    </DemoLayout>
  );
}

export default function SemiSupervisedView({ id }: DemoViewProps) {
  if (id === 'label-spreading') return <SpreadingDemo />;
  if (id === 'self-training-classifier') return <SelfTrainingDemo />;
  return <PropagationDemo />;
}
