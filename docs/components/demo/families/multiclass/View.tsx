'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, Card, Columns, DataTable, DemoLayout, demoStyles, fixed, Legend, Mark, Metrics, Plot, RangeControl, Regions, SelectControl, SERIES,
  toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { Hatch, Panel } from './parts';
import {
  DOMAIN, MIN_BIN, SURE, arrangementNames, baseNames, calibratedBaseNames, calibrationNames, classCenter, classNames,
  type Arrangement, type Base, type CalibratedBase, type Calibration, type CalibrationInput, type CalibrationOutput, type Quality,
  type StrategyInput, type StrategyOutput, type StrategyResult,
} from './shared';

const percent = (value: number, digits = 0) => `${fixed(value * 100, digits)}%`;
const ARRANGEMENTS = toOptions(arrangementNames);
const BASES = toOptions(baseNames);
const CALIBRATED_BASES = toOptions(calibratedBaseNames);
const FILLS: Record<number, string> = Object.fromEntries(classNames.map((_, index) => [index, SERIES[index]]));

function scoringNote({ base, classes, hasScores, flat }: StrategyOutput) {
  if (!hasScores) {
    return `The version of @kanaries/ml that runs here is 1.x, where ${baseNames[base]} returns labels without scores. OneVsRestClassifier then takes the first class whose model says yes, and class A if none does. From 2.0 on, ${baseNames[base]} has scores and the class with the highest one wins.`;
  }
  const tie = flat > 1 ? ` Here ${flat} of the ${classes} models found no useful line and give every held-out point almost the same score, so tiny differences decide between their classes.` : '';
  const rule = `OneVsRestClassifier compares the scores of its models, so a point that none or several of them claim goes to the class with the highest score.${tie}`;
  return base === 'linearSvc' ? `${rule} In 1.x LinearSVC returned labels without scores, and the first class whose model said yes won.` : rule;
}

function StrategyPanel({ name, output, result }: { name: string; output: StrategyOutput; result: StrategyResult }) {
  const disagreement = output.rest.grid.map((label, index) => label !== output.one.grid[index]);
  return (
    <Card title={name}>
      <Panel title={`Regions that ${name} assigns to ${output.classes} classes`} xDomain={DOMAIN} yDomain={DOMAIN}>
        {scale => <>
          <Regions scale={scale} grid={result.grid} columns={output.columns} rows={output.rows} fills={FILLS} />
          <Hatch scale={scale} mask={disagreement} columns={output.columns} rows={output.rows} />
          {output.samples.map(({ x, y, label }, index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={label} size={2.8} />)}
          {classNames.slice(0, output.classes).map((label, index) => {
            const [x, y] = classCenter(output.arrangement, index, output.classes);
            return (
              <text key={label} x={scale.x(x)} y={scale.y(y)} dy="0.35em" textAnchor="middle" fontSize={17} fontWeight={700} fill="currentColor"
                stroke="var(--color-fd-background)" strokeWidth={4} paintOrder="stroke">{label}</text>
            );
          })}
        </>}
      </Panel>
    </Card>
  );
}

function StrategyDemo() {
  const [arrangement, setArrangement] = useState<Arrangement>('row');
  const [classes, setClasses] = useState(5);
  const [base, setBase] = useState<Base>('svcLinear');
  const [spread, setSpread] = useState(0.45);
  const input = useMemo<StrategyInput>(() => ({ kind: 'strategy', arrangement, classes, base, spread }), [arrangement, classes, base, spread]);
  const { output, error, pending } = useEngine<StrategyInput, StrategyOutput>('multiclass', input);
  const differing = output ? output.rest.grid.filter((label, index) => label !== output.one.grid[index]).length / output.rest.grid.length : 0;
  const describe = (name: string, training: string, result: StrategyResult) =>
    [name, percent(result.correct / output!.heldOut, 1), `${result.models}, ${training}`, result.rowsPerModel];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Arrangement" value={arrangement} options={ARRANGEMENTS} onChange={setArrangement} />
        <SelectControl label="Binary classifier" value={base} options={BASES} onChange={setBase} />
        <RangeControl label="Classes" value={classes} min={3} max={6} onChange={setClasses} />
        <RangeControl label="Spread of each class" value={spread} min={0.2} max={0.9} step={0.05} format={value => value.toFixed(2)} onChange={setSpread} />
      </>}
      hint="In a row, no single line separates an inner class from all the others, but a line fits between any two of them. Arrange the classes around a circle, or use the RBF kernel, and one-vs-rest has an easy job too."
    >
      {output && <>
        <Columns>
          <StrategyPanel name="OneVsRestClassifier" output={output} result={output.rest} />
          <StrategyPanel name="OneVsOneClassifier" output={output} result={output.one} />
        </Columns>
        <Legend items={[
          { label: 'Letters: the center of each class' },
          { label: `Hatched: the strategies disagree (${percent(differing)} of the plot)` },
        ]} />
        <DataTable caption="Both strategies in numbers" columns={['Strategy', 'Held-out points right', 'Binary models', 'Training rows per model']} rows={[
          describe('OneVsRestClassifier', 'one per class', output.rest),
          describe('OneVsOneClassifier', 'one per pair', output.one),
        ]} />
        <Metrics items={[
          { label: 'Claimed by one one-vs-rest model', value: output.claims.one, note: `of ${output.heldOut} held-out points` },
          { label: 'Claimed by none', value: output.claims.none },
          { label: 'Claimed by several', value: output.claims.several },
        ]} />
        <p className={demoStyles.hint}>{scoringNote(output)}</p>
      </>}
    </DemoLayout>
  );
}

const CURVES: Record<Calibration, { series: number; dash?: string; shape: 'circle' | 'diamond' | 'square' }> = {
  none: { series: 1, dash: '6 4', shape: 'diamond' },
  sigmoid: { series: 0, shape: 'circle' },
  isotonic: { series: 2, dash: '2 3', shape: 'square' },
};
const CALIBRATION_HINTS: Record<CalibratedBase, string> = {
  bayes: 'Two features carry the signal; each redundant feature is a noisy copy of one of them. GaussianNB treats every copy as new evidence and becomes too sure of itself. Set the redundant features to 0 and it needs no calibration.',
  boosting: 'Boosted trees also follow the noise of the training sample, so their extreme probabilities are right less often than they claim.',
  svc: 'SVC has a decisionFunction but no probabilities, so there is no curve before calibration. CalibratedClassifierCV turns its scores into probabilities.',
};
const UNIT = [-0.03, 1.03] as const;

const qualityRow = (name: string, { brier, logLoss, accuracy, sure, sureRight }: Quality) => [
  name, brier.toFixed(3), logLoss.toFixed(3), percent(accuracy, 1),
  sure ? `${sure.toLocaleString('en-US')}, ${percent(sureRight / sure, 1)} right` : 'none',
];

function CalibrationDemo() {
  const [base, setBase] = useState<CalibratedBase>('bayes');
  const [redundant, setRedundant] = useState(4);
  const [size, setSize] = useState(600);
  const [seed, setSeed] = useState(1);
  const input = useMemo<CalibrationInput>(() => ({ kind: 'calibration', base, redundant, size, seed }), [base, redundant, size, seed]);
  const { output, error, pending } = useEngine<CalibrationInput, CalibrationOutput>('multiclass', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Base classifier" value={base} options={CALIBRATED_BASES} onChange={setBase} />
        <RangeControl label="Redundant features" value={redundant} min={0} max={10} onChange={setRedundant} />
        <RangeControl label="Training samples" value={size} min={100} max={1000} step={100} onChange={setSize} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint={CALIBRATION_HINTS[base]}
    >
      <Card title="Reliability on held-out data">
        <Plot title="Reliability diagram: observed share of class 1 against predicted probability" xDomain={UNIT} yDomain={UNIT}
          xLabel="Predicted probability of class 1" yLabel="Observed share of class 1">
          {scale => <>
            <line x1={scale.x(0)} y1={scale.y(0)} x2={scale.x(1)} y2={scale.y(1)} stroke="currentColor" strokeWidth={1} opacity={0.5} />
            {output?.results.map(({ calibration, curve }) => {
              const { series, dash } = CURVES[calibration];
              return (
                <g key={calibration}>
                  <polyline points={curve.map(({ predicted, observed }) => `${scale.x(predicted)},${scale.y(observed)}`).join(' ')}
                    fill="none" stroke={SERIES[series]} strokeWidth={2} strokeDasharray={dash} />
                  {curve.map(({ predicted, observed, count }, index) => (
                    <Mark key={index} x={scale.x(predicted)} y={scale.y(observed)} series={series} size={5}
                      title={`${calibrationNames[calibration]}: ${count} points predicted at ${percent(predicted)}, ${percent(observed)} of them are class 1`} />
                  ))}
                </g>
              );
            })}
          </>}
        </Plot>
        <Legend items={[
          ...(output?.results ?? []).map(({ calibration }) => ({
            label: calibrationNames[calibration], color: SERIES[CURVES[calibration].series], shape: CURVES[calibration].shape,
          })),
          { label: 'Thin line: predictions that match reality', color: 'currentColor', shape: 'line' },
        ]} />
      </Card>
      {output && <>
        <DataTable caption="Quality of the probabilities on held-out data"
          columns={['Probabilities', 'Brier score', 'Log loss', 'Accuracy', `At least ${percent(SURE)} sure`]}
          rows={[
            ...output.results.map(({ calibration, quality }) => qualityRow(calibrationNames[calibration], quality)),
            qualityRow('True probabilities', output.truth),
          ]} />
        <p className={demoStyles.hint}>
          Measured on {output.heldOut.toLocaleString('en-US')} held-out points; lower is better for the Brier score and the log loss, and the last row
          shows about the best that any model can reach. Groups of fewer than {MIN_BIN} points are not drawn. Isotonic regression can predict
          exactly 0 or 1, and a single wrong prediction of that kind costs a lot of log loss.
        </p>
      </>}
    </DemoLayout>
  );
}

export default function MulticlassView({ id }: DemoViewProps) {
  return id === 'probability-calibration' ? <CalibrationDemo /> : <StrategyDemo />;
}
