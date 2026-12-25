'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, Card, CheckControl, Columns, DataTable, DemoLayout, demoStyles, fixed, Heatmap, Legend, Mark, Metrics, NOISE, Plot, RangeControl,
  SelectControl, SERIES, toOptions, type Domain, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { BarList, ColumnMapping, Note } from './parts';
import {
  CITIES, GROUP_COLUMNS, LEAK_DATASETS, LEAK_FOLDS, LEAK_NEW_ROWS, LEAK_ROWS, NEW_ROW, REPEATS, SELECTOR_FEATURES, SIGNALS, SINGLE_COLUMN,
  TABLE, UNION_COLUMNS, UNION_DRAWS, actionNames, branchNames, inspectionFeatures, leakNames, regressorNames, rowNames, selectorModelNames,
  selectorNames, signalOf, tableColumns, univariateFeatures,
  type Action, type Branch, type ColumnBlock, type ColumnsInput, type ColumnsOutput, type InspectionInput, type InspectionOutput, type Leak,
  type LeakageInput, type LeakageOutput, type RegressorName, type Remainder, type Rows, type SelectorModel, type SelectorName,
  type SelectorsInput, type SelectorsOutput, type TableColumn, type UnionInput, type UnionOutput, type UnivariateInput, type UnivariateOutput,
  type UnivariateScore,
} from './shared';

const percent = (value: number) => `${Math.round(value * 100)}%`;
const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
const line = (scale: PlotScale, xs: number[], ys: number[]) => xs.map((x, index) => `${scale.x(x)},${scale.y(ys[index])}`).join(' ');

/** The range of the values with some air around it. */
function paddedDomain(values: number[]): Domain {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const padding = Math.max((high - low) * 0.08, 0.05);
  return [low - padding, high + padding];
}

const REGRESSORS = toOptions(regressorNames);
const ROWS = toOptions(rowNames);
const INSPECTED = inspectionFeatures.map(({ name, truth }, index) => ({ value: String(index), label: `${name} (${truth})` }));

function InspectionDemo() {
  const [model, setModel] = useState<RegressorName>('forest');
  const [rows, setRows] = useState<Rows>('test');
  const [feature, setFeature] = useState(1);
  const [noise, setNoise] = useState(1);
  const input = useMemo<InspectionInput>(() => ({ kind: 'inspection', model, rows, feature, noise }), [model, rows, feature, noise]);
  const { output, error, pending } = useEngine<InspectionInput, InspectionOutput>('selection', input);
  const shown = inspectionFeatures[output?.feature ?? feature].name;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Model" value={model} options={REGRESSORS} onChange={setModel} />
        <SelectControl label="Rows to inspect" value={rows} options={ROWS} onChange={setRows} />
        <SelectControl label="Partial dependence of" value={String(feature)} options={INSPECTED} onChange={value => setFeature(Number(value))} />
        <RangeControl label="Noise in the target" value={noise} min={0} max={3} step={0.25} format={value => fixed(value)} onChange={setNoise} />
      </>}
      hint="Switch to LinearRegression: the importance of x2 falls to about zero although x2 matters, because importance describes the model and not the data. With noise at 3, compare held-out and training rows: on training rows a tree ensemble also gives x3 some importance."
    >
      {output && <>
        <Card title={`Permutation importance: drop in R² when a column is shuffled (${REPEATS} repeats)`}>
          <BarList label="Permutation importance of each feature" items={output.importances.map(({ mean: value, std }, index) => ({
            label: inspectionFeatures[index].name, note: `true effect: ${inspectionFeatures[index].truth}`, value, spread: std, series: index,
            text: `${fixed(value)} ± ${fixed(std)}`,
          }))} />
          <Note>A drop above 1 is possible, because R² is negative when predictions are worse than the mean of the target.</Note>
        </Card>
        <Card title={`Partial dependence of ${shown}: average prediction when every row gets the same ${shown}`}>
          <Plot title={`Partial dependence of ${shown} for ${regressorNames[output.model]} and for the true function`} height={280}
            xDomain={[-2, 2]} yDomain={paddedDomain([...output.dependence.model, ...output.dependence.truth, 0, 4])} xLabel={shown} yLabel="Average prediction">
            {scale => <>
              <polyline points={line(scale, output.dependence.grid, output.dependence.truth)} fill="none" stroke={NOISE} strokeWidth={2.5} strokeDasharray="7 5" />
              <polyline points={line(scale, output.dependence.grid, output.dependence.model)} fill="none" stroke={SERIES[output.feature]} strokeWidth={2.5} />
            </>}
          </Plot>
          <Legend items={[
            { label: `${regressorNames[output.model]} (solid)`, color: SERIES[output.feature], shape: 'line' },
            { label: 'True function (dashed)', color: NOISE, shape: 'line' },
          ]} />
        </Card>
        <Metrics items={[
          { label: 'R² on held-out rows', value: fixed(output.score.test) },
          { label: 'R² on training rows', value: fixed(output.score.train) },
        ]} />
      </>}
    </DemoLayout>
  );
}

const SELECTOR_MODELS = toOptions(selectorModelNames);
const SELECTORS = Object.keys(selectorNames) as SelectorName[];

function SelectorsDemo() {
  const [model, setModel] = useState<SelectorModel>('ridge');
  const [keep, setKeep] = useState(2);
  const [copies, setCopies] = useState(true);
  const [seed, setSeed] = useState(1);
  const input = useMemo<SelectorsInput>(() => ({ kind: 'selectors', model, keep, copies, seed }), [model, keep, copies, seed]);
  const { output, error, pending } = useEngine<SelectorsInput, SelectorsOutput>('selection', input);
  const describe = (feature: number) => {
    const signal = signalOf(feature, output!.copies);
    return signal < 0 ? 'noise' : `${SIGNALS[signal].name} × ${SIGNALS[signal].weight}`;
  };
  const covered = (features: number[]) => new Set(features.map(feature => signalOf(feature, output!.copies)).filter(signal => signal >= 0)).size;
  const score = (selector: SelectorName) => {
    const kept = output!.kept[selector];
    return {
      label: `R² on new rows: ${selectorNames[selector]}`, value: fixed(output!.score[selector]),
      note: `${kept.length} ${kept.length === 1 ? 'feature' : 'features'}, ${covered(kept)} of ${SIGNALS.length} signals`,
    };
  };
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Model inside the selectors" value={model} options={SELECTOR_MODELS} onChange={setModel} />
        <RangeControl label="Features to keep" value={keep} min={1} max={SELECTOR_FEATURES} onChange={setKeep} />
        <CheckControl label="x5 to x7 are near-copies of x1" checked={copies} onChange={setCopies} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="A linear model divides the weight of signal A among its near-copies. SelectFromModel ranks that one fit, so each copy can look weak. RFE fits again after each removal, and the weight moves to the copies that remain. RFECV chooses the number of features itself. Then keep 4: RFE can hold on to a spare copy and lose a weak signal."
    >
      {output && <>
        <Card title="Kept features against the truth (signal × its weight in the target)">
          <DataTable caption="Features kept by each selector" columns={['Feature', 'Truth', ...SELECTORS.map(selector => selectorNames[selector]), 'Importance in one fit']}
            rows={output.importances.map((importance, feature) => [
              `x${feature + 1}`, describe(feature),
              ...SELECTORS.map(selector => output.kept[selector].includes(feature)
                ? <strong key={selector}>kept</strong>
                : selector === 'rfe' ? `rank ${output.ranking[feature]}` : 'dropped'),
              fixed(importance),
            ])} />
          <Note>The higher the RFE rank, the earlier the feature was removed.</Note>
        </Card>
        <Metrics items={[...SELECTORS.map(score), {
          label: 'R² on new rows: no selection', value: fixed(output.score.all), note: `${SELECTOR_FEATURES} features`,
        }]} />
        <Card title="RFECV: cross-validated R² by number of features">
          <Plot title="Cross-validated score of RFECV by number of features" height={240} xDomain={[0.5, SELECTOR_FEATURES + 0.5]}
            yDomain={paddedDomain(output.curve.map(point => point.score))} xLabel="Number of features" yLabel="Mean R² of 5 folds">
            {scale => <>
              <line x1={scale.x(output.kept.rfecv.length)} x2={scale.x(output.kept.rfecv.length)} y1={scale.top} y2={scale.top + scale.height}
                stroke={SERIES[1]} strokeWidth={1.6} strokeDasharray="5 4" />
              <polyline points={line(scale, output.curve.map(point => point.count), output.curve.map(point => point.score))} fill="none" stroke={SERIES[0]} strokeWidth={2} />
              {output.curve.map(point => (
                <Mark key={point.count} x={scale.x(point.count)} y={scale.y(point.score)} series={point.count === output.kept.rfecv.length ? 1 : 0}
                  size={point.count === output.kept.rfecv.length ? 5.5 : 4} title={`${point.count} ${point.count === 1 ? 'feature' : 'features'}: ${fixed(point.score)}`} />
              ))}
            </>}
          </Plot>
          <Legend items={[
            { label: 'Score with this many features', color: SERIES[0] },
            { label: `Chosen by RFECV: ${output.kept.rfecv.length}`, color: SERIES[1], shape: 'diamond' },
          ]} />
        </Card>
      </>}
    </DemoLayout>
  );
}

const UNIVARIATE_FEATURES = univariateFeatures.map(({ name, truth }, index) => ({ value: String(index), label: `${name} (${truth})` }));
const PAIR = [3, 4];
const VALUE_DOMAIN = [-5, 5] as const;

function ScoreCard({ title, result, digits }: { title: string; result: UnivariateScore; digits: number }) {
  return (
    <Card title={title}>
      <BarList label={title} items={result.scores.map((value, index) => {
        const kept = result.kept.includes(index);
        return {
          label: univariateFeatures[index].name, note: univariateFeatures[index].truth, value, hollow: !kept, series: kept ? 0 : 7,
          text: <>{fixed(value, digits)}<small>{kept ? 'kept' : 'dropped'}</small></>,
        };
      })} />
    </Card>
  );
}

function UnivariateDemo() {
  const [keep, setKeep] = useState(3);
  const [rows, setRows] = useState(200);
  const [seed, setSeed] = useState(1);
  const [feature, setFeature] = useState(2);
  const input = useMemo<UnivariateInput>(() => ({ kind: 'univariate', keep, rows, seed }), [keep, rows, seed]);
  const { output, error, pending } = useEngine<UnivariateInput, UnivariateOutput>('selection', input);
  const paired = PAIR.includes(feature);
  const partner = PAIR[0] + PAIR[1] - feature;
  const { name, truth } = univariateFeatures[feature];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Features to keep (k)" value={keep} min={1} max={univariateFeatures.length} onChange={setKeep} />
        <RangeControl label="Training rows" value={rows} min={40} max={400} step={20} onChange={setRows} />
        <SelectControl label="Feature to plot" value={String(feature)} options={UNIVARIATE_FEATURES} onChange={value => setFeature(Number(value))} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="The F test compares class means, so it can overlook x3, whose class 1 lies on both sides of class 0. Mutual information finds it. Neither score is made to find x4 and x5: each feature is judged alone, and alone they carry no information."
    >
      {output && <>
        <Columns>
          <ScoreCard title="fClassif: F statistic" result={output.f} digits={1} />
          <ScoreCard title="mutualInfoClassif: nats" result={output.mutualInfo} digits={2} />
        </Columns>
        <Metrics items={[
          { label: `Accuracy with the ${output.f.kept.length} best by F`, value: percent(output.f.accuracy), note: 'on 400 new rows' },
          { label: `Accuracy with the ${output.mutualInfo.kept.length} best by mutual information`, value: percent(output.mutualInfo.accuracy), note: 'on 400 new rows' },
          { label: 'Accuracy with all 8 features', value: percent(output.allFeatures), note: 'same decision tree' },
        ]} />
        <Card title={paired ? 'x4 and x5 together: the classes split by whether the signs match' : `${name} in each class: ${truth}`}>
          <Plot title={paired ? 'x4 and x5 by class' : `Values of ${name} by class`} height={paired ? 320 : 220} xDomain={VALUE_DOMAIN}
            yDomain={paired ? VALUE_DOMAIN : [-0.5, 1.5]} xLabel={name} yLabel={paired ? univariateFeatures[partner].name : 'Class (points spread out)'}>
            {scale => output.X.map((row, index) => (
              <Mark key={index} x={scale.x(row[feature])} series={output.y[index]} size={3.2}
                // Spread the points of a class vertically so that they do not hide each other.
                y={scale.y(paired ? row[partner] : output.y[index] + (index * 0.618 % 1 - 0.5) * 0.6)} />
            ))}
          </Plot>
          <Legend items={[{ label: 'Class 0', color: SERIES[0] }, { label: 'Class 1', color: SERIES[1], shape: 'diamond' }]} />
          <p className={demoStyles.hint}>F test p-value of {name}: {output.f.pValues[feature] < 0.001 ? 'below 0.001' : fixed(output.f.pValues[feature], 3)}</p>
        </Card>
      </>}
    </DemoLayout>
  );
}

const LEAKS = toOptions(leakNames);

function LeakageDemo() {
  const [leak, setLeak] = useState<Leak>('selection');
  const [features, setFeatures] = useState(500);
  const [keep, setKeep] = useState(10);
  const [informative, setInformative] = useState(0);
  const input = useMemo<LeakageInput>(() => ({ kind: 'leakage', leak, features, keep, informative }), [leak, features, keep, informative]);
  const { output, error, pending } = useEngine<LeakageInput, LeakageOutput>('selection', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Step fitted on all rows first" value={leak} options={LEAKS} onChange={setLeak} />
        <RangeControl label="Features to choose from" value={features} min={50} max={1000} step={50} onChange={setFeatures} />
        <RangeControl label="Features kept" value={keep} min={1} max={30} onChange={setKeep} />
        <RangeControl label="Features with a real signal" value={informative} min={0} max={5} onChange={setInformative} />
      </>}
      hint="Go down to 50 features and the wrong score falls, because fewer noise features match the labels of the test folds by chance. Then switch the step to scaling: it leaks as well, but it never sees the labels, so here it changes little. Add real signal to see the Pipeline score rise with the true one."
    >
      <Card title={`${LEAK_FOLDS}-fold accuracy on ${LEAK_DATASETS} simulated datasets of ${LEAK_ROWS} rows`}>
        <Plot title="Cross-validated accuracy with the step outside and inside the folds" height={300} xDomain={[0.5, LEAK_DATASETS + 0.5]} yDomain={[0, 1]}
          xLabel="Simulated dataset" yLabel="Cross-validated accuracy">
          {scale => <>
            <line x1={scale.left} x2={scale.left + scale.width} y1={scale.y(0.5)} y2={scale.y(0.5)} stroke="currentColor" strokeWidth={1.4} strokeDasharray="6 4" />
            {output?.outside.map((outside, index) => (
              <g key={index}>
                <line x1={scale.x(index + 1)} x2={scale.x(index + 1)} y1={scale.y(outside)} y2={scale.y(output.inside[index])} stroke={NOISE} strokeWidth={1.4} />
                <Mark x={scale.x(index + 1)} y={scale.y(outside)} series={1} size={5} title={`Outside the folds: ${percent(outside)}`} />
                <Mark x={scale.x(index + 1)} y={scale.y(output.inside[index])} series={0} size={5} title={`Pipeline: ${percent(output.inside[index])}`} />
              </g>
            ))}
          </>}
        </Plot>
        <Legend items={[
          { label: `${leakNames[output?.leak ?? leak]} fitted on all rows first`, color: SERIES[1], shape: 'diamond' },
          { label: 'Every step inside the Pipeline', color: SERIES[0] },
          { label: 'Coin flip (dashed)', color: 'currentColor', shape: 'line' },
        ]} />
      </Card>
      <Metrics items={[
        { label: 'Step outside the folds', value: output ? percent(mean(output.outside)) : '—', note: 'mean of the datasets' },
        { label: 'Pipeline in each fold', value: output ? percent(mean(output.inside)) : '—', note: 'mean of the datasets' },
        { label: 'Final model on new rows', value: output ? percent(mean(output.actual)) : '—', note: `${LEAK_NEW_ROWS} rows per dataset` },
      ]} />
    </DemoLayout>
  );
}

const options = (...actions: Action[]) => actions.map(value => ({ value, label: actionNames[value] }));
const ACTIONS: Record<TableColumn, { value: Action; label: string }[]> = {
  age: options('standard', 'minmax', 'passthrough', 'drop', 'unlisted'),
  member: options('unlisted', 'passthrough', 'drop'),
  income: options('standard', 'minmax', 'passthrough', 'drop'),
  city: options('onehot', 'passthrough', 'drop'),
};
const REMAINDERS = toOptions<Remainder>({ passthrough: "'passthrough'", drop: "'drop'" });
const INCOME = tableColumns.indexOf('income');
const blockLabel = ({ name, action }: ColumnBlock) => `${name}: ${name === 'remainder' ? action : actionNames[action as Action].replaceAll("'", '')}`;
const outputLabel = ({ input, category }: ColumnBlock['outputs'][number]) =>
  category === undefined ? tableColumns[input] : `${tableColumns[input]} = ${CITIES[category]}`;
const cell = (value: number) => Number.isInteger(value) ? String(value) : fixed(value);
const inputRow = (row: number[]) => row.map((value, index) => tableColumns[index] === 'city' ? `${CITIES[value]} (${value})` : value);

function ColumnsDemo() {
  const [actions, setActions] = useState<Record<TableColumn, Action>>({ age: 'standard', member: 'unlisted', income: 'standard', city: 'onehot' });
  const [remainder, setRemainder] = useState<Remainder>('passthrough');
  const input = useMemo<ColumnsInput>(() => ({ kind: 'columns', actions, remainder }), [actions, remainder]);
  const { output, error, pending } = useEngine<ColumnsInput, ColumnsOutput>('selection', input);
  const outputs = output?.blocks.flatMap(block => block.outputs) ?? [];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {tableColumns.map(column => (
          <SelectControl key={column} label={column} value={actions[column]} options={ACTIONS[column]}
            onChange={action => setActions(current => ({ ...current, [column]: action }))} />
        ))}
        <SelectControl label="remainder" value={remainder} options={REMAINDERS} onChange={setRemainder} />
      </>}
      hint="Output columns follow the order of the transformers, not of the table, and the remainder comes last. The matrix must be numeric, so city is stored as a code; with 'passthrough' a model would read that code as a quantity."
    >
      {output && <>
        <Card title="Where each column goes">
          <ColumnMapping title={`Input columns ${tableColumns.join(', ')} mapped to ${outputs.length} output columns: ${outputs.map(outputLabel).join(', ') || 'none'}`}
            inputs={[...tableColumns]} blocks={output.blocks.map(block => ({ label: blockLabel(block), inputs: block.inputs, outputs: block.outputs.map(outputLabel) }))} />
        </Card>
        <Card title="Input">
          <DataTable caption="Input table" columns={['Row', ...tableColumns]}
            rows={[...TABLE.map((row, index) => [String(index + 1), ...inputRow(row)]), [<strong key="new">New</strong>, ...inputRow(NEW_ROW)]]} />
        </Card>
        <Card title="Output of transform">
          <DataTable caption="Output matrix" columns={['Row', ...outputs.map(outputLabel)]}
            rows={[...output.matrix.map((row, index) => [String(index + 1), ...row.map(cell)]), [<strong key="new">New</strong>, ...output.newRow.map(cell)]]} />
        </Card>
        <p className={demoStyles.hint}>The new row was not part of fit. It is transformed with the means, ranges and categories of rows 1 to {TABLE.length}.</p>
        <Metrics items={[
          { label: 'Output columns', value: outputs.length, note: `from ${tableColumns.length}` },
          { label: 'Income share of the squared distance between input rows', value: percent(output.distance.before[INCOME]), note: 'city left out' },
          { label: 'Income share between output rows', value: output.distance.after.length ? percent(output.distance.after[INCOME]) : '—' },
        ]} />
      </>}
    </DemoLayout>
  );
}

const BRANCHES = Object.keys(branchNames) as Branch[];
const branchSeries: Record<Branch, number> = { pca: 0, best: 1, union: 2, raw: 7 };

function UnionDemo() {
  const [components, setComponents] = useState(1);
  const [keep, setKeep] = useState(2);
  const [single, setSingle] = useState(0.5);
  const [rows, setRows] = useState(40);
  const input = useMemo<UnionInput>(() => ({ kind: 'union', components, keep, single, rows }), [components, keep, single, rows]);
  const { output, error, pending } = useEngine<UnionInput, UnionOutput>('selection', input);
  const labels = output?.columns.map(({ branch, index }) => branch === 'pca' ? `pca: ${index + 1}` : `best: x${index + 1}`) ?? [];
  const origin = ({ branch, index }: UnionOutput['columns'][number]) => {
    if (branch === 'pca') return 'principal component';
    if (index === SINGLE_COLUMN) return 'the single column';
    return index < GROUP_COLUMNS ? 'one of the 12' : 'noise';
  };
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Signal in the single column" value={single} min={0} max={1} step={0.1} format={percent} onChange={setSingle} />
        <RangeControl label="PCA components" value={components} min={1} max={4} onChange={setComponents} />
        <RangeControl label="SelectKBest k" value={keep} min={1} max={6} onChange={setKeep} />
        <RangeControl label="Training rows" value={rows} min={30} max={120} step={10} onChange={setRows} />
      </>}
      hint={`Columns x1 to x${GROUP_COLUMNS} each hold a noisy trace of the shared signal, x${SINGLE_COLUMN + 1} holds the other one, and the rest is noise. PCA averages the traces but ignores the target; SelectKBest judges one column at a time. Move the signal to 0% or 100% and one branch is enough.`}
    >
      {output && <>
        <Card title={`R² of RidgeRegression on 200 new rows, mean of ${UNION_DRAWS} simulated datasets`}>
          <BarList label="Score of each feature set" max={1} items={BRANCHES.map(branch => ({
            label: branchNames[branch], value: output.scores[branch], text: fixed(output.scores[branch]), series: branchSeries[branch], hollow: branch === 'raw',
          }))} />
        </Card>
        <Metrics items={[
          { label: 'Union better than both branches', value: output.wins, note: `of ${UNION_DRAWS} datasets` },
          { label: 'Columns into the model', value: output.columns.length, note: `from ${UNION_COLUMNS}` },
        ]} />
        <Card title="Output of FeatureUnion: first five rows of the first dataset">
          <Heatmap caption="Output matrix of FeatureUnion" columns={labels} format={value => fixed(value, 1)}
            rows={output.matrix.map((values, index) => ({ label: `Row ${index + 1}`, values }))} />
        </Card>
        <Card title="Weight of each output column in the model of the first dataset (per standard deviation)">
          <BarList label="Model weight of each output column" items={output.columns.map((column, index) => ({
            label: labels[index], note: origin(column), value: output.weights[index], text: fixed(output.weights[index]), series: branchSeries[column.branch],
          }))} />
        </Card>
      </>}
    </DemoLayout>
  );
}

export default function SelectionView({ id }: DemoViewProps) {
  switch (id) {
    case 'recursive-feature-elimination': return <SelectorsDemo />;
    case 'select-k-best': return <UnivariateDemo />;
    case 'pipeline-leakage': return <LeakageDemo />;
    case 'column-transformer': return <ColumnsDemo />;
    case 'feature-union': return <UnionDemo />;
    default: return <InspectionDemo />;
  }
}
