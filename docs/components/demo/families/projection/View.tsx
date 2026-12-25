'use client';

import { useEffect, useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, ButtonRow, Card, Columns, DataTable, DemoLayout, demoStyles, fixed, Heatmap, Legend, Mark, Metrics, RangeControl, Regions,
  SelectControl, SERIES, toOptions, type Domain, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { evenTicks, Line, PixelGrid, PlotLabel, SmallPlot, Tile, Tiles } from './parts';
import {
  IMAGE_COUNT, IMAGE_SIDE, kernelNames, makeShape, matrixNames, maxRank, MISSING_WORDS, orderNames, POINTS, projectionNames,
  SENSOR_LOADINGS, SHAPE_DOMAIN, shapeNames, SIGNAL_LENGTH, SIGNAL_REPEATS, sourceNames, STREAM_DOMAIN, STREAM_SIZE, TERMS, VARIABLES,
  wideNames,
  type Cut, type DistanceInput, type DistanceOutput, type FactorInput, type FactorOutput, type Input, type Kernel, type KernelInput,
  type KernelOutput, type MatrixName, type Order, type PartsInput, type PartsOutput, type Projection, type Result, type Shape, type SignalInput,
  type SignalOutput, type SourceSet, type SparseInput, type SparseOutput, type StreamInput, type StreamOutput, type SvdInput,
  type SvdOutput, type WideData,
} from './shared';

const EMPTY = '—';
const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;
const twoDigits = (value: number) => value.toFixed(2);
const degrees = (value: number) => `${fixed(value, 1)}°`;

/** `output.input` holds the settings that the output belongs to. They differ from the controls while a run is pending. */
function useProjection<RunInput extends Input, RunResult extends Result>(input: RunInput) {
  return useEngine<RunInput, RunResult & { input: RunInput }>('projection', input);
}

function extent(values: number[]): Domain {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = (high - low) * 0.08 || 1;
  return [low - pad, high + pad];
}

const SHAPES = toOptions(shapeNames);
const KERNELS = toOptions(kernelNames);
const SHAPE_TICKS = evenTicks([-1, 0, 1]);

function VerticalLine({ scale, at }: { scale: PlotScale; at: number }) {
  return (
    <line x1={scale.x(at)} x2={scale.x(at)} y1={scale.top} y2={scale.top + scale.height}
      stroke="currentColor" strokeWidth={1.6} strokeDasharray="5 3.5" />
  );
}

function Strip({ title, scores, groups, cut }: { title: string; scores: number[]; groups: (0 | 1)[]; cut: Cut }) {
  return (
    <SmallPlot title={title} height={130} xDomain={extent(scores)} yDomain={[2.5, 0.5]} xTicks={[]} yTicks={evenTicks([1, 2])}
      xLabel="Component 1" yLabel="Group">
      {scale => <>
        {scores.map((score, index) => (
          // A fixed vertical offset keeps equal scores apart.
          <Mark key={index} x={scale.x(score)} y={scale.y(groups[index] + 1 + ((index * 7) % 11 - 5) / 16)} series={groups[index]} size={2.6} />
        ))}
        <VerticalLine scale={scale} at={cut.at} />
      </>}
    </SmallPlot>
  );
}

const kernelHints: Record<Kernel, string> = {
  rbf: 'With a very small gamma the RBF kernel gives the same picture as PCA; with a very large one every point is similar only to itself.',
  poly: 'With a very small gamma this kernel gives the same picture as PCA too.',
  linear: 'With the linear kernel KernelPCA is PCA, up to the sign of a component.',
};

function KernelDemo() {
  const [shape, setShape] = useState<Shape>('circles');
  const [kernel, setKernel] = useState<Kernel>('rbf');
  const [exponent, setExponent] = useState(0.5);
  const [noise, setNoise] = useState(0.08);
  const input = useMemo<KernelInput>(
    () => ({ kind: 'kernel', samples: makeShape(shape, noise, 1), kernel, gamma: Number((10 ** exponent).toPrecision(2)) }),
    [shape, noise, kernel, exponent],
  );
  const { output, error, pending } = useProjection<KernelInput, KernelOutput>(input);
  const samples = output?.input.samples ?? [];
  const groups = samples.map(sample => sample.group);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Dataset" value={shape} options={SHAPES} onChange={setShape} />
        <SelectControl label="Kernel" value={kernel} options={KERNELS} onChange={setKernel} />
        {kernel !== 'linear' && <RangeControl label="Gamma" value={exponent} min={-2} max={2} step={0.1} format={value => String(Number((10 ** value).toPrecision(2)))} onChange={setExponent} />}
        <RangeControl label="Noise" value={noise} min={0} max={0.3} step={0.02} format={twoDigits} onChange={setNoise} />
      </>}
      hint={`Neither method sees the groups. The dashed line is the best single threshold on component 1, chosen afterwards with the groups. ${kernelHints[kernel]}`}
    >
      {output && <>
        <Columns>
          <Card title="PCA, component 1 alone">
            <Strip title="PCA scores on component 1 by group" scores={output.linear.map(row => row[0])} groups={groups} cut={output.linearCut} />
          </Card>
          <Card title="KernelPCA, component 1 alone">
            <Strip title="KernelPCA scores on component 1 by group" scores={output.kernel.map(row => row[0])} groups={groups} cut={output.kernelCut} />
          </Card>
          <Card title="Original data and the KernelPCA threshold">
            <SmallPlot title="Original data, shaded by the threshold on KernelPCA component 1" xDomain={SHAPE_DOMAIN} yDomain={SHAPE_DOMAIN}
              xTicks={SHAPE_TICKS} yTicks={SHAPE_TICKS} xLabel="Feature 1" yLabel="Feature 2">
              {scale => <>
                <Regions scale={scale} grid={output.grid} columns={output.columns} rows={output.rows} fills={{ 0: SERIES[0], 1: SERIES[1] }} />
                {samples.map(({ x, y, group }, index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={group} size={2.8} />)}
              </>}
            </SmallPlot>
          </Card>
          <Card title="First two components of KernelPCA">
            <SmallPlot title="KernelPCA scores on components 1 and 2" xDomain={extent(output.kernel.map(row => row[0]))}
              yDomain={extent(output.kernel.map(row => row[1]))} xTicks={[]} yTicks={[]} xLabel="Component 1" yLabel="Component 2">
              {scale => <>
                {output.kernel.map(([x, y], index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={groups[index]} size={2.8} />)}
                <VerticalLine scale={scale} at={output.kernelCut.at} />
              </>}
            </SmallPlot>
          </Card>
        </Columns>
        <Legend items={[
          { label: 'Group 1', color: SERIES[0] }, { label: 'Group 2', color: SERIES[1], shape: 'diamond' },
          { label: 'Best threshold on component 1 (dashed)', color: 'currentColor', shape: 'line' },
        ]} />
      </>}
      <Metrics items={[
        { label: 'Separated by PCA component 1', value: output ? percent(output.linearCut.accuracy) : EMPTY, note: 'of the points' },
        { label: 'Separated by KernelPCA component 1', value: output ? percent(output.kernelCut.accuracy) : EMPTY, note: 'of the points' },
      ]} />
    </DemoLayout>
  );
}

const ORDERS = toOptions(orderNames);
const STREAM_TICKS = evenTicks([-3, -2, -1, 0, 1, 2, 3]);

function Axis({ scale, mean, axis, variance, color, dashed, width }: {
  scale: PlotScale; mean: number[]; axis: number[]; variance: number; color: string; dashed?: boolean; width?: number;
}) {
  const reach = 2 * Math.sqrt(variance);
  const end = (sign: number) => [mean[0] + sign * reach * axis[0], mean[1] + sign * reach * axis[1]] as const;
  return <Line scale={scale} points={[end(-1), end(1)]} color={color} dashed={dashed} width={width} />;
}

function StreamDemo() {
  const [order, setOrder] = useState<Order>('sorted');
  const [batchSize, setBatchSize] = useState(10);
  const [components, setComponents] = useState(2);
  const [chosen, setChosen] = useState(3);
  const [playing, setPlaying] = useState(false);
  const input = useMemo<StreamInput>(() => ({ kind: 'stream', order, batchSize, components, seed: 2 }), [order, batchSize, components]);
  const { output, error, pending } = useProjection<StreamInput, StreamOutput>(input);
  const total = Math.ceil(STREAM_SIZE / batchSize);
  const step = Math.min(chosen, total);
  const running = playing && step < total;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setChosen(current => current + 1), 700);
    return () => clearInterval(timer);
  }, [running]);

  function show(next: number) {
    setPlaying(false);
    setChosen(next);
  }

  const shown = output ? Math.min(step, output.steps.length) : 0;
  const state = output?.steps[shown - 1];
  const before = output?.steps[shown - 2]?.seen ?? 0;
  const count = output?.steps.length ?? total;
  const every = Math.ceil(count / 6);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Order of the rows" value={order} options={ORDERS} onChange={value => { setOrder(value); setPlaying(false); }} />
        <RangeControl label="Batch size" value={batchSize} min={5} max={40} step={5} format={value => `${value} rows`} onChange={value => { setBatchSize(value); setPlaying(false); }} />
        <RangeControl label="Components kept" value={components} min={1} max={2} onChange={setComponents} />
        <RangeControl label="Batches seen" value={step} min={1} max={total} format={value => `${value} of ${total}`} onChange={show} />
      </>}
      hint="Sorted rows are the hard case: each batch is a narrow slice, and most slices point the wrong way by themselves. With both components kept nothing is discarded, so the last step equals PCA on all rows. With one component kept a small difference can remain."
    >
      <ButtonRow>
        <Button onClick={() => show(step + 1)} disabled={step >= total}>Next batch</Button>
        <Button onClick={() => {
          if (step >= total) setChosen(1);
          setPlaying(!running);
        }}>{running ? 'Pause' : 'Play'}</Button>
        <Button onClick={() => show(1)} disabled={step === 1 && !running}>Start over</Button>
      </ButtonRow>
      {output && state && <Columns>
        <Card title="Rows and principal axes">
          <SmallPlot title={`Principal axes after ${state.seen} of ${STREAM_SIZE} rows`} xDomain={STREAM_DOMAIN} yDomain={STREAM_DOMAIN}
            xTicks={STREAM_TICKS} yTicks={STREAM_TICKS} xLabel="Feature 1" yLabel="Feature 2" height={290}>
            {scale => <>
              {output.samples.map(([x, y], index) => index < state.seen
                ? <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={index >= before ? 1 : 0} size={index >= before ? 3 : 2.4} />
                : <circle key={index} cx={scale.x(x)} cy={scale.y(y)} r={1.8} fill="none" stroke="var(--viz-noise)" strokeWidth={0.8} />)}
              {output.full.axes.map((axis, index) =>
                <Axis key={index} scale={scale} mean={output.full.mean} axis={axis} variance={output.full.variance[index]} color="currentColor" dashed width={1.4} />)}
              {state.axes.map((axis, index) =>
                <Axis key={index} scale={scale} mean={state.mean} axis={axis} variance={state.variance[index]} color={SERIES[2]} width={2.8} />)}
            </>}
          </SmallPlot>
          <Legend items={[
            { label: 'Seen before', color: SERIES[0] }, { label: 'This batch', color: SERIES[1], shape: 'diamond' },
            { label: 'Not seen yet', color: 'var(--viz-noise)', shape: 'ring' },
            { label: 'IncrementalPCA axes (solid)', color: SERIES[2], shape: 'line' },
            { label: 'PCA on all rows (dashed)', color: 'currentColor', shape: 'line' },
          ]} />
        </Card>
        <Card title="Angle between the first axis and PCA on all rows">
          <SmallPlot title="Angle to the final axis after every batch" xDomain={[0.5, count + 0.5]} yDomain={[-3, 90]}
            xTicks={evenTicks(output.steps.map((_, index) => index + 1).filter(value => (value - 1) % every === 0))}
            yTicks={[0, 30, 60, 90].map(at => ({ at, label: `${at}°` }))} xLabel="Batch" height={290}>
            {scale => <>
              <VerticalLine scale={scale} at={shown} />
              <Line scale={scale} points={output.steps.map(({ batchAngle }, index) => [index + 1, batchAngle] as const)} color={SERIES[1]} dashed />
              <Line scale={scale} points={output.steps.map(({ angle }, index) => [index + 1, angle] as const)} color={SERIES[2]} width={2.4} />
              {output.steps.map(({ angle, batchAngle }, index) => <g key={index}>
                <Mark x={scale.x(index + 1)} y={scale.y(batchAngle)} series={1} size={2.6} />
                <Mark x={scale.x(index + 1)} y={scale.y(angle)} series={2} size={2.6} />
              </g>)}
            </>}
          </SmallPlot>
          <Legend items={[
            { label: 'IncrementalPCA, all batches so far', color: SERIES[2], shape: 'square' },
            { label: 'PCA on this batch alone (dashed)', color: SERIES[1], shape: 'diamond' },
          ]} />
        </Card>
      </Columns>}
      <Metrics live={!running} items={[
        { label: 'Rows seen', value: state?.seen ?? EMPTY, note: `of ${STREAM_SIZE}` },
        { label: 'Rows in memory at once', value: output?.input.batchSize ?? EMPTY },
        { label: 'Angle, IncrementalPCA', value: state ? degrees(state.angle) : EMPTY },
        { label: 'Angle, this batch alone', value: state ? degrees(state.batchAngle) : EMPTY },
      ]} />
    </DemoLayout>
  );
}

const COMPONENT_NAMES = ['Comp. 1', 'Comp. 2', 'Comp. 3'];
const loadingRows = (components: number[][]) =>
  VARIABLES.map((label, index) => ({ label, values: components.map(component => component[index]) }));
const formatLoading = (value: number) => (value === 0 ? '0' : fixed(value));

function SparseDemo() {
  const [alpha, setAlpha] = useState(0.6);
  const [link, setLink] = useState(0.2);
  const [seed, setSeed] = useState(1);
  const input = useMemo<SparseInput>(() => ({ kind: 'sparse', alpha, link, seed }), [alpha, link, seed]);
  const { output, error, pending } = useProjection<SparseInput, SparseOutput>(input);
  const sparse = output?.sparse;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="SparsePCA alpha" value={alpha} min={0} max={0.7} step={0.05} format={twoDigits} onChange={setAlpha} />
        <RangeControl label="Group correlation" value={link} min={0} max={0.25} step={0.05} format={twoDigits} onChange={setLink} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="200 rows of eight variables. A1 to A3 follow one hidden factor, B1 and B2 a second and C1 to C3 a third. Group correlation makes the three factors move together. Lower alpha to 0 and SparsePCA gives the same loadings as PCA."
    >
      {output && <>
        <Columns>
          <Card title="PCA loadings">
            <Heatmap caption="PCA loadings" columns={COMPONENT_NAMES} rows={loadingRows(output.pca.components)} format={formatLoading} />
          </Card>
          <Card title="SparsePCA loadings">
            {sparse
              ? <Heatmap caption="SparsePCA loadings" columns={COMPONENT_NAMES} rows={loadingRows(sparse.components)} format={formatLoading} />
              : <p>SparsePCA stopped on this sample: {output.failure}. Lower alpha or draw a new sample.</p>}
          </Card>
        </Columns>
        <Metrics items={[
          { label: 'Zero loadings, SparsePCA', value: sparse?.zeros ?? EMPTY, note: `of 24 (PCA: ${output.pca.zeros})` },
          { label: 'SparsePCA components that use one group', value: sparse?.pure ?? EMPTY, note: `of 3 (PCA: ${output.pca.pure})` },
          { label: 'Variance kept, SparsePCA', value: sparse ? percent(sparse.variance, 1) : EMPTY, note: `PCA: ${percent(output.pca.variance, 1)}` },
        ]} />
      </>}
    </DemoLayout>
  );
}

const MATRICES = toOptions(matrixNames);
const DOCUMENTS = Array.from({ length: maxRank('terms') }, (_, index) => `d${index + 1}`);

function MatrixView({ title, matrix, values, peak }: { title: string; matrix: MatrixName; values: number[][]; peak: number }) {
  if (matrix !== 'terms') return <PixelGrid title={title} values={values} peak={peak} />;
  return (
    <Heatmap caption={title} columns={DOCUMENTS} rows={TERMS.map((label, term) => ({ label, values: values.map(row => row[term]) }))}
      format={value => (Number.isInteger(value) ? String(value) : fixed(value, 1))} />
  );
}

function SvdDemo() {
  const [matrix, setMatrix] = useState<MatrixName>('picture');
  const [components, setComponents] = useState(4);
  const input = useMemo<SvdInput>(() => ({ kind: 'svd', matrix, components }), [matrix, components]);
  const { output, error, pending } = useProjection<SvdInput, SvdOutput>(input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Matrix" value={matrix} options={MATRICES} onChange={value => { setMatrix(value); setComponents(Math.min(value === 'terms' ? 2 : 4, maxRank(value))); }} />
        <RangeControl label="Components" value={components} min={1} max={maxRank(matrix)} onChange={setComponents} />
      </>}
      hint={matrix === 'terms'
        ? 'Three documents about the sea and three about baking. With two components a document gets a value for words of its topic that it never used, which is what makes the scores useful for search.'
        : 'Stronger blue is a larger value; an orange cell with a minus sign is negative. The matrix goes into TruncatedSVD as it is, without centering, and comes back through inverseTransform. Move the slider to the right end to get it back exactly.'}
    >
      {output && <Rebuilt output={output} matrix={output.input.matrix} components={output.input.components} />}
    </DemoLayout>
  );
}

function Rebuilt({ output, matrix, components }: { output: SvdOutput; matrix: MatrixName; components: number }) {
  const { original, rebuilt, errors, explained } = output;
  const [rows, columns] = [original.length, original[0].length];
  const peak = Math.max(...original.flat());
  return (
    <Columns>
      <Card title="Original"><MatrixView title="Original matrix" matrix={matrix} values={original} peak={peak} /></Card>
      <Card title={`Rebuilt from ${components} of ${errors.length} components`}>
        <MatrixView title="Rebuilt matrix" matrix={matrix} values={rebuilt} peak={peak} />
      </Card>
      <Card title="Relative error by number of components">
        <SmallPlot title="Relative reconstruction error by number of components" xDomain={[0.5, errors.length + 0.5]} yDomain={[-0.02, 0.8]} height={190}
          xTicks={evenTicks(matrix === 'terms' ? [1, 2, 4, 6] : [1, 6, 12, 18])} yTicks={[0, 0.2, 0.4, 0.6, 0.8].map(at => ({ at, label: percent(at) }))}
          xLabel="Components">
          {scale => <>
            <Line scale={scale} points={errors.map((value, index) => [index + 1, value] as const)} color={SERIES[0]} />
            {errors.map((value, index) =>
              <Mark key={index} x={scale.x(index + 1)} y={scale.y(value)} series={index + 1 === components ? 1 : 0} size={index + 1 === components ? 5 : 2.8} />)}
          </>}
        </SmallPlot>
      </Card>
      <Metrics items={[
        { label: 'Relative error', value: percent(errors[components - 1], 1) },
        { label: 'Error below 10% needs', value: errors.findIndex(value => value < 0.1) + 1, note: `of ${errors.length} components` },
        { label: 'Numbers to store', value: components * (rows + columns), note: `instead of ${rows * columns}` },
        { label: 'Explained variance', value: percent(explained, 1) },
        ...(matrix === 'terms' ? MISSING_WORDS.map(({ document, term }) => ({
          label: `"${TERMS[term]}" in d${document + 1}`, value: fixed(rebuilt[document][term], 1), note: `was ${original[document][term]}`,
        })) : []),
      ]} />
    </Columns>
  );
}

const SENSORS = SENSOR_LOADINGS.map((_, index) => ({ at: index + 1, label: String(index + 1) }));

function SensorPlot({ title, truth, factor, pca, yLabel }: { title: string; truth: number[]; factor: number[]; pca: number[]; yLabel: string }) {
  const [lowest, highest] = [Math.min(0, ...factor, ...pca), Math.max(...truth, ...factor, ...pca)];
  const pad = (highest - lowest) * 0.06;
  const [low, high] = [lowest - pad, highest + pad];
  const step = high - low > 4 ? 2 : high - low > 2 ? 1 : 0.5;
  const ticks = Array.from({ length: 12 }, (_, index) => (index - 2) * step).filter(value => value >= low && value <= high);
  return (
    <SmallPlot title={title} xDomain={[0.5, 6.5]} yDomain={[low, high]} xTicks={SENSORS} yTicks={evenTicks(ticks)} xLabel="Sensor" yLabel={yLabel} height={240}>
      {scale => truth.map((value, index) => <g key={index}>
        <Line scale={scale} points={[[index + 0.65, value], [index + 1.35, value]]} color="currentColor" width={2.2} />
        <Mark x={scale.x(index + 0.85)} y={scale.y(factor[index])} series={0} size={4} />
        <Mark x={scale.x(index + 1.15)} y={scale.y(pca[index])} series={1} size={4} />
      </g>)}
    </SmallPlot>
  );
}

function FactorDemo() {
  const [noise, setNoise] = useState(4);
  const [size, setSize] = useState(200);
  const [seed, setSeed] = useState(1);
  const input = useMemo<FactorInput>(() => ({ kind: 'factor', noise, size, seed }), [noise, size, seed]);
  const { output, error, pending } = useProjection<FactorInput, FactorOutput>(input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Noise of sensor 6" value={noise} min={0.25} max={8} step={0.25} format={twoDigits} onChange={setNoise} />
        <RangeControl label="Samples" value={size} min={30} max={500} step={10} onChange={setSize} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="All six sensors measure one hidden signal, each with its own noise. PCA looks for variance, so a noisy sensor attracts its first component. FactorAnalysis estimates the noise of every sensor and gives a noisy one less weight. The fit starts from the variance of each sensor (noiseVarianceInit); from the default start it can settle on the noisy sensor when it has few samples."
    >
      {output && <>
        <Columns>
          <Card title="Loading of each sensor on the first component">
            <SensorPlot title="Loadings by sensor" yLabel="Loading" truth={SENSOR_LOADINGS} factor={output.factor.loadings} pca={output.pca.loadings} />
          </Card>
          <Card title="Noise variance of each sensor">
            <SensorPlot title="Noise variance by sensor" yLabel="Variance" truth={output.trueNoise} factor={output.factor.noise} pca={output.pca.noise} />
          </Card>
        </Columns>
        <Legend items={[
          { label: 'True value (bar)', color: 'currentColor', shape: 'line' }, { label: 'FactorAnalysis', color: SERIES[0] },
          { label: 'PCA', color: SERIES[1], shape: 'diamond' },
        ]} />
        <p className={demoStyles.hint}>PCA has no noise estimate per variable. The diamonds in the second plot show the average variance of its five discarded components, the single value that probabilistic PCA uses for all sensors.</p>
      </>}
      <Metrics items={[
        { label: 'Correlation with the hidden signal, FactorAnalysis', value: fixed(output?.factor.correlation) },
        { label: 'Correlation with the hidden signal, PCA', value: fixed(output?.pca.correlation) },
        { label: 'Noise of sensor 6, FactorAnalysis', value: fixed(output?.factor.noise[5]), note: output ? `true: ${fixed(output.trueNoise[5])}` : undefined },
      ]} />
    </DemoLayout>
  );
}

const SOURCES = toOptions(sourceNames);
const sourceLabels: Record<SourceSet, string[]> = {
  waves: ['Sine', 'Square', 'Sawtooth'],
  mixed: ['Sine', 'Square', 'Noise'],
  gaussian: ['Noise 1', 'Noise 2', 'Noise 3'],
};
const TIME_TICKS = evenTicks([0, 50, 100, 150]);

function Tracks({ title, signals, labels, color, reference }: {
  title: string; signals: number[][]; labels: string[]; color: string; reference?: number[][];
}) {
  const reach = Math.max(1.8, ...signals.flat().map(Math.abs));
  const place = (signal: number[], track: number) => signal.map((value, index) => [index, 2 - track + 0.42 * value / reach] as const);
  return (
    <SmallPlot title={title} xDomain={[0, SIGNAL_LENGTH]} yDomain={[-0.5, 2.75]} xTicks={TIME_TICKS} yTicks={[]} xLabel="Time step" height={235}>
      {scale => signals.map((signal, track) => <g key={track}>
        {reference && <Line scale={scale} points={place(reference[track], track)} color="currentColor" dashed width={1} />}
        <Line scale={scale} points={place(signal, track)} color={color} width={1.5} />
        <PlotLabel x={scale.left + 4} y={scale.y(2 - track + 0.52)}>{labels[track]}</PlotLabel>
      </g>)}
    </SmallPlot>
  );
}

function SignalDemo() {
  const [sources, setSources] = useState<SourceSet>('waves');
  const [noise, setNoise] = useState(0.05);
  const [seed, setSeed] = useState(2);
  const input = useMemo<SignalInput>(() => ({ kind: 'signal', sources, noise, seed }), [sources, noise, seed]);
  const { output, error, pending } = useProjection<SignalInput, SignalOutput>(input);
  const labels = sourceLabels[output?.input.sources ?? sources];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Sources" value={sources} options={SOURCES} onChange={setSources} />
        <RangeControl label="Noise in the recordings" value={noise} min={0} max={0.5} step={0.05} format={twoDigits} onChange={setNoise} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint={sources === 'gaussian'
        ? 'A rotated mixture of Gaussian signals looks the same as the signals themselves, so FastICA has nothing to find. Its result is an arbitrary rotation: the match changes with every new sample, and on average it is about as good as chance (last line below).'
        : 'FastICA sees only the three recordings. Order and sign of its components are arbitrary, so each one is paired with the source it fits best before it is drawn.'}
    >
      {output && <>
        <Columns>
          <Card title="True sources"><Tracks title="True source signals" signals={output.sources} labels={labels} color="currentColor" /></Card>
          <Card title="Recordings: every one mixes all sources">
            <Tracks title="Mixed recordings" signals={output.mixtures} labels={['Recording 1', 'Recording 2', 'Recording 3']} color={SERIES[3]} />
          </Card>
          <Card title="Recovered by FastICA">
            <Tracks title="Signals recovered by FastICA, with the sources" signals={output.ica.signals} labels={labels} color={SERIES[0]} reference={output.sources} />
          </Card>
          <Card title="Components of PCA">
            <Tracks title="Components of PCA, with the sources" signals={output.pca.signals} labels={labels} color={SERIES[1]} reference={output.sources} />
          </Card>
        </Columns>
        <Legend items={[
          { label: 'Recovered signal (solid)', color: SERIES[0], shape: 'line' }, { label: 'PCA component (solid)', color: SERIES[1], shape: 'line' },
          { label: 'True source (dashed)', color: 'currentColor', shape: 'line' },
        ]} />
        <Card title="Absolute correlation with the true source (1 is a perfect match)">
          <DataTable caption="Correlation of the recovered signals with the sources" columns={['Source', 'FastICA', 'PCA']} rows={[
            ...labels.map((label, index) => [label, fixed(output.ica.correlations[index]), fixed(output.pca.correlations[index])]),
            [`Lowest (${SIGNAL_REPEATS} samples)`, fixed(output.lowest.ica), fixed(output.lowest.pca)],
          ]} />
        </Card>
        <p className={demoStyles.hint}>The last row takes the lowest of the three correlations and averages it over {SIGNAL_REPEATS} samples. By chance alone, with a random rotation of the whitened recordings matched in the same way, it is {fixed(output.lowest.chance)}.</p>
      </>}
    </DemoLayout>
  );
}

function toPixels(values: number[]) {
  return Array.from({ length: IMAGE_SIDE }, (_, row) => values.slice(row * IMAGE_SIDE, (row + 1) * IMAGE_SIDE));
}

function PartTiles({ name, parts, weights }: { name: string; parts: number[][]; weights: number[] }) {
  return (
    <Tiles>
      {parts.map((part, index) => (
        <Tile key={index} caption={`× ${fixed(weights[index])}`} off={Math.abs(weights[index]) < 0.05}>
          <PixelGrid title={`${name} ${index + 1}`} values={toPixels(part)} peak={1} />
        </Tile>
      ))}
    </Tiles>
  );
}

function PartsDemo() {
  const [components, setComponents] = useState(6);
  const [noise, setNoise] = useState(0.1);
  const [image, setImage] = useState(1);
  const [seed, setSeed] = useState(1);
  const input = useMemo<PartsInput>(() => ({ kind: 'parts', components, noise, seed }), [components, noise, seed]);
  const { output, error, pending } = useProjection<PartsInput, PartsOutput>(input);
  const index = image - 1;
  // At least 1, so that an image without bars stays blank.
  const peak = output ? Math.max(1, ...output.images[index]) : 1;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Components" value={components} min={1} max={10} onChange={setComponents} />
        <RangeControl label="Pixel noise" value={noise} min={0} max={0.5} step={0.05} format={twoDigits} onChange={setNoise} />
        <RangeControl label="Image shown" value={image} min={1} max={IMAGE_COUNT} format={value => `${value} of ${IMAGE_COUNT}`} onChange={setImage} />
        <Button onClick={() => setSeed(current => current + 1)}>New images</Button>
      </>}
      hint="Under each part is its weight in the image shown; parts with a weight near 0 are faded. Blue pixels are positive. Orange pixels with a minus sign are negative and appear only in PCA."
    >
      {output && <>
        <Card title={`Image ${image} and its reconstructions`}>
          <Tiles>
            <Tile caption="Original"><PixelGrid title={`Image ${image}`} values={toPixels(output.images[index])} peak={peak} /></Tile>
            <Tile caption="From NMF"><PixelGrid title="Reconstruction from NMF" values={toPixels(output.nmf.rebuilt[index])} peak={peak} /></Tile>
            <Tile caption="From PCA"><PixelGrid title="Reconstruction from PCA" values={toPixels(output.pca.rebuilt[index])} peak={peak} /></Tile>
          </Tiles>
        </Card>
        <Columns>
          <Card title="NMF parts, added up"><PartTiles name="NMF part" parts={output.nmf.parts} weights={output.nmf.weights[index]} /></Card>
          <Card title="PCA components, added to the mean image"><PartTiles name="PCA component" parts={output.pca.parts} weights={output.pca.weights[index]} /></Card>
        </Columns>
        <Card title="Over all 80 images">
          <DataTable caption="NMF and PCA over all images" columns={['Measure', 'NMF', 'PCA']} rows={[
            ['Bars found (of 6)', output.nmf.bars, output.pca.bars],
            ['Negative pixels', percent(output.nmf.negative), percent(output.pca.negative)],
            ['Reconstruction error', percent(output.nmf.error, 1), percent(output.pca.error, 1)],
          ]} />
        </Card>
        <p className={demoStyles.hint}>PCA also has the mean image and may use negative values, so its error is lower with the same number of components. NMF gives up a little accuracy for parts that can be read one by one.</p>
      </>}
    </DemoLayout>
  );
}

const PROJECTIONS = toOptions(projectionNames);
const WIDE = toOptions(wideNames);
const PAIRS = POINTS * (POINTS - 1) / 2;
const log = (value: number) => Math.log10(value);
const niceStep = (high: number) => [0.25, 0.5, 1, 2, 5].find(step => high / step <= 6) ?? 10;

function DistanceDemo() {
  const [projection, setProjection] = useState<Projection>('gaussian');
  const [data, setData] = useState<WideData>('dense');
  const [components, setComponents] = useState(50);
  const [eps, setEps] = useState(0.5);
  const input = useMemo<DistanceInput>(
    () => ({ kind: 'distance', projection, data, components, eps, seed: 1 }),
    [projection, data, components, eps],
  );
  const { output, error, pending } = useProjection<DistanceInput, DistanceOutput>(input);
  const shown = output?.input ?? input;
  const xHigh = output ? Math.max(...output.pairs.map(pair => pair.before)) * 1.05 : 1;
  const yHigh = output ? Math.max(xHigh, ...output.pairs.map(pair => pair.after * 1.05)) : 1;
  const ticks = (high: number) => evenTicks(Array.from({ length: 7 }, (_, index) => index * niceStep(high)).filter(value => value <= high));
  const worstTypical = output ? Math.max(...output.curve.flatMap(({ gaussian, sparse }) => [gaussian, sparse])) : 1;
  const curveHigh = Math.max(1, Math.ceil(worstTypical * 4) / 4);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Projection" value={projection} options={PROJECTIONS} onChange={setProjection} />
        <SelectControl label="Data" value={data} options={WIDE} onChange={setData} />
        <RangeControl label="Components" value={components} min={2} max={300} onChange={setComponents} />
        <RangeControl label="Tolerance eps" value={eps} min={0.3} max={0.9} step={0.1} format={value => value.toFixed(1)} onChange={setEps} />
      </>}
      hint="Each mark is a pair of rows. On the solid line the projection keeps the distance; between the dashed lines the squared distance changes by at most a factor of 1 ± eps. The weights are random and never look at the data."
    >
      {output && <Columns>
        <Card title={`Distances in ${shown.components} instead of 500 dimensions`}>
          <SmallPlot title="Pairwise distances before and after the projection" xDomain={[0, xHigh]} yDomain={[-0.02 * yHigh, yHigh]}
            xTicks={ticks(xHigh)} yTicks={ticks(yHigh)} xLabel="Distance before" yLabel="Distance after">
            {scale => <>
              {output.pairs.map(({ before, after }, index) =>
                <Mark key={index} x={scale.x(before)} y={scale.y(after)} size={2.1} series={Math.abs((after / before) ** 2 - 1) <= shown.eps ? 0 : 1} />)}
              <Line scale={scale} points={[[0, 0], [xHigh, xHigh]]} color="currentColor" width={1.2} />
              {[1 - shown.eps, 1 + shown.eps].map(factor =>
                <Line key={factor} scale={scale} points={[[0, 0], [xHigh, xHigh * Math.sqrt(factor)]]} color="currentColor" dashed width={1.2} />)}
            </>}
          </SmallPlot>
          <Legend items={[{ label: 'Within the tolerance', color: SERIES[0] }, { label: 'Outside', color: SERIES[1], shape: 'diamond' }]} />
        </Card>
        <Card title="Average change of the squared distance">
          <SmallPlot title="Average change of the squared distance by number of components" xDomain={[log(1.7), log(240)]} yDomain={[0, curveHigh]}
            xTicks={output.curve.map(point => ({ at: log(point.components), label: String(point.components) }))}
            yTicks={[0, 0.25, 0.5, 0.75, 1, 1.25, 1.5].filter(value => value <= curveHigh).map(at => ({ at, label: percent(at) }))} xLabel="Components (log scale)">
            {scale => (['gaussian', 'sparse'] as const).map((kind, series) => <g key={kind}>
              <Line scale={scale} points={output.curve.map(point => [log(point.components), point[kind]] as const)} color={SERIES[series + 2]} dashed={series === 1} />
              {output.curve.map(point => <Mark key={point.components} x={scale.x(log(point.components))} y={scale.y(point[kind])} series={series + 2} size={3.2} />)}
            </g>)}
          </SmallPlot>
          <Legend items={[
            { label: 'Gaussian (solid, squares)', color: SERIES[2], shape: 'square' }, { label: 'Sparse (dashed, triangles)', color: SERIES[3], shape: 'line' },
          ]} />
        </Card>
      </Columns>}
      <Metrics items={[
        { label: 'Pairs within the tolerance', value: output?.within ?? EMPTY, note: `of ${PAIRS}` },
        { label: 'Largest change of a squared distance', value: output ? percent(output.worst) : EMPTY },
        { label: "nComponents: 'auto' for this eps", value: output?.auto ?? EMPTY, note: `for ${POINTS} rows` },
        { label: 'Weights that are not zero', value: output ? percent(output.nonzero, output.nonzero < 1 ? 1 : 0) : EMPTY },
      ]} />
      <p className={demoStyles.hint}>{"'auto'"} uses the Johnson-Lindenstrauss bound, which depends on eps and the number of rows but not on the data or the 500 features. With that many Gaussian components each pair has a chance below 0.3% of leaving the tolerance, whatever the data, so fewer are often enough. The sparse weights, about 4.5% of them not zero, do not carry this guarantee to rows with only a few active features.</p>
    </DemoLayout>
  );
}

export default function ProjectionView({ id }: DemoViewProps) {
  switch (id) {
    case 'kernel-pca': return <KernelDemo />;
    case 'incremental-pca': return <StreamDemo />;
    case 'sparse-pca': return <SparseDemo />;
    case 'truncated-svd': return <SvdDemo />;
    case 'factor-analysis': return <FactorDemo />;
    case 'fast-ica': return <SignalDemo />;
    case 'nmf': return <PartsDemo />;
    default: return <DistanceDemo />;
  }
}
