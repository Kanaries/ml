'use client';

import { useEffect, useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, ButtonRow, Card, Columns, DataTable, DemoLayout, fixed, Legend, Metrics, Plot, RangeControl, SelectControl, SERIES, toOptions,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { findLandmarks, Panel, RampLegend, Scene, toShares } from './parts';
import {
  bandNames, distanceNames, graphNames, groupDataNames, GROUPS, ITERATIONS, mapDataNames, REGULARIZATION, sheetNames, SWEEP, TRUST_NEIGHBORS,
  type BandShape, type Distance, type GraphShape, type GroupData, type IsomapInput, type IsomapOutput, type LleInput, type LleOutput,
  type MapData, type MdsInput, type MdsOutput, type Points, type SheetShape, type SpectralInput, type SpectralOutput, type TsneInput,
  type TsneOutput,
} from './shared';

const percent = (value: number) => `${Math.round(value * 100)}%`;
const times = (value: number) => `${value.toFixed(1)}×`;
const SHORTCUT = { label: 'Shortcut between layers', color: 'var(--viz-orange)', shape: 'line' as const };

/** Color, labels and tooltips that show the true position of each sample in every plot. */
function usePosition(positions: number[] | undefined) {
  return useMemo(() => {
    if (!positions) return null;
    const shares = toShares(positions);
    return { shares, labels: findLandmarks(shares), describe: (index: number) => `${percent(shares[index])} of the way along the sheet` };
  }, [positions]);
}

function IsomapDemo() {
  const [shape, setShape] = useState<SheetShape>('roll');
  const [neighbors, setNeighbors] = useState(5);
  const [noise, setNoise] = useState(0);
  const input = useMemo<IsomapInput>(() => ({ kind: 'isomap', shape, neighbors, noise }), [shape, neighbors, noise]);
  const { output, error, pending } = useEngine<IsomapInput, IsomapOutput>('manifold', input);
  const positions = useMemo(() => output?.flat.map(row => row[0]), [output]);
  const marks = usePosition(positions);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Data" value={shape} options={toOptions(sheetNames)} onChange={setShape} />
        <RangeControl label="Neighbors" value={neighbors} min={3} max={20} onChange={setNeighbors} />
        <RangeControl label="Noise" value={noise} min={0} max={1} step={0.1} format={value => value.toFixed(1)} onChange={setNoise} />
      </>}
      hint="On the Swiss roll without noise, move Neighbors from 6 to 7. A few edges now jump between layers, and Isomap measures distances through them instead of along the sheet."
    >
      {output && marks && <>
        <Columns>
          <Card title="Input: a sheet rolled up in 3D, with its neighbor graph">
            <Scene {...marks} title="3D samples and the neighbor graph" X={output.X} edges={output.edges} warnings={output.shortcuts} />
          </Card>
          <Card title="Isomap embedding">
            <Panel {...marks} title="Isomap embedding in two dimensions" points={output.isomap} edges={output.edges} warnings={output.shortcuts}
              xLabel="Isomap 1" yLabel="Isomap 2" />
          </Card>
        </Columns>
        <RampLegend from="1: one end of the sheet" to="5: the other end" />
        {output.shortcuts.length > 0 && <Legend items={[SHORTCUT]} />}
        <Metrics items={[
          { label: 'Isomap 1 and position on the sheet', value: fixed(output.correlation.isomap), note: 'correlation' },
          { label: 'PCA 1 and position on the sheet', value: fixed(output.correlation.pca), note: 'correlation' },
          { label: 'Shortcut edges', value: output.shortcuts.length, note: `of ${output.edges.length}` },
          ...(output.pieces > 1
            ? [{ label: 'Separate pieces of the graph', value: output.pieces, note: 'Isomap joins them at their closest samples' }] : []),
        ]} />
        <Columns>
          <Card title="Ground truth: the sheet laid flat">
            <Panel {...marks} title="The true sheet laid flat" points={output.flat} xLabel="Position along the sheet" yLabel="Height" />
          </Card>
          <Card title="PCA of the same samples">
            <Panel {...marks} title="First two principal components" points={output.pca} xLabel="PCA 1" yLabel="PCA 2" />
          </Card>
        </Columns>
      </>}
    </DemoLayout>
  );
}

const REG_OPTIONS = REGULARIZATION.map(value => ({ value, label: value }));

function SweepPlot({ output, neighbors }: { output: LleOutput; neighbors: number }) {
  const low = Math.min(...output.sweep.flatMap(entry => [entry.lle, entry.isomap]), output.explained.pca);
  return (
    <Card title="Position explained by the map, for each neighbor count">
      <Plot title="Position explained by the embedding against the number of neighbors" height={250}
        xDomain={[SWEEP[0] - 1, SWEEP[SWEEP.length - 1] + 1]} yDomain={[Math.floor(low * 10 - 0.5) / 10, 1.03]} xLabel="Neighbors" yLabel="R²">
        {scale => {
          const line = (key: 'lle' | 'isomap') => output.sweep.map(entry => `${scale.x(entry.neighbors)},${scale.y(entry[key])}`).join(' ');
          return <>
            <line x1={scale.x(neighbors)} x2={scale.x(neighbors)} y1={scale.top} y2={scale.top + scale.height} stroke="currentColor" strokeDasharray="3 3" />
            <polyline points={line('isomap')} fill="none" stroke={SERIES[1]} strokeWidth={2} strokeDasharray="7 4" />
            <polyline points={line('lle')} fill="none" stroke={SERIES[0]} strokeWidth={2.4} />
            {output.sweep.map(entry => (
              <circle key={entry.neighbors} cx={scale.x(entry.neighbors)} cy={scale.y(entry.lle)} r={3.4} fill={SERIES[0]}>
                <title>{`${entry.neighbors} neighbors: LLE ${entry.lle.toFixed(2)}, Isomap ${entry.isomap.toFixed(2)}`}</title>
              </circle>
            ))}
          </>;
        }}
      </Plot>
      <Legend items={[
        { label: 'LocallyLinearEmbedding (solid)', color: SERIES[0], shape: 'line' },
        { label: 'Isomap (dashed)', color: SERIES[1], shape: 'line' },
        { label: 'Vertical line: current setting' },
      ]} />
    </Card>
  );
}

function LleDemo() {
  const [shape, setShape] = useState<BandShape>('narrow');
  const [neighbors, setNeighbors] = useState(6);
  const [reg, setReg] = useState<(typeof REGULARIZATION)[number]>('0.001');
  const [rank, setRank] = useState(1);
  const input = useMemo<LleInput>(() => ({ kind: 'lle', shape, neighbors, reg: Number(reg) }), [shape, neighbors, reg]);
  const { output, error, pending } = useEngine<LleInput, LleOutput>('manifold', input);
  const positions = useMemo(() => output?.flat.map(row => row[0]), [output]);
  const marks = usePosition(positions);
  const order = useMemo(() => positions?.map((_, index) => index).sort((a, b) => positions[a] - positions[b]), [positions]);
  const sample = order?.[rank - 1] ?? 0;
  const focus = output && { sample, neighbors: output.neighbors[sample] };
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Gap between the ends" value={shape} options={toOptions(bandNames)} onChange={setShape} />
        <RangeControl label="Neighbors" value={neighbors} min={5} max={25} onChange={setNeighbors} />
        <SelectControl label="Regularization (reg)" value={reg} options={REG_OPTIONS} onChange={setReg} />
        <RangeControl label="Outlined sample" value={rank} min={1} max={order?.length ?? 60} format={value => `${value} of ${order?.length ?? 60}`} onChange={setRank} />
      </>}
      hint="LLE describes each sample as a weighted mix of its nearest neighbors and looks for a map where the same mix still works. Thick lines join the outlined sample to its neighbors. With the narrow gap, move Neighbors from 9 to 10: the two ends become neighbors and the map closes up."
    >
      {output && marks && focus && <>
        <Columns>
          <Card title="Input: a bent band in 3D">
            <Scene {...marks} title="3D samples of a bent band" X={output.X} warnings={output.shortcuts} focus={focus} />
          </Card>
          <Card title="LocallyLinearEmbedding">
            <Panel {...marks} title="Locally linear embedding in two dimensions" points={output.lle} warnings={output.shortcuts} focus={focus}
              xLabel="LLE 1" yLabel="LLE 2" />
          </Card>
        </Columns>
        <RampLegend from="1: one end of the band" to="5: the other end" />
        {output.shortcuts.length > 0 && <Legend items={[{ ...SHORTCUT, label: 'Neighbors across the gap' }]} />}
        <Metrics items={[
          { label: 'Position explained by the LLE map', value: fixed(output.explained.lle), note: 'R²' },
          { label: 'Position explained by PCA', value: fixed(output.explained.pca), note: 'R²' },
          { label: 'Neighbor pairs across the gap', value: output.shortcuts.length, note: `of ${output.edges.length}` },
        ]} />
        <SweepPlot output={output} neighbors={neighbors} />
      </>}
    </DemoLayout>
  );
}

function ShepardPlot({ pairs }: { pairs: MdsOutput['pairs'] }) {
  const largest = Math.max(...pairs.given, ...pairs.map) * 1.04;
  return (
    <Card title="Shepard plot: one dot for each pair of samples">
      <Plot title="Distance in the map against the given distance" xDomain={[0, largest]} yDomain={[0, largest]} height={320}
        xLabel="Given distance" yLabel="Distance in the map">
        {scale => <>
          <path d={pairs.given.map((value, index) => `M${scale.x(value)} ${scale.y(pairs.map[index])}h0`).join('')}
            stroke={SERIES[0]} strokeWidth={4.5} strokeLinecap="round" opacity={0.4} />
          <line x1={scale.x(0)} y1={scale.y(0)} x2={scale.x(largest)} y2={scale.y(largest)} stroke="currentColor" strokeWidth={1.3} strokeDasharray="6 4" />
        </>}
      </Plot>
      <Legend items={[
        { label: 'Pair of samples', color: SERIES[0] },
        { label: 'Dashed line: distance kept exactly', color: 'currentColor', shape: 'line' },
      ]} />
    </Card>
  );
}

/** Labels the sample nearest to the center of each group, so that the label follows it when the view turns. */
function groupLabels(points: Points, group: number[]) {
  return Array.from({ length: GROUPS }, (_, label) => {
    const members = points.flatMap((_, index) => group[index] === label ? [index] : []);
    const center = points[0].map((_, axis) => members.reduce((sum, index) => sum + points[index][axis], 0) / members.length);
    const offset = (index: number) => Math.hypot(...points[index].map((value, axis) => value - center[axis]));
    return { sample: members.reduce((best, index) => offset(index) < offset(best) ? index : best), text: String(label + 1) };
  });
}

function MdsDemo() {
  const [data, setData] = useState<MapData>('roll');
  const [distance, setDistance] = useState<Distance>('surface');
  const [components, setComponents] = useState(2);
  const input = useMemo<MdsInput>(() => ({ kind: 'mds', data, distance, components }), [data, distance, components]);
  const { output, error, pending } = useEngine<MdsInput, MdsOutput>('manifold', input);
  const sheet = usePosition(output?.position);
  const options = toOptions(distanceNames).filter(option => data !== 'clusters' || option.value !== 'surface');
  const describe = (index: number) => `Group ${output!.group![index] + 1}`;

  function chooseData(next: MapData) {
    setData(next);
    if (next === 'clusters' && distance === 'surface') setDistance('straight');
  }

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Data" value={data} options={toOptions(mapDataNames)} onChange={chooseData} />
        <SelectControl label="Distance table" value={distance} options={options} onChange={setDistance} />
        <RangeControl label="Map dimensions" value={components} min={1} max={3} onChange={setComponents} />
      </>}
      hint={data === 'clusters'
        ? 'MDS sees only a table of distances. From straight-line distances it draws the same map as PCA. From Manhattan distances it fits the table better than PCA does. More map dimensions lower the stress.'
        : 'MDS sees only a table of distances. Given the distances along the sheet, two dimensions are enough and every pair lies on the dashed line. Given straight-line distances, the map is the same as PCA and squeezed pairs fall below the line.'}
    >
      {output && sheet && <>
        <Columns>
          <Card title={output.group ? 'Input: first three principal components of ten' : 'Input: a sheet bent in 3D'}>
            {output.group
              ? <Scene title="Five groups in 3D" X={output.view} series={output.group} describe={describe}
                labels={groupLabels(output.view, output.group)} />
              : <Scene {...sheet} title="3D samples of a bent sheet" X={output.view} />}
          </Card>
          <Card title={output.components === 3 ? 'MDS map, first two of three dimensions' : 'MDS map'}>
            {output.group
              ? <Panel title="MDS map" points={output.mds} series={output.group} describe={describe} labels={groupLabels(output.mds, output.group)}
                xLabel="MDS 1" yLabel={output.components > 1 ? 'MDS 2' : undefined} />
              : <Panel {...sheet} title="MDS map" points={output.mds} xLabel="MDS 1" yLabel={output.components > 1 ? 'MDS 2' : undefined} />}
          </Card>
        </Columns>
        {!output.group && <RampLegend from="1: one end of the sheet" to="5: the other end" />}
        <Metrics items={[
          { label: 'Stress of the MDS map', value: output.stress.mds.toFixed(3), note: '0 is a perfect map' },
          { label: 'Stress of PCA for the same table', value: output.stress.pca.toFixed(3), note: `${output.components} component${output.components > 1 ? 's' : ''}` },
          { label: 'Pairs compared', value: output.pairs.given.length },
        ]} />
        <ShepardPlot pairs={output.pairs} />
      </>}
    </DemoLayout>
  );
}

function SpectralDemo() {
  const [shape, setShape] = useState<GraphShape>('rings');
  const [neighbors, setNeighbors] = useState(8);
  const [noise, setNoise] = useState(0.1);
  const input = useMemo<SpectralInput>(() => ({ kind: 'spectral', shape, neighbors, noise }), [shape, neighbors, noise]);
  const { output, error, pending } = useEngine<SpectralInput, SpectralOutput>('manifold', input);
  const shares = useMemo(() => output && toShares(output.embedding.map(row => row[0])), [output]);
  const describe = (index: number) => `Shape ${output!.group[index] + 1}, component 1 = ${output!.embedding[index][0].toFixed(4)}`;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Data" value={shape} options={toOptions(graphNames)} onChange={setShape} />
        <RangeControl label="Neighbors" value={neighbors} min={2} max={30} onChange={setNeighbors} />
        <RangeControl label="Noise" value={noise} min={0} max={0.2} step={0.02} format={value => value.toFixed(2)} onChange={setNoise} />
      </>}
      hint="Color shows component 1 of the embedding, drawn back onto the input. It changes little along dense connections and most where few edges cross. Raise Neighbors on the rings until many edges join them, and the split disappears."
    >
      {output && shares && <>
        <Columns>
          <Card title="Input and its neighbor graph">
            {output.shape !== 'links'
              ? <Panel title="Input samples and the neighbor graph" points={output.X.map(row => [row[0], row[2]])} shares={shares} series={output.group}
                describe={describe} edges={output.edges} warnings={output.bridges} xLabel="Feature 1" yLabel="Feature 2" />
              : <Scene title="Two linked rings and the neighbor graph" X={output.X} initialAngle={-30} shares={shares} series={output.group}
                describe={describe} edges={output.edges} warnings={output.bridges} />}
          </Card>
          <Card title="SpectralEmbedding">
            <Panel title="Spectral embedding in two dimensions" points={output.embedding} shares={shares} series={output.group} describe={describe}
              stretch xLabel="Component 1" yLabel="Component 2" />
          </Card>
        </Columns>
        <RampLegend from="Low component 1" to="high component 1" />
        <Legend items={[
          { label: 'Shape 1', color: 'currentColor' },
          { label: 'Shape 2', color: 'currentColor', shape: 'diamond' },
          { label: 'Edge between the shapes', color: 'var(--viz-orange)', shape: 'line' },
        ]} />
        <Metrics items={[
          { label: 'Shapes told apart by component 1', value: percent(output.cut.spectral), note: 'with one cut' },
          { label: 'Told apart by the first PCA axis', value: percent(output.cut.pca), note: `${percent(output.largest)} without a cut` },
          { label: 'Edges between the shapes', value: output.bridges.length, note: `of ${output.edges.length}` },
          { label: 'Separate pieces of the graph', value: output.components, note: output.components > 1 ? 'samples of a piece can share one value' : undefined },
        ]} />
      </>}
    </DemoLayout>
  );
}

const LAST_FRAME = ITERATIONS.length - 1;
const FRAME_MS = 600;

function TsneDemo() {
  const [data, setData] = useState<GroupData>('groups');
  const [perplexity, setPerplexity] = useState(15);
  const [frame, setFrame] = useState(LAST_FRAME);
  const [playing, setPlaying] = useState(false);
  const iterations = ITERATIONS[frame];
  const input = useMemo<TsneInput>(() => ({ kind: 'tsne', data, perplexity, iterations }), [data, perplexity, iterations]);
  const { output, error, pending } = useEngine<TsneInput, TsneOutput>('manifold', input);
  const shown = output?.iterations;

  // The next fit starts only after the current one is on screen.
  useEffect(() => {
    if (!playing || pending || error || shown !== ITERATIONS[frame]) return;
    const timer = setTimeout(() => {
      if (frame < LAST_FRAME) setFrame(frame + 1);
      if (frame + 1 >= LAST_FRAME) setPlaying(false);
    }, FRAME_MS);
    return () => clearTimeout(timer);
  }, [playing, pending, error, shown, frame]);

  const running = playing && !error;

  function togglePlay() {
    if (!running && frame === LAST_FRAME) setFrame(0);
    setPlaying(!running);
  }

  // The output can still belong to the previous dataset.
  const noise = output?.data === 'noise';
  const describe = noise ? undefined : (index: number) => `Group ${output!.group[index] + 1}`;
  const labels = (points: Points) => noise ? [] : groupLabels(points, output!.group);
  return (
    <DemoLayout
      pending={pending && !running} error={error}
      controls={<>
        <SelectControl label="Data" value={data} options={toOptions(groupDataNames)} onChange={setData} />
        <RangeControl label="Perplexity" value={perplexity} min={2} max={30} onChange={setPerplexity} />
        <RangeControl label="Iterations (nIter)" value={frame} min={0} max={LAST_FRAME} format={value => String(ITERATIONS[value])}
          onChange={value => { setPlaying(false); setFrame(value); }} />
      </>}
      hint={data === 'noise'
        ? 'This cloud has no groups. Lower the perplexity to 2: any clumps you see are made by the algorithm, not by the data.'
        : 'Group 4 is wide and group 5 is far away in the data. The table shows how much of that the t-SNE map keeps. Change the perplexity: both ratios move although the data stay the same.'}
    >
      <ButtonRow>
        <Button onClick={togglePlay}>{running ? 'Pause' : frame === LAST_FRAME ? 'Play from the start' : 'Play'}</Button>
        <span>Each step is a new fit with the same seed and a larger nIter.</span>
      </ButtonRow>
      {output && <>
        <Columns>
          <Card title="Input: first two principal components of ten">
            <Panel title="First two principal components of the input" points={output.pca} series={output.group} describe={describe}
              labels={labels(output.pca)} xLabel="PCA 1" yLabel="PCA 2" />
          </Card>
          <Card title={`t-SNE map after ${output.iterations} iterations`}>
            <Panel title={`t-SNE map after ${output.iterations} iterations`} points={output.tsne} series={output.group} describe={describe}
              labels={labels(output.tsne)} xLabel="t-SNE 1" yLabel="t-SNE 2" />
          </Card>
        </Columns>
        <Metrics live={!running} items={[
          { label: 'Trustworthiness of the t-SNE map', value: output.trust.tsne.toFixed(3), note: '1 is best' },
          { label: 'Trustworthiness of the PCA map', value: output.trust.pca.toFixed(3), note: `${TRUST_NEIGHBORS} neighbors` },
          ...(noise ? [] : [{ label: 'Nearest neighbor is in the same group', value: percent(output.agreement) }]),
          { label: 'Width of the t-SNE map', value: fixed(output.width, 1), note: 'units' },
        ]} />
        {!noise && (
          <DataTable caption="Sizes and distances in the data and in the map" columns={['Ratio', 'Data', 't-SNE map']} rows={[
            ['Width of group 4 / group 1', times(output.ratios.spread.data), times(output.ratios.spread.map)],
            ['Distance 1 to 5 / 1 to 2', times(output.ratios.gap.data), times(output.ratios.gap.map)],
          ]} />
        )}
      </>}
    </DemoLayout>
  );
}

export default function ManifoldView({ id }: DemoViewProps) {
  switch (id) {
    case 'isomap': return <IsomapDemo />;
    case 'locally-linear-embedding': return <LleDemo />;
    case 'mds': return <MdsDemo />;
    case 'spectral-embedding': return <SpectralDemo />;
    default: return <TsneDemo />;
  }
}
