'use client';

import { useEffect, useMemo, useState, type PointerEvent } from 'react';
import {
  Button, ButtonRow, Card, CoordinateForm, DataTable, demoStyles, DemoLayout, fixed, Metrics, NOISE, Plot, RangeControl,
  SelectControl, SERIES, toOptions, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import {
  DEFAULT_EPS, DEFAULT_MIN_SAMPLES, EPS_RANGE, GROUPS, MIN_CLUSTER_SIZE, MIN_SAMPLES_RANGE, PLOT_HEIGHT, X_DOMAIN, Y_DOMAIN,
  datasetNames, makeSamples, modelNames,
  type Dataset, type DensityInput, type DensityOutput, type Model, type Role, type Sample, type Step,
} from './shared';
import styles from './density.module.css';

const DATASETS = toOptions(datasetNames);
const MODELS = toOptions(modelNames);
const MAX_ADDED = 30;
const STEP_MS = 60;
const HOVER_RADIUS = 0.3;
const MUTED = 'var(--color-fd-muted-foreground)';

/** What a point shows: its role, or how far the replay has come with it. */
type Look = Role | 'member' | 'waiting' | 'unseen';
type Shown = { label: number; look: Look };

const color = (label: number) => label < 0 ? NOISE : SERIES[label % SERIES.length];
const snapEps = (value: number) => {
  const steps = Math.round((value - EPS_RANGE.min) / EPS_RANGE.step);
  return Number(Math.min(EPS_RANGE.max, Math.max(EPS_RANGE.min, EPS_RANGE.min + steps * EPS_RANGE.step)).toFixed(2));
};
const points = (count: number) => count === 1 ? '1 point' : `${count} points`;

function Shape({ look, label }: { look: Look; label: number }) {
  const paint = color(label);
  switch (look) {
    case 'core':
    case 'member': return <circle r={3.9} fill={paint} stroke="var(--color-fd-background)" strokeWidth={0.8} />;
    case 'border': return <path d="M0-6L6 0 0 6-6 0Z" fill="var(--color-fd-background)" stroke={paint} strokeWidth={2.2} />;
    case 'noise': return <path d="M-3.6-3.6L3.6 3.6M3.6-3.6L-3.6 3.6" stroke={NOISE} strokeWidth={1.8} />;
    case 'waiting': return <circle r={3.6} fill="var(--color-fd-background)" stroke={paint} strokeWidth={2} />;
    case 'unseen': return <circle r={1.8} fill={MUTED} />;
  }
}

const legendText: Record<Look, string> = {
  core: 'Core point', member: 'Cluster member', border: 'Border point', noise: 'Noise',
  waiting: 'In the cluster, not searched yet', unseen: 'Not reached yet',
};

function MarkLegend({ looks }: { looks: Look[] }) {
  return (
    <ul className={`${demoStyles.legend} ${styles.legend}`}>
      {looks.map(look => (
        <li key={look}><svg viewBox="-7 -7 14 14" aria-hidden="true"><Shape look={look} label={0} /></svg>{legendText[look]}</li>
      ))}
      <li>Color and number: cluster</li>
    </ul>
  );
}

/** Labels and looks after the first `count` neighborhood searches. */
function replay(output: DensityOutput, count: number): Shown[] {
  const shown = output.samples.map((): Shown => ({ label: -1, look: 'unseen' }));
  for (const { point, cluster, joined } of output.steps.slice(0, count)) {
    for (const index of joined) {
      // A point that was marked as noise has been searched already and can only be a border point.
      shown[index] = { label: cluster, look: shown[index].look === 'noise' ? 'border' : 'waiting' };
    }
    shown[point] = { label: cluster, look: cluster < 0 ? 'noise' : output.neighbors[point] >= output.minSamples ? 'core' : 'border' };
  }
  return shown;
}

function show(output: DensityOutput, model: Model, count: number): Shown[] {
  if (model === 'dbscan' && count < output.steps.length) return replay(output, count);
  return output.models[model].labels.map((label, index) => ({
    label, look: label < 0 ? 'noise' : model === 'dbscan' ? output.roles[index] : 'member',
  }));
}

function describeStep({ point, cluster, seed, joined }: Step, output: DensityOutput) {
  const inside = `${points(output.neighbors[point])} within eps, itself included`;
  if (cluster < 0) return `The next unvisited point has ${inside}. That is fewer than minSamples = ${output.minSamples}, so it is marked as noise for now.`;
  if (seed) return `The next unvisited point has ${inside}. It is a core point and starts cluster ${cluster + 1}, with ${points(joined.length)}.`;
  if (output.neighbors[point] < output.minSamples) return `This point of cluster ${cluster + 1} has ${inside}. It is a border point, so the cluster does not grow from here.`;
  return `This point of cluster ${cluster + 1} has ${inside}. It is a core point and adds ${joined.length ? points(joined.length) : 'no new points'} to the cluster.`;
}

function describePoint(index: number, output: DensityOutput) {
  const { x, y } = output.samples[index];
  const inside = `The point at (${fixed(x)}, ${fixed(y)}) has ${points(output.neighbors[index])} within eps, itself included.`;
  const cluster = output.models.dbscan.labels[index] + 1;
  switch (output.roles[index]) {
    case 'core': return `${inside} That reaches minSamples = ${output.minSamples}: it is a core point of cluster ${cluster}.`;
    case 'border': return `${inside} That is fewer than minSamples = ${output.minSamples}, but a core point of cluster ${cluster} lies in its circle: it is a border point.`;
    case 'noise': return `${inside} That is fewer than minSamples = ${output.minSamples}, and no core point lies in its circle: it is noise.`;
  }
}

function PointsPlot({ output, shown, model, focus, onPick, onHover }: {
  output: DensityOutput; shown: Shown[]; model: Model; focus: number | null;
  onPick(x: number, y: number): void; onHover(index: number | null): void;
}) {
  function hover(event: PointerEvent<HTMLDivElement>) {
    if (event.pointerType !== 'mouse' || !(event.target instanceof SVGRectElement)) return onHover(null);
    const bounds = event.target.getBoundingClientRect();
    onHover(nearest(output.samples,
      X_DOMAIN[0] + (event.clientX - bounds.left) / bounds.width * (X_DOMAIN[1] - X_DOMAIN[0]),
      Y_DOMAIN[1] - (event.clientY - bounds.top) / bounds.height * (Y_DOMAIN[1] - Y_DOMAIN[0]),
      HOVER_RADIUS));
  }
  function overlay(scale: PlotScale) {
    if (focus === null) return null;
    const { x, y } = output.samples[focus];
    const radius = scale.x(output.eps) - scale.x(0);
    return (
      <g transform={`translate(${scale.x(x)} ${scale.y(y)})`} fill="none" stroke="currentColor">
        <circle r={radius} fill="currentColor" fillOpacity={0.07} strokeWidth={1.4} strokeDasharray="5 3" />
        <circle r={9} strokeWidth={1.6} />
      </g>
    );
  }
  return (
    <div onPointerMove={hover} onPointerLeave={() => onHover(null)}>
      <Plot title={`${output.samples.length} points labeled by ${modelNames[model]}`} xDomain={X_DOMAIN} yDomain={Y_DOMAIN}
        xLabel="Feature 1" yLabel="Feature 2" height={PLOT_HEIGHT} onPick={onPick}>
        {scale => <>
          {overlay(scale)}
          {shown.map(({ look, label }, index) => (
            <g key={index} transform={`translate(${scale.x(output.samples[index].x)} ${scale.y(output.samples[index].y)})`}>
              <Shape look={look} label={label} />
            </g>
          ))}
          {output.models[model].anchors.map((anchor, cluster) => shown[anchor].label === cluster && (
            <g key={cluster} transform={`translate(${scale.x(output.samples[anchor].x)} ${scale.y(output.samples[anchor].y)})`}>
              <g className={styles.badge}>
                <circle r={9.5} fill="var(--color-fd-background)" stroke={color(cluster)} strokeWidth={2} />
                <text y={4.5} textAnchor="middle" className={styles.mark}>{cluster + 1}</text>
              </g>
            </g>
          ))}
        </>}
      </Plot>
    </div>
  );
}

function nearest(samples: Sample[], x: number, y: number, radius: number) {
  let best: number | null = null;
  let distance = radius;
  samples.forEach((sample, index) => {
    const candidate = Math.hypot(sample.x - x, sample.y - y);
    if (candidate <= distance) {
      best = index;
      distance = candidate;
    }
  });
  return best;
}

function DistancePlot({ output, onEps }: { output: DensityOutput; onEps(eps: number): void }) {
  const { kDistances, eps, minSamples } = output;
  const core = kDistances.filter(distance => distance <= eps).length;
  const top = Math.max(EPS_RANGE.max, kDistances[kDistances.length - 1]) * 1.05;
  const bend = snapEps(output.bend);
  return (
    <Card title="k-distance plot for choosing eps"><div className={styles.stack}>
      <Plot title={`Sorted distance at which each point finds ${minSamples} points, with eps = ${fixed(eps)} marked`} height={250}
        xDomain={[0, kDistances.length]} yDomain={[0, top]} xLabel="Points, sorted by distance" yLabel={`Distance, k = ${minSamples}`}
        onPick={(_, y) => onEps(snapEps(y))}>
        {scale => <>
          <polyline fill="none" stroke={SERIES[0]} strokeWidth={2.2}
            points={kDistances.map((distance, index) => `${scale.x(index + 0.5)},${scale.y(distance)}`).join(' ')} />
          <path d={`M${scale.left} ${scale.y(eps)}H${scale.left + scale.width}M${scale.x(core)} ${scale.y(eps)}V${scale.y(0)}`}
            stroke={SERIES[1]} strokeWidth={1.8} strokeDasharray="6 4" fill="none" />
          <text x={scale.left + 8} y={scale.y(eps) - 6} className={`${styles.mark} ${styles.epsLabel}`}>{`eps = ${fixed(eps)}`}</text>
        </>}
      </Plot>
      <p className={styles.note}>
        The curve shows how far each point must reach to find {minSamples} points, itself included. {core} of {kDistances.length} points
        stay at or below eps: these are the core points. Click the plot to move eps.
      </p>
      <ButtonRow><Button onClick={() => onEps(bend)} disabled={bend === eps}>Set eps to the bend ({fixed(bend)})</Button></ButtonRow>
    </div></Card>
  );
}

function Comparison({ output }: { output: DensityOutput }) {
  const { groups } = output;
  const parameters: Record<Model, string> = {
    dbscan: `eps ${fixed(output.eps)}, minSamples ${output.minSamples}`,
    kmeans: `told k = ${groups}`,
    hdbscan: `min_samples ${output.minSamples}, no eps`,
  };
  const planted = output.samples.filter(({ group }) => group !== null && group >= 0).length;
  return (
    <Card title={`Agreement with the ${groups} planted groups`}><div className={styles.stack}>
      <DataTable caption="Comparison of DBScan, KMeans and HDBScan" columns={['Model', 'ARI', 'Clusters', 'Noise']}
        rows={(Object.keys(modelNames) as Model[]).map(model => {
          const { clusters, noise, score } = output.models[model];
          return [<>{modelNames[model]}<br /><small>{parameters[model]}</small></>, fixed(score), clusters, noise];
        })} />
      <p className={styles.note}>
        The adjusted Rand index (ARI) is 1 for the planted groups and about 0 for random labels. It counts the {planted} points of the
        groups, not the background or your points. A group point left as noise counts as a cluster of one.
      </p>
    </div></Card>
  );
}

export default function DensityView() {
  const [dataset, setDataset] = useState<Dataset>('moons');
  const [model, setModel] = useState<Model>('dbscan');
  const [eps, setEps] = useState<number>(DEFAULT_EPS);
  const [minSamples, setMinSamples] = useState(DEFAULT_MIN_SAMPLES);
  const [added, setAdded] = useState<Sample[]>([]);
  const [adding, setAdding] = useState(true);
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  // Searches replayed so far. Infinity shows the final labels, whatever the number of points.
  const [step, setStep] = useState(Infinity);
  const [playing, setPlaying] = useState(false);

  const groups = GROUPS[dataset];
  const samples = useMemo(() => [...makeSamples(dataset), ...added], [dataset, added]);
  const input = useMemo<DensityInput>(() => ({ samples, groups, eps, minSamples }), [samples, groups, eps, minSamples]);
  const { output, error, pending } = useEngine<DensityInput, DensityOutput>('density', input);

  const total = output?.steps.length ?? samples.length;
  const position = Math.min(step, total);
  const replaying = model === 'dbscan' && position < total;
  const running = playing && replaying;
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setStep(current => current + 1), STEP_MS);
    return () => clearInterval(timer);
  }, [running]);

  function goTo(next: number) {
    setPlaying(false);
    setStep(next >= total ? Infinity : next);
  }
  function togglePlay() {
    if (running) return goTo(position);
    if (position >= total) setStep(0);
    setPlaying(true);
  }
  function changeData(next: Sample[], focus: number | null) {
    goTo(Infinity);
    setHovered(null);
    setSelected(focus);
    setAdded(next);
  }
  function changeEps(next: number) {
    goTo(Infinity);
    setEps(next);
  }
  function add(x: number, y: number) {
    if (added.length >= MAX_ADDED || x < X_DOMAIN[0] || x > X_DOMAIN[1] || y < Y_DOMAIN[0] || y > Y_DOMAIN[1]) return;
    changeData([...added, { x, y, group: null }], samples.length);
  }
  function inspect(index: number | null) {
    goTo(Infinity);
    setModel('dbscan');
    setHovered(null);
    setSelected(index);
  }
  function pick(x: number, y: number) {
    if (adding) return add(x, y);
    inspect(nearest(samples, x, y, Infinity));
  }

  const shown = useMemo(() => output && show(output, model, position), [output, model, position]);
  const current = replaying && position > 0 ? output?.steps[position - 1] : undefined;
  let focus: number | null = null;
  if (output && replaying) focus = current?.point ?? null;
  else if (output && model === 'dbscan') {
    // Without a choice of the reader, a border point shows the most about the rule.
    const choice = hovered ?? selected ?? output.roles.indexOf('border');
    focus = choice >= 0 && choice < output.samples.length ? choice : null;
  }

  /** Keyboard counterpart of clicking a point. */
  const inspectNext = (offset: number) => inspect(((focus ?? selected ?? 0) + offset + samples.length) % samples.length);

  let status = 'Point at an observation, or switch to "Inspect a point" and click, to see its neighborhood.';
  if (output && model === 'kmeans') status = `KMeans was told to find ${output.groups} clusters. It gives every point to the nearest center, background points included.`;
  else if (model === 'hdbscan') status = `HDBScan does not use eps. It keeps groups of at least ${MIN_CLUSTER_SIZE} points that hold together over a range of distances, with minSamples as its min_samples.`;
  else if (output && current) status = `Search ${position} of ${total}. ${describeStep(current, output)}`;
  else if (replaying) status = 'No point has been searched yet.';
  else if (output && focus !== null) status = describePoint(focus, output);

  const count = (role: Role) => output?.roles.filter(entry => entry === role).length;
  const looks: Look[] = model !== 'dbscan' ? ['member', ...(model === 'hdbscan' ? ['noise' as const] : [])]
    : replaying ? ['core', 'border', 'noise', 'waiting', 'unseen'] : ['core', 'border', 'noise'];

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Dataset" value={dataset} options={DATASETS} onChange={value => { setDataset(value); changeData([], null); }} />
        <SelectControl label="Labels from" value={model} options={MODELS} onChange={value => { goTo(Infinity); setModel(value); }} />
        <RangeControl label="eps (radius)" value={eps} {...EPS_RANGE} format={value => value.toFixed(2)} onChange={changeEps} />
        <RangeControl label="minSamples" value={minSamples} {...MIN_SAMPLES_RANGE} onChange={value => { goTo(Infinity); setMinSamples(value); }} />
      </>}
      hint="The dashed circle has radius eps. Press Play to watch the clusters grow, move eps until the clusters break up or merge, or click to add points."
    >
      {!output && <p className={styles.loading}>Fitting the models.</p>}
      {output && shown && <div className={styles.split}>
        <div>
          <Card>
            <PointsPlot output={output} shown={shown} model={model} focus={focus} onPick={pick} onHover={setHovered} />
            <MarkLegend looks={looks} />
          </Card>
          <p className={styles.status} aria-live={running ? 'off' : 'polite'}>{status}</p>
          <RangeControl label="Neighborhood searches" value={position} min={0} max={total} format={value => `${value} of ${total}`}
            onChange={value => { setModel('dbscan'); goTo(value); }} />
          <ButtonRow>
            <Button onClick={() => { setModel('dbscan'); togglePlay(); }}>{running ? 'Pause' : 'Play'}</Button>
            <Button onClick={() => goTo(position + 1)} disabled={!replaying}>Next search</Button>
            <Button onClick={() => goTo(Infinity)} disabled={!replaying}>Final labels</Button>
          </ButtonRow>
          <p className={styles.note}>
            The replay is computed next to the library. It ends with the labels that DBScan.fitPredict returns for {output.agreeing} of {output.samples.length} points.
          </p>
          <ButtonRow>
            <Button onClick={() => setAdding(true)} pressed={adding}>Add a point</Button>
            <Button onClick={() => setAdding(false)} pressed={!adding}>Inspect a point</Button>
            <Button onClick={() => changeData(added.slice(0, -1), null)} disabled={!added.length}>Undo last point</Button>
            <span>{added.length} of {MAX_ADDED} points added</span>
          </ButtonRow>
          {adding
            ? <CoordinateForm xDomain={X_DOMAIN} yDomain={Y_DOMAIN} xLabel="Feature 1" yLabel="Feature 2" disabled={added.length >= MAX_ADDED} onAdd={add} />
            : <ButtonRow>
              <Button onClick={() => inspectNext(-1)}>Previous point</Button>
              <Button onClick={() => inspectNext(1)}>Next point</Button>
            </ButtonRow>}
        </div>
        <div>
          <Metrics items={[
            { label: 'DBScan core points', value: count('core') },
            { label: 'DBScan border points', value: count('border') },
            { label: 'DBScan noise points', value: count('noise') },
          ]} />
          <DistancePlot output={output} onEps={changeEps} />
          <Comparison output={output} />
        </div>
      </div>}
    </DemoLayout>
  );
}
