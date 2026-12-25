'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import { Card, DataTable, DemoLayout, demoStyles, fixed, Legend, Metrics, RangeControl, SelectControl, toOptions, type LegendItem } from '../../ui';
import { useEngine } from '../../useEngine';
import { column, euclidean } from '../manifold/measures';
import { findLandmarks, Panel, RampLegend, Scene, toShares, type PanelProps } from '../manifold/parts';
import styles from './embeddings.module.css';
import {
  datasetNames, makeData, methodNames, NEIGHBORS, PERPLEXITY, SCORED_NEIGHBORS,
  type Data, type Dataset, type Input, type Method, type Output, type Points,
} from './shared';

const METHODS = toOptions(methodNames);

const goals: Record<Method, string> = {
  pca: 'Keeps the two directions with the most variance.',
  mds: 'Keeps straight-line distances. Its map is the PCA map.',
  isomap: 'Keeps the shortest paths through the neighbor graph.',
  lle: 'Keeps the mix of neighbors that rebuilds each sample.',
  spectral: 'Puts samples that are joined by an edge close together.',
  tsne: 'Keeps close samples close. Says little about far ones.',
};

const hints: Record<Dataset, string> = {
  roll: 'Move Neighbors from 6 to 7. A few edges now jump between layers, and Isomap measures its paths through them instead of along the sheet. Then choose t-SNE and move Perplexity from 10 to 30.',
  curve: 'The layers of this sheet are farther apart than those of the roll. No edge jumps between them until Neighbors reaches 20. PCA has no such setting: it shows the S from the side and drops the height of the sheet.',
  rings: 'The rings pass through each other but never touch. PCA draws them crossing. t-SNE can draw them side by side, and then the map no longer tells you that they are linked.',
  groups: 'In 3D, groups 1 and 2 are close, group 3 is wide, and group 4 is far away. The PCA map still shows all three facts. The t-SNE map at perplexity 10 draws four groups of about the same width, and group 4 no farther from group 1 than group 2 is.',
};

const jumpNames: Record<Dataset, string> = {
  roll: 'Edges that jump between layers',
  curve: 'Edges that jump between layers',
  rings: 'Edges between the rings',
  groups: 'Edges between the groups',
};

const distanceNotes: Record<Dataset, string> = {
  roll: 'the distances along the sheet',
  curve: 'the distances along the sheet',
  rings: 'the distances around the ring, for samples of the same ring',
  groups: 'the straight-line distances in 3D',
};

type Marks = Pick<PanelProps, 'shares' | 'series' | 'labels' | 'describe'>;

/** Colors, shapes and labels that show in every plot which sample is which. */
function marksOf({ flat, group, labels }: Data): Marks {
  if (group) return { series: group, labels, describe: index => `Group ${group[index] + 1}` };
  const shares = toShares(flat!.map(row => row[0]));
  return { shares, labels: findLandmarks(shares), describe: index => `${Math.round(shares[index] * 100)}% of the way along the sheet` };
}

/** One label for all that a map puts on the same spot, so that none hides another. */
function joinLabels(labels: Data['labels'], map: Points) {
  const spans = [column(map, 0), column(map, 1)].map(values => Math.max(...values) - Math.min(...values));
  const joined: Data['labels'] = [];
  for (const label of labels) {
    const same = joined.find(({ sample }) => euclidean(map[sample], map[label.sample]) < 0.02 * Math.max(...spans));
    if (same) same.text += `, ${label.text}`;
    else joined.push({ ...label });
  }
  return joined;
}

function settingOf(method: Method, { neighbors, perplexity }: Output) {
  if (method === 'pca' || method === 'mds') return 'Neither slider changes it.';
  return method === 'tsne' ? `Uses perplexity ${perplexity}.` : `Uses ${neighbors} neighbors.`;
}

function MapCard({ label, method, onChange, output, marks }: {
  label: string; method: Method; onChange(method: Method): void; output: Output; marks: Marks;
}) {
  const map = output.maps[method];
  return (
    <Card>
      <div className={styles.map}>
        <SelectControl label={label} value={method} options={METHODS} onChange={onChange} />
        <Panel {...marks} labels={joinLabels(marks.labels ?? [], map)} title={`${methodNames[method]} map in two dimensions`} points={map} />
        <p className={demoStyles.hint}>{goals[method]} {settingOf(method, output)}</p>
      </div>
    </Card>
  );
}

export default function EmbeddingsView(_: DemoViewProps) {
  const [dataset, setDataset] = useState<Dataset>('roll');
  const [neighbors, setNeighbors] = useState(NEIGHBORS.initial);
  const [perplexity, setPerplexity] = useState(PERPLEXITY.initial);
  const [first, setFirst] = useState<Method>('pca');
  const [second, setSecond] = useState<Method>('isomap');
  const input = useMemo<Input>(() => ({ dataset, neighbors, perplexity }), [dataset, neighbors, perplexity]);
  const { output, error, pending } = useEngine<Input, Output>('embeddings', input);
  const shown = output?.dataset ?? dataset;
  const data = useMemo(() => makeData(shown), [shown]);
  const marks = useMemo(() => marksOf(data), [data]);
  const jump: LegendItem[] = output?.jumps.length ? [{ label: jumpNames[shown], color: 'var(--viz-orange)', shape: 'dashed' }] : [];
  const place = (method: Method) => [method === first && 'first', method === second && 'second'].filter(Boolean).join(' and ');

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Data" value={dataset} options={toOptions(datasetNames)} onChange={setDataset} />
        <RangeControl label="Neighbors in the graph" value={neighbors} min={NEIGHBORS.min} max={NEIGHBORS.max} onChange={setNeighbors} />
        <RangeControl label="Perplexity (t-SNE)" value={perplexity} min={PERPLEXITY.min} max={PERPLEXITY.max} onChange={setPerplexity} />
      </>}
      hint={hints[dataset]}
    >
      {output && <>
        <div className={styles.stage}>
          <Card title={`Input: ${data.X.length} samples in 3D and their neighbor graph`}>
            <Scene {...marks} key={shown} title={`${datasetNames[shown]} in 3D with its neighbor graph`} X={data.X} edges={output.edges} warnings={output.jumps} />
          </Card>
          {data.flat && (
            <Card title="The answer: the sheet laid flat">
              <Panel {...marks} title="The true sheet laid flat" points={data.flat} />
              <p className={demoStyles.hint}>No method sees this. It is only used for the colors and the scores.</p>
            </Card>
          )}
          <MapCard label="First map" method={first} onChange={setFirst} output={output} marks={marks} />
          <MapCard label="Second map" method={second} onChange={setSecond} output={output} marks={marks} />
        </div>
        {data.flat && <RampLegend from="1: one end of the sheet" to="5: the other end" />}
        {jump.length > 0 && <Legend items={jump} />}
        <Metrics items={[
          { label: jumpNames[shown], value: output.jumps.length, note: `of ${output.edges.length}` },
          { label: 'Pieces of the neighbor graph', value: output.pieces },
        ]} />
        {output.pieces > 1 && (
          <p className={demoStyles.hint}>
            The graph is in {output.pieces} pieces. Isomap joins them at their closest samples. LLE and spectral embedding have no information
            about where one piece lies relative to another, so do not read their maps across pieces. Spectral embedding can put all samples of a piece on one spot.
          </p>
        )}
        <Card title="How well each map keeps the data">
          <div className={styles.scores}>
            <DataTable caption="Scores of all six maps" columns={['Method', 'Trust\u00adworthiness', 'Neighbors kept', 'Distances kept']}
              rows={METHODS.map(({ value: method, label }) => {
                const { trust, kept, distances } = output.scores[method];
                return [
                  place(method) ? <strong key="name">{label} ({place(method)})</strong> : label,
                  trust.toFixed(3), `${Math.round(kept * 100)}%`, fixed(distances),
                ];
              })} />
          </div>
          <p className={`${demoStyles.hint} ${styles.note}`}>
            Trustworthiness is 1 if the {SCORED_NEIGHBORS} nearest samples on the map are also the nearest in 3D, and falls with every false neighbor.
            Neighbors kept is the share of the {SCORED_NEIGHBORS} nearest samples in 3D that are still among the {SCORED_NEIGHBORS} nearest on the map.
            Distances kept is the correlation between the distances on the map and {distanceNotes[shown]}.
            1 is a perfect straight-line relation, and 0 is none.
          </p>
        </Card>
      </>}
    </DemoLayout>
  );
}
