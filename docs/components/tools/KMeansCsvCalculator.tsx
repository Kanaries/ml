'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import { Clusters, Decomposition, Metrics } from '@kanaries/ml';
import { CodeTabs } from './CodeTabs';
import { DataInput, parseNumericTable } from './DataInput';
import { StatCards, formatMetric } from './StatCards';
import { downloadSvgAsPng, downloadText, readUrlToolState, writeUrlToolState } from './clientUtils';
import { projectTo2D, recommendElbowK, standardizeFeatures, summarizeClusters, unscaleCentroids } from './kmeansCsvMath';
import styles from './interactive.module.css';

const presets = [
  { label: 'SaaS Accounts', value: `monthly_spend,weekly_active_days,support_tickets,seats
39,1,0,2
59,2,1,3
49,1,1,2
75,2,0,4
65,2,1,3
45,1,0,2
370,4,3,18
420,4,4,20
460,5,3,23
395,4,2,19
485,5,4,25
440,4,3,22
2100,6,9,105
2350,7,11,118
1980,6,10,96
2540,7,12,125
2250,6,9,110
2420,7,10,120` },
  { label: 'Iris-Like Botanical', value: `petal_length,petal_width,sepal_length
1.3,0.2,4.8
1.5,0.3,5.1
1.4,0.2,5.0
1.6,0.4,5.2
1.4,0.3,4.9
1.5,0.2,5.3
3.9,1.1,5.7
4.2,1.3,5.9
4.1,1.2,6.0
4.4,1.4,6.1
4.0,1.3,5.8
4.3,1.4,6.2
5.8,2.2,6.8
6.1,2.4,7.1
5.7,2.0,6.7
6.3,2.5,7.3
5.9,2.1,6.9
6.0,2.3,7.0` },
  { label: '2D Retail Locations', value: `foot_traffic_k,avg_basket_usd
11,18
13,21
10,20
12,17
14,19
11,78
14,82
12,75
10,80
13,77
58,18
62,21
60,17
55,20
59,22
57,78
61,82
60,75
56,80
63,77` },
];

const colors = ['#1d5281', '#bd521e', '#28836a', '#995398', '#896323', '#5084ac', '#a33e5a', '#63693b']
  .map((light, i) => `var(--viz-series-${i + 1}, ${light})`);
const options = { n_init: 10, max_iter: 300, tol: 0.0001 };

function sweep(csv: string, standardize: boolean, randomState: number) {
  const { rows: X, headers } = parseNumericTable(csv);
  if (X.length < 3) throw new Error('Add at least three numeric rows to compare cluster counts.');
  if (csv.split(/\r?\n/).some(line => line.trim() && line.split(/[,;\t]/).some(cell => !cell.trim()))) {
    throw new Error('Fill every cell with a number before fitting.');
  }
  const scaling = standardize ? standardizeFeatures(X) : null;
  const XFit = scaling?.scaled ?? X;
  const maxK = Math.min(8, X.length - 1);
  const fits = Array.from({ length: maxK }, (_, i) => {
    const k = i + 1;
    const model = new Clusters.KMeans({ ...options, random_state: randomState, n_clusters: k });
    const labels = model.fitPredict(XFit);
    const centroids = model.getCentroids();
    if (!centroids) throw new Error('The model could not fit centroids.');
    const valid = k >= 2 && new Set(labels).size === k;
    const score = valid ? Metrics.silhouetteScore(XFit, labels) : NaN;
    return { k, labels, centroids, inertia: model.getInertia(), silhouette: Number.isFinite(score) ? score : null };
  });
  const pca = headers.length >= 3 ? new Decomposition.PCA({ nComponents: 2 }) : null;
  const projected = pca?.fitTransform(XFit);
  return { X, XFit, headers, scaling, fits, maxK, recommended: recommendElbowK(fits), pca, projected };
}

function selectedFit(data: ReturnType<typeof sweep>, k: number) {
  const { X, XFit, scaling, pca, projected } = data;
  const fit = data.fits[k - 1];
  const centers = !pca && scaling ? unscaleCentroids(fit.centroids, scaling.means, scaling.stds) : fit.centroids;
  const plot = projectTo2D(X, centers, projected, pca?.transform(fit.centroids));
  if (!pca) plot.axisLabels = [data.headers[0], data.headers[1] ?? 'Baseline'];
  const db = fit.silhouette === null ? NaN : Metrics.daviesBouldinScore(XFit, fit.labels);
  return { ...fit, plot, db, groups: summarizeClusters(X, fit.labels, k) };
}

function axis(values: number[], start: number, end: number) {
  const min = values.reduce((a, b) => Math.min(a, b), Infinity);
  const max = values.reduce((a, b) => Math.max(a, b), -Infinity);
  const padding = (max - min) * 0.08 || 1;
  const lo = min - padding;
  const hi = max + padding;
  return { min, max, pos: (v: number) => start + (v - lo) / (hi - lo) * (end - start) };
}

function snippets(data: ReturnType<typeof sweep>, k: number, seed: number) {
  const rows = JSON.stringify(data.X);
  const jsScale = data.scaling ? `const means = ${JSON.stringify(data.scaling.means)};
const stds = ${JSON.stringify(data.scaling.stds)};
const XFit = X.map(row => row.map((v, j) => (v - means[j]) / stds[j]));` : 'const XFit = X;';
  return {
    javascript: `import { Clusters, Metrics } from '@kanaries/ml';

const X = ${rows};
${jsScale}
const model = new Clusters.KMeans({
  n_clusters: ${k}, random_state: ${seed}, n_init: 10, max_iter: 300, tol: 1e-4,
});
const labels = model.fitPredict(XFit);
console.log({ labels, centers: model.getCentroids(), inertia: model.getInertia() });
if (new Set(labels).size === ${k}) {
  console.log(Metrics.silhouetteScore(XFit, labels), Metrics.daviesBouldinScore(XFit, labels));
}`,
    python: `import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

X = np.array(${rows}, dtype=float)
X_fit = ${data.scaling ? 'StandardScaler().fit_transform(X)' : 'X'}
model = KMeans(n_clusters=${k}, random_state=${seed}, init="k-means++",
               n_init=10, max_iter=300, tol=1e-4, algorithm="lloyd")
labels = model.fit_predict(X_fit)
print(labels, model.cluster_centers_, model.inertia_)
if len(set(labels)) == ${k}:
    print(silhouette_score(X_fit, labels), davies_bouldin_score(X_fit, labels))`,
  };
}

type UrlState = { csv: string; k: number; standardize: boolean; randomState: number };
function validSeed(value: number) {
  return Number.isInteger(value) && value >= 0 && value <= 4294967295;
}

export function KMeansCsvCalculator() {
  const [csv, setCsv] = useState(presets[0].value);
  const [requestedK, setK] = useState(3);
  const [standardize, setStandardize] = useState(true);
  const [randomState, setSeed] = useState(42);
  const [hydrated, setHydrated] = useState(false);
  const scatterRef = useRef<SVGSVGElement>(null);
  const elbowRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const state = readUrlToolState<UrlState>();
    if (state) {
      if (typeof state.csv === 'string') setCsv(state.csv);
      if (Number.isInteger(state.k)) setK(Math.max(2, Math.min(8, state.k)));
      if (typeof state.standardize === 'boolean') setStandardize(state.standardize);
      if (validSeed(state.randomState)) setSeed(state.randomState);
    }
    setHydrated(true);
  }, []);

  const result = useMemo(() => {
    try {
      return { data: sweep(csv, standardize, randomState) };
    } catch (error) {
      return { error: error instanceof Error ? error.message : 'Unable to cluster this table.' };
    }
  }, [csv, standardize, randomState]);
  const data = result.data;
  const k = Math.min(requestedK, data?.maxK ?? 8);
  const fit = useMemo(() => data && selectedFit(data, k), [data, k]);
  useEffect(() => {
    if (hydrated) writeUrlToolState({ csv, k, standardize, randomState });
  }, [hydrated, csv, k, standardize, randomState]);

  const scatter = fit?.plot;
  const coords = scatter ? [...scatter.points, ...scatter.centers] : [];
  const x = axis(coords.map(point => point[0]), 56, 360);
  const y = axis(coords.map(point => point[1]), 198, 24);
  const maxInertia = data?.fits.reduce((m, point) => Math.max(m, point.inertia), 0) || 1;
  const kx = (value: number) => 56 + (value - 1) * 304 / ((data?.maxK ?? 2) - 1);
  const iy = (value: number) => 198 - value / maxInertia * 158;

  const exportCsv = () => {
    if (!data || !fit) return;
    const header = [...data.headers, 'cluster'].map(name => /[",]/.test(name) ? '"' + name.replaceAll('"', '""') + '"' : name);
    downloadText('clustered.csv', [header.join(','), ...data.X.map((row, i) => [...row, fit.labels[i]].join(','))].join('\n'));
  };

  return <div className={styles.calculator}>
    <div className={styles.grid}>
      <section className={styles.panel}>
        <h2 className={styles.panelTitle}>Input features</h2>
        <DataInput label="Numeric CSV or TSV" hint="Use one row per sample. Every column contributes to the distance."
          value={csv} onChange={setCsv} examples={presets} />
      </section>
      <section className={styles.panel}>
        <h2 className={styles.panelTitle}>Cluster settings</h2>
        <div className={styles.sliderGrid}>
          <label className={styles.sliderRow}>Clusters (k)
            <input type="range" min={2} max={data?.maxK ?? 8} step={1} value={k} disabled={!data}
              onChange={e => setK(Number(e.target.value))} /><strong>{k}</strong>
          </label>
          <div className={styles.actions}><button type="button" className={styles.sampleButton} disabled={!data}
            onClick={() => data && setK(data.recommended)}>Use Recommended k</button></div>
          <label><input type="checkbox" checked={standardize} onChange={e => setStandardize(e.target.checked)} /> Standardize features (recommended)</label>
          <label className={styles.field}>Random seed
            <input className={styles.input} type="number" min={0} max={4294967295} step={1} value={randomState}
              onChange={e => { const seed = Number(e.target.value); if (validSeed(seed)) setSeed(seed); }} />
          </label>
        </div>
        {result.error && <p className={styles.error} role="alert">{result.error}</p>}
        {data && fit && <StatCards items={[
          { label: 'Selected k', value: k }, { label: 'Recommended k', value: data.recommended },
          { label: 'Inertia / WCSS', value: fit.inertia }, { label: 'Silhouette Score', value: fit.silhouette ?? '—' },
          { label: 'Davies–Bouldin Index', value: fit.db }, { label: 'Samples (n)', value: data.X.length },
          { label: 'Features (p)', value: data.headers.length }, { label: 'Scaling Mode', value: standardize ? 'Standardized' : 'Original' },
        ]} />}
      </section>
    </div>
    {data && fit && scatter && <>
      <div className={styles.visualGrid}>
        <section className={styles.chartCard}>
          <h3 className={styles.chartTitle}>Cluster Scatter Plot</h3>
          <svg ref={scatterRef} className={styles.chartSvg} viewBox="0 0 390 248" role="img" aria-label="Samples colored by cluster with centroid crosses">
            <rect width="390" height="248" fill="var(--viz-surface)" />
            <path d="M56 24V198H360" fill="none" stroke="var(--viz-axis)" />
            <g fontSize="10" fill="var(--viz-label)">
              {[...new Set([x.min, x.max])].map(v => <text key={v} x={x.pos(v)} y="214" textAnchor="middle">{Number(v.toPrecision(4))}</text>)}
              {[...new Set([y.min, y.max])].map(v => <text key={v} x="52" y={y.pos(v)} textAnchor="end">{Number(v.toPrecision(4))}</text>)}
              <text x="208" y="237" textAnchor="middle">{scatter.axisLabels[0]}</text>
              <text transform="translate(13 112) rotate(-90)" textAnchor="middle">{scatter.axisLabels[1]}</text>
            </g>
            {scatter.points.map(([a, b], i) => <circle key={i} cx={x.pos(a)} cy={y.pos(b)} r="4.5" fill={colors[fit.labels[i]]}>
              <title>{`Row ${i + 1}, cluster ${fit.labels[i]}`}</title></circle>)}
            {scatter.centers.map(([a, b], i) => fit.groups[i].count > 0 && <g key={i} transform={`translate(${x.pos(a)} ${y.pos(b)})`}>
              <title>{`Cluster ${i} centroid`}</title>
              <path d="M-6 0H6M0 -6V6" stroke="var(--viz-surface)" strokeWidth="5" />
              <path d="M-6 0H6M0 -6V6" stroke="var(--color-fd-foreground)" strokeWidth="2.5" />
            </g>)}
          </svg>
        </section>
        <section className={styles.chartCard}>
          <h3 className={styles.chartTitle}>Elbow &amp; Silhouette Plot</h3>
          <svg ref={elbowRef} className={styles.chartSvg} viewBox="0 0 390 248" role="img" aria-label="Inertia by cluster count with silhouette scores beside each point">
            <rect width="390" height="248" fill="var(--viz-surface)" />
            <path d="M56 24V198H360" fill="none" stroke="var(--viz-axis)" />
            <g fontSize="10" fill="var(--viz-label)">
              <text x="12" y="18">WCSS</text><text x="51" y="43" textAnchor="end">{Number(maxInertia.toPrecision(3))}</text>
              <text x="51" y="201" textAnchor="end">0</text><text x="208" y="237" textAnchor="middle">Cluster count (k)</text>
            </g>
            <line x1={kx(k)} x2={kx(k)} y1="29" y2="198" stroke="var(--viz-orange)" strokeDasharray="3 4" />
            <polyline points={data.fits.map(p => `${kx(p.k)},${iy(p.inertia)}`).join(' ')} fill="none" stroke="var(--viz-blue)" strokeWidth="2" />
            {data.fits.map(p => <g key={p.k} textAnchor="middle" fontSize="11">
              <circle cx={kx(p.k)} cy={iy(p.inertia)} r={p.k === k ? 6 : 4} fill={p.k === k ? 'var(--viz-orange)' : 'var(--viz-blue)'} />
              <text x={kx(p.k)} y={iy(p.inertia) - 10} fill="var(--viz-green)">{p.silhouette?.toFixed(2) ?? '—'}</text>
              <text x={kx(p.k)} y="215" fill="var(--viz-label)">{p.k}</text>
            </g>)}
          </svg>
          <p className={styles.hint}>The line shows inertia. Numbers above the points show silhouette. Orange marks the selected k.</p>
        </section>
      </div>
      <section className={styles.panel}>
        <h3 className={styles.panelTitle}>Cluster profiles</h3>
        <p className={styles.hint}>Feature means use original units. Colors match the scatter plot.</p>
        <div className={styles.preview}><table className={styles.table}>
          <thead><tr><th>Cluster ID</th><th>Size</th><th>Share %</th>{data.headers.map((name, j) => <th key={j}>{name}</th>)}</tr></thead>
          <tbody>{fit.groups.map(group => <tr key={group.cluster}>
            <th><span style={{ color: colors[group.cluster] }}>●</span> {group.cluster}</th>
            <td>{group.count}</td><td>{formatMetric(100 * group.share, 1)}%</td>
            {group.means.map((mean, j) => <td key={j}>{formatMetric(mean)}</td>)}
          </tr>)}</tbody>
        </table></div>
        {fit.silhouette === null && <p className={styles.hint}>Some centers have no assigned samples. Separation scores are unavailable for this fit.</p>}
        <div className={styles.actions}>
          <button className={styles.button} type="button" onClick={exportCsv}>Download Clustered CSV</button>
          <button className={styles.buttonSecondary} type="button" onClick={() => downloadSvgAsPng(scatterRef.current, 'kmeans-scatter.png')}>Download Scatter PNG</button>
          <button className={styles.buttonSecondary} type="button" onClick={() => downloadSvgAsPng(elbowRef.current, 'kmeans-elbow.png')}>Download Elbow PNG</button>
        </div>
      </section>
      <CodeTabs {...snippets(data, k, randomState)} />
    </>}
  </div>;
}
