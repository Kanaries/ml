'use client';

import { useEffect, useRef, useState } from 'react';
import { utils } from '@kanaries/ml';
import { StatCards } from '@/components/tools/StatCards';
import { CodeTabs } from '@/components/tools/CodeTabs';
import { downloadSvgAsPng, downloadText, readUrlToolState, writeUrlToolState } from '@/components/tools/clientUtils';
import styles from '@/components/tools/interactive.module.css';
import diagramStyles from './crossValidation.module.css';
import { auditFolds, generateGroupedDataset } from './crossValidationEngine';

const splitters = ['KFold', 'StratifiedKFold', 'GroupKFold', 'StratifiedGroupKFold', 'GroupShuffleSplit', 'TimeSeriesSplit'] as const;
type Splitter = typeof splitters[number];
const defaults = { splitter: 'KFold' as Splitter, nSplits: 5, nSamples: 48, nGroups: 8, positiveRate: 0.3, shuffle: false, groupedOrder: false };
type Settings = typeof defaults;
const sliders = [
  { key: 'nSplits', label: 'Folds', min: 2, max: 6 },
  { key: 'nSamples', label: 'Samples', min: 24, max: 60 },
  { key: 'nGroups', label: 'Entity groups', min: 6, max: 12 },
  { key: 'positiveRate', label: 'Positive class rate', min: 15, max: 50 },
] as const;
const percent = (value: number) => `${(100 * value).toFixed(1)}%`;
const colors = { Train: 'var(--cv-train)', Test: 'var(--cv-test)', Unused: 'var(--cv-unused)', 'Shared group': 'var(--cv-shared)' };
const groupColors = Array.from({ length: 6 }, (_, i) => `var(--cv-group-${i + 1})`);

function restore(): Settings {
  const raw = readUrlToolState() ?? {};
  const result = { ...defaults };
  if (splitters.includes(raw.splitter as Splitter)) result.splitter = raw.splitter as Splitter;
  for (const key of ['shuffle', 'groupedOrder'] as const) {
    if (typeof raw[key] === 'boolean') result[key] = raw[key];
  }
  for (const { key, min, max } of sliders) {
    const value = raw[key];
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    const scale = key === 'positiveRate' ? 100 : 1;
    result[key] = Math.max(min, Math.min(max, Math.round(value * scale))) / scale;
  }
  return result;
}

export function CrossValidationPlayground() {
  const [state, setState] = useState(defaults);
  const svg = useRef<SVGSVGElement>(null);
  useEffect(() => {
    const load = () => setState(restore());
    load();
    window.addEventListener('hashchange', load);
    return () => window.removeEventListener('hashchange', load);
  }, []);
  function change(patch: Partial<Settings>) {
    const next = { ...state, ...patch };
    setState(next);
    writeUrlToolState(next);
  }
  const { splitter, nSplits, shuffle, nGroups } = state;
  const samples = generateGroupedDataset(state);
  const X = samples.map(s => [s.index]);
  const y = samples.map(s => s.y);
  const groups = samples.map(s => s.group);
  const usesGroups = splitter.includes('Group');
  const canShuffle = ['KFold', 'StratifiedKFold', 'StratifiedGroupKFold'].includes(splitter);
  const options: { nSplits: number; shuffle?: boolean; randomState?: number; trainSize?: number; testSize?: number } = { nSplits };
  if (canShuffle) {
    options.shuffle = shuffle;
    if (shuffle) options.randomState = 42;
  }
  if (splitter === 'GroupShuffleSplit') {
    options.testSize = Math.ceil(nGroups / 4);
    options.trainSize = nGroups - options.testSize - 1;
    options.randomState = 42;
  }
  const positives = y.reduce((sum, label) => sum + label, 0);
  const tooFew = splitter === 'StratifiedKFold' && Math.min(positives, y.length - positives) < nSplits;
  const model = new utils.ModelSelection[splitter](options);
  const folds = tooFew ? [] : model.split(X, y, groups);
  const audit = auditFolds(samples, folds);
  const height = 108 + 30 * (folds.length + 2);
  const cell = 768 / samples.length;
  const diagnostic = audit.totalLeakedFoldGroups
    ? `${splitter} shares entities across train and test in ${audit.totalLeakedFoldGroups} fold/group pairs. For predictions on new entities, try StratifiedGroupKFold.`
    : `${splitter} keeps entities separate across all ${folds.length} splits of this dataset.`;
  const jsArgs = usesGroups ? 'X, y, groups' : splitter === 'StratifiedKFold' ? 'X, y' : 'X';
  const pyKeys: Record<string, string> = { nSplits: 'n_splits', shuffle: 'shuffle', randomState: 'random_state', trainSize: 'train_size', testSize: 'test_size' };
  const pyOptions = Object.entries(options).map(([k, v]) => `${pyKeys[k]}=${typeof v === 'boolean' ? (v ? 'True' : 'False') : v}`).join(', ');
  const javascript = `import { utils } from '@kanaries/ml';

const y = ${JSON.stringify(y)};
const groups = ${JSON.stringify(groups)};
const X = y.map((_, i) => [i]);
const cv = new utils.ModelSelection.${splitter}(${JSON.stringify(options)});
console.log(cv.split(${jsArgs}));`;
  const python = `from sklearn.model_selection import ${splitter}

y = ${JSON.stringify(y)}
groups = ${JSON.stringify(groups)}
X = [[i] for i in range(len(y))]
cv = ${splitter}(${pyOptions})
for train, test in cv.split(${jsArgs}):
    print(train.tolist(), test.tolist())`;

  return <div className={styles.calculator}>
    <div role="group" aria-label="Splitter" className={styles.tabs}>
      {splitters.map(name => <button type="button" key={name} aria-pressed={name === splitter}
        className={`${styles.tab} ${name === splitter ? styles.tabActive : ''}`} onClick={() => change({ splitter: name })}>{name}</button>)}
    </div>
    <div className={styles.panel}>
      <div className={styles.sliderGrid}>{sliders.map(({ key, label, min, max }) => {
        const scale = key === 'positiveRate' ? 100 : 1;
        const value = Math.round(state[key] * scale);
        return <label key={key} className={styles.sliderRow}>{label}
          <input type="range" min={min} max={max} value={value} onChange={e => change({ [key]: Number(e.target.value) / scale })} />
          <output>{value}{scale === 100 && '%'}</output>
        </label>;
      })}</div>
      <div className={styles.actions}>
        <label>Dataset ordering <select className={styles.tab} value={state.groupedOrder ? 'ordered' : 'interleaved'}
          onChange={e => change({ groupedOrder: e.target.value === 'ordered' })}>
          <option value="ordered">Ordered by Group/Time</option><option value="interleaved">Interleaved</option>
        </select></label>
        {canShuffle && <label><input type="checkbox" checked={shuffle} onChange={e => change({ shuffle: e.target.checked })} /> Shuffle</label>}
      </div>
    </div>
    <p role="status" className={tooFew ? styles.error : styles.probability}>{tooFew
      ? `Only ${positives} positive samples for ${nSplits} folds. Reduce folds or increase the sample count or positive rate to run StratifiedKFold.`
      : `${diagnostic} ${audit.totalLookaheadViolations ? `For forecasting, ${audit.totalLookaheadViolations} training rows across folds occur after validation begins.` : 'Training never extends beyond the first test time.'}`}</p>
    <div className={styles.chartCard}>
      <h3 className={styles.chartTitle}>Cross-validation split diagram</h3>
      <div style={{ overflowX: 'auto' }}>
        <svg ref={svg} xmlns="http://www.w3.org/2000/svg" className={`${styles.chartSvg} ${diagramStyles.diagram}`} style={{ minWidth: 680 }} viewBox={`0 0 900 ${height}`}
          role="img" aria-label={`${splitter} sample assignments, class labels and entity groups`} fontFamily="sans-serif" fontSize="12" fill="var(--cv-label)">
          <rect width="900" height={height} fill="var(--viz-surface)" />
          <text x="12" y="20" fontWeight="bold">{splitter}</text>
          <text x="112" y="20">Sample 0</text><text x="880" y="20" textAnchor="end">Sample {samples.length - 1}</text>
          {['Class label (y)', 'Entity group', ...folds.map((_, i) => `Fold ${i + 1}`)].map((label, row) => {
            const fold = folds[row - 2];
            const top = 32 + row * 30;
            return <g key={label}>
              <text x="12" y={top + 16}>{label}</text>
              {samples.map(({ index, group, y: target }) => {
                const groupNumber = Number(group.slice(1));
                const role = fold?.testIndices.includes(index) ? 'Test' : fold?.trainIndices.includes(index) ? 'Train' : 'Unused';
                const shared = role !== 'Unused' && audit.folds[row - 2]?.leakedGroups.includes(group);
                const fill = row === 0 ? (target ? 'var(--cv-positive)' : 'var(--cv-negative)') : row === 1 ? groupColors[(groupNumber - 1) % groupColors.length] : colors[role];
                const x = 112 + index * cell;
                return <g key={index}>
                  <title>{`Sample ${index} · y=${target} · ${group}${fold ? ' · ' + role : ''}${shared ? ' · shared group' : ''}`}</title>
                  <rect x={x} y={top} width={cell - 1} height="22" fill={fill} />
                  {row < 2 && <text x={x + (cell - 1) / 2} y={top + 15} textAnchor="middle" fontSize="10">{row === 0 ? target : groupNumber}</text>}
                  {shared && <rect x={x} y={top + 18} width={cell - 1} height="4" fill={colors['Shared group']} />}
                </g>;
              })}
            </g>;
          })}
          {Object.entries(colors).map(([label, fill], i) => <g key={label} transform={`translate(${112 + i * 145},${height - 49})`}>
            <rect width="18" height={i === 3 ? 4 : 12} y={i === 3 ? 8 : 0} fill={fill} /><text x="24" y="11">{label}</text>
          </g>)}
          <text x="112" y={height - 12}>Entity numbers identify G1 through G{nGroups}. A rust underline marks an entity on both sides of a fold.</text>
        </svg>
      </div>
    </div>
    {!tooFew && <>
      <StatCards items={[
        { label: 'Folds', value: folds.length }, { label: 'Total samples', value: samples.length },
        { label: 'Overall positive rate', value: percent(audit.overallPositiveRate) },
        { label: 'Max fold class drift', value: `${(audit.maxClassDrift * 100).toFixed(1)} pp` },
        { label: 'Leaked group pairs', value: audit.totalLeakedFoldGroups },
        { label: 'Lookahead violations', value: audit.totalLookaheadViolations },
        { label: 'Avg train size', value: folds.reduce((n, f) => n + f.trainIndices.length, 0) / nSplits, digits: 1 },
        { label: 'Avg test size', value: folds.reduce((n, f) => n + f.testIndices.length, 0) / nSplits, digits: 1 },
      ]} />
      <div style={{ overflowX: 'auto' }}><table className={styles.table}>
        <caption>Per-fold summary</caption>
        <thead><tr>{['Fold', 'Train n', 'Test n', 'Train pos %', 'Test pos %', 'Leaked groups', 'Status'].map(h => <th key={h}>{h}</th>)}</tr></thead>
        <tbody>{audit.folds.map(f => <tr key={f.fold}>
          <th scope="row">{f.fold}</th><td>{f.trainCount}</td><td>{f.testCount}</td><td>{percent(f.trainPosRate)}</td>
          <td>{percent(f.testPosRate)}</td><td>{f.leakedGroups.join(', ') || 'None'}</td>
          <td>{[f.leakedGroups.length > 0 && 'Entity overlap', f.lookaheadViolations > 0 && `Lookahead (${f.lookaheadViolations})`].filter(Boolean).join(' · ') || 'Clear'}</td>
        </tr>)}</tbody>
      </table></div>
      <div className={styles.actions}>
        <button type="button" className={styles.buttonSecondary} onClick={() => downloadText('fold-indices.json', JSON.stringify(folds, null, 2), 'application/json')}>Download fold indices JSON</button>
        <button type="button" className={styles.buttonSecondary} onClick={() => {
          const rows = folds.flatMap((f, i) => samples.map(s => [i + 1, s.index,
            f.trainIndices.includes(s.index) ? 'train' : f.testIndices.includes(s.index) ? 'test' : 'unused'].join(',')));
          downloadText('fold-indices.csv', ['fold,index,role', ...rows].join('\n'));
        }}>Download fold indices CSV</button>
        <button type="button" className={styles.buttonSecondary} onClick={() => downloadSvgAsPng(svg.current, 'split-diagram.png')}>Download split diagram PNG</button>
      </div>
      <h3>Reproduce this split</h3>
      <p className={styles.hint}>Both examples use the displayed samples. Random generators and tie handling can produce different fold indices across libraries. Copy the page URL to share your settings.</p>
      <CodeTabs javascript={javascript} python={python} />
    </>}
  </div>;
}
