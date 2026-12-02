'use client';

import { useId, useMemo, useState, type FormEvent, type MouseEvent } from 'react';
import {
  classifierNames, defaultBoundaryOptions, fitBoundary, makeBoundaryDataset,
  type BoundaryDataset, type BoundaryOptions, type BoundaryPoint, type ClassifierId,
} from './classifierBoundaryEngine';
import styles from './classifierBoundary.module.css';

type NumericOption = 'c' | 'gamma' | 'regularization' | 'estimators' | 'depth' | 'learningRate' | 'folds';

const controls: Record<NumericOption, { label: string; min: number; max: number; step: number }> = {
  c: { label: 'Margin penalty (C)', min: 0.25, max: 8, step: 0.25 },
  gamma: { label: 'Kernel coefficient (γ)', min: 0.1, max: 3, step: 0.1 },
  regularization: { label: 'Covariance regularization', min: 0, max: 1, step: 0.05 },
  estimators: { label: 'Number of trees', min: 1, max: 24, step: 1 },
  depth: { label: 'Maximum tree depth', min: 1, max: 6, step: 1 },
  learningRate: { label: 'Learning rate', min: 0.05, max: 1, step: 0.05 },
  folds: { label: 'Cross-validation folds', min: 2, max: 5, step: 1 },
};

const modelControls: Record<ClassifierId, NumericOption[]> = {
  svc: ['c', 'gamma'],
  lda: ['regularization'],
  qda: ['regularization'],
  bagging: ['estimators', 'depth'],
  extraTrees: ['estimators', 'depth'],
  adaBoost: ['estimators', 'learningRate'],
  gradientBoosting: ['estimators', 'depth', 'learningRate'],
  xgboost: ['estimators', 'depth', 'learningRate'],
  histGradientBoosting: ['estimators', 'depth', 'learningRate'],
  voting: ['depth'],
  stacking: ['folds', 'depth'],
};

const modelHints: Record<ClassifierId, string> = {
  svc: 'Switch between a linear and an RBF kernel on the moons to see how a margin can follow a curve.',
  lda: 'LDA fits a single linear boundary. Shrink the shared covariance to see how the line rotates on overlapping blobs.',
  qda: 'QDA fits a covariance for each class. On the blobs, increase regularization to see how the two estimated shapes become more alike.',
  bagging: 'Each tree learns from a bootstrap sample. Increase the tree count to see which decisions survive the vote.',
  extraTrees: 'Extra Trees varies the candidate splits at random. Try a shallow forest and then increase its depth on XOR.',
  adaBoost: 'Each new stump gives more weight to missed training points. Try adding a contrary label and varying the number of rounds.',
  gradientBoosting: 'Each tree adjusts the scores from earlier rounds. Compare a few deep trees with many shallow ones.',
  xgboost: 'Each round grows a tree using gradients and curvature. Lower the learning rate to give each tree less influence.',
  histGradientBoosting: 'This model groups feature values into bins before splitting. Vary depth and rounds to see how finely it divides the plane.',
  voting: 'Gaussian Naive Bayes, LDA, and Extra Trees cast class votes in hard mode. Soft voting averages their probabilities.',
  stacking: 'Logistic regression learns from the out-of-fold probabilities of Gaussian Naive Bayes, LDA, and Extra Trees. Change the fold count to refit the stack.',
};

const plot = { left: 44, top: 12, width: 492, height: 300 };
const maxAdded = 24;
const ticks = [-2, 0, 2];
const scaleX = (x: number) => plot.left + (x + 3) * plot.width / 6;
const scaleY = (y: number) => plot.top + (3 - y) * plot.height / 6;

// Draw one horizontal run per contiguous region in each row of predicted cells.
function regionPath(grid: number[], columns: number, rows: number) {
  const segments: string[] = [];
  for (let row = 0; row < rows; row++) {
    let column = 0;
    while (column < columns) {
      if (grid[row * columns + column] !== 1) {
        column++;
        continue;
      }
      const start = column;
      while (column < columns && grid[row * columns + column] === 1) column++;
      segments.push(`M${start} ${row}H${column}v1H${start}Z`);
    }
  }
  return segments.join('');
}

function PointMark({ point, holdout = false, missed = false }: { point: BoundaryPoint; holdout?: boolean; missed?: boolean }) {
  const fill = point.label === 0 ? 'var(--class-zero)' : 'var(--class-one)';
  const paint = holdout ? 'var(--plot-surface)' : fill;
  return (
    <g transform={`translate(${scaleX(point.x).toFixed(3)} ${scaleY(point.y).toFixed(3)})`}>
      {point.label === 0
        ? <circle r="3.6" fill={paint} stroke={holdout ? fill : 'var(--plot-surface)'} strokeWidth={holdout ? 1.8 : 1} />
        : <path d="M0 -4.8 4.8 0 0 4.8 -4.8 0Z" fill={paint} stroke={holdout ? fill : 'var(--plot-surface)'} strokeWidth={holdout ? 1.8 : 1} />}
      {missed && <path d="M-2 -2 2 2 M2 -2 -2 2" fill="none" stroke="currentColor" strokeWidth="1.4" />}
    </g>
  );
}

export function ClassifierBoundaryPlayground({ algorithm = 'svc' }: { algorithm?: ClassifierId }) {
  const id = useId();
  const [model, setModel] = useState<ClassifierId>(algorithm);
  const [dataset, setDataset] = useState<BoundaryDataset>(algorithm === 'lda' || algorithm === 'qda' ? 'blobs' : 'moons');
  const [options, setOptions] = useState<BoundaryOptions>(defaultBoundaryOptions);
  const [activeLabel, setActiveLabel] = useState(0);
  const [added, setAdded] = useState<BoundaryPoint[]>([]);

  const sample = useMemo(() => makeBoundaryDataset(dataset), [dataset]);
  const train = useMemo(() => [...sample.train, ...added], [sample, added]);
  const fit = useMemo(() => {
    try {
      const result = fitBoundary(model, options, train, sample.holdout);
      return { result, path: regionPath(result.grid, result.columns, result.rows) };
    } catch (error) {
      return { error: error instanceof Error ? error.message : 'This model could not fit the selected data.' };
    }
  }, [model, options, train, sample]);

  function addPoint(x: number, y: number) {
    if (!(x >= -3 && x <= 3 && y >= -3 && y <= 3)) return;
    setAdded(points => points.length < maxAdded ? [...points, { x, y, label: activeLabel }] : points);
  }

  function addFromPlot(event: MouseEvent<SVGRectElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (bounds.width && bounds.height) {
      addPoint(-3 + 6 * (event.clientX - bounds.left) / bounds.width, 3 - 6 * (event.clientY - bounds.top) / bounds.height);
    }
  }

  function addFromForm(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    addPoint(Number(data.get('x')), Number(data.get('y')));
  }

  return (
    <section className={styles.root} aria-label="Interactive classifier decision boundary">
      <div className={styles.topControls}>
        <label className={styles.control}>
          <span>Classifier</span>
          <select value={model} onChange={event => setModel(event.target.value as ClassifierId)}>
            {Object.entries(classifierNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
          </select>
        </label>
        <label className={styles.control}>
          <span>Dataset</span>
          <select value={dataset} onChange={event => { setDataset(event.target.value as BoundaryDataset); setAdded([]); }}>
            <option value="blobs">Overlapping blobs</option>
            <option value="moons">Two moons</option>
            <option value="xor">XOR quadrants</option>
          </select>
        </label>
      </div>

      <div className={styles.tuning}>
        {model === 'svc' && (
          <label className={styles.control}>
            <span>Kernel</span>
            <select value={options.kernel} onChange={event => setOptions({ ...options, kernel: event.target.value as BoundaryOptions['kernel'] })}>
              <option value="linear">Linear</option><option value="rbf">RBF</option>
              <option value="poly">Polynomial</option><option value="sigmoid">Sigmoid</option>
            </select>
          </label>
        )}
        {model === 'voting' && (
          <label className={styles.control}>
            <span>Voting rule</span>
            <select value={options.voting} onChange={event => setOptions({ ...options, voting: event.target.value as BoundaryOptions['voting'] })}>
              <option value="hard">Hard vote</option><option value="soft">Soft vote</option>
            </select>
          </label>
        )}
        {modelControls[model].filter(key => key !== 'gamma' || options.kernel !== 'linear').map(key => {
          const control = controls[key];
          let label = control.label;
          if (key === 'regularization' && model === 'lda') label = 'Covariance shrinkage';
          if (key === 'depth' && (model === 'voting' || model === 'stacking')) label = 'Extra Trees depth';
          if (key === 'estimators' && model !== 'extraTrees' && model !== 'bagging') label = 'Boosting rounds';
          return (
            <div className={styles.control} key={key}>
              <div className={styles.rangeHeading}><label htmlFor={id + key}>{label}</label><output htmlFor={id + key}>{options[key]}</output></div>
              <input id={id + key} type="range" min={control.min} max={control.max} step={control.step}
                value={options[key]} onChange={event => setOptions({ ...options, [key]: Number(event.target.value) })} />
            </div>
          );
        })}
      </div>
      <p className={styles.hint}>{modelHints[model]}</p>

      <div className={styles.plotCard}>
        <div className={styles.metrics}>
          <span>Training accuracy <strong>{fit.result ? Math.round(fit.result.trainAccuracy * 100) + '%' : '—'}</strong> <small>({train.length} points)</small></span>
          <span>Holdout accuracy <strong>{fit.result ? Math.round(fit.result.holdoutAccuracy * 100) + '%' : '—'}</strong> <small>({sample.holdout.length} points)</small></span>
        </div>
        <svg className={styles.plot} viewBox="0 0 552 354" role="img" aria-labelledby={id + 'title'} aria-describedby={id + 'legend'}>
          <title id={id + 'title'}>{`${classifierNames[model]} decision regions for ${dataset}`}</title>
          <defs><clipPath id={id + 'clip'}><rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} /></clipPath></defs>
          <g clipPath={`url(#${id}clip)`}>
            {fit.result && <>
              <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} className={styles.zeroRegion} />
              <path d={fit.path} transform={`translate(${plot.left} ${plot.top}) scale(${plot.width / fit.result.columns} ${plot.height / fit.result.rows})`} className={styles.oneRegion} shapeRendering="crispEdges" />
            </>}
            {ticks.map(tick => <g key={tick} className={styles.gridLine}>
              <line x1={scaleX(tick)} x2={scaleX(tick)} y1={plot.top} y2={plot.top + plot.height} />
              <line x1={plot.left} x2={plot.left + plot.width} y1={scaleY(tick)} y2={scaleY(tick)} />
            </g>)}
            {train.map((point, index) => <PointMark point={point} key={index} />)}
            {sample.holdout.map((point, index) => <PointMark point={point} holdout
              missed={Boolean(fit.result && fit.result.holdoutPredictions[index] !== point.label)} key={index} />)}
          </g>
          <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} className={styles.hitArea}
            onClick={addFromPlot} style={{ cursor: added.length < maxAdded ? 'crosshair' : 'default' }} />
          <g className={styles.axis}>
            {ticks.map(tick => <g key={tick}>
              <text x={scaleX(tick)} y={plot.top + plot.height + 15} textAnchor="middle">{tick}</text>
              <text x={plot.left - 7} y={scaleY(tick) + 4} textAnchor="end">{tick}</text>
            </g>)}
            <text x={plot.left + plot.width / 2} y="346" textAnchor="middle">Feature 1</text>
            <text transform="translate(11 162) rotate(-90)" textAnchor="middle">Feature 2</text>
          </g>
        </svg>
        {fit.error && <p role="alert" className={styles.error}>{fit.error}</p>}
        <p className={styles.legend} id={id + 'legend'}>
          <span><i className={styles.circle} aria-hidden="true" /> Class 0</span>
          <span><i className={styles.diamond} aria-hidden="true" /> Class 1</span>
          <span>Filled = training · Hollow = held out · × = missed</span>
        </p>
      </div>

      <fieldset className={styles.pointTools}>
        <legend>Add a training point</legend>
        <p className={styles.hint}>Choose a class and click the map, or enter coordinates. The holdout points stay fixed.</p>
        <div className={styles.actions}>
          {[0, 1].map(label => <button key={label} type="button" aria-pressed={activeLabel === label} onClick={() => setActiveLabel(label)}>
            <i className={label === 0 ? styles.circle : styles.diamond} aria-hidden="true" />Class {label}
          </button>)}
          <button type="button" disabled={!added.length} onClick={() => setAdded(points => points.slice(0, -1))}>Undo last point</button>
          <span className={styles.count} role="status">{added.length === maxAdded ? '24-point limit reached' : `${added.length} added`}</span>
        </div>
        <details className={styles.coordinates}>
          <summary>Enter coordinates</summary>
          <form onSubmit={addFromForm}>
            <label>Feature 1<input type="number" name="x" min="-3" max="3" step="any" defaultValue="0" required /></label>
            <label>Feature 2<input type="number" name="y" min="-3" max="3" step="any" defaultValue="0" required /></label>
            <button type="submit" disabled={added.length >= maxAdded}>Add point</button>
          </form>
        </details>
      </fieldset>
    </section>
  );
}
