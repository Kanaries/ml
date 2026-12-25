'use client';

import { useId, useMemo, useState, type FormEvent, type MouseEvent } from 'react';
import { useEngine } from '../demo/useEngine';
import {
  choices, classifierGroups, classifierNames, boundaryDatasetNames, defaultBoundaryOptions, initialDatasets, largestUsableNu, makeBoundaryDataset,
  MAX_ADDED, modelChoices, modelControls, NO_LABEL, numericRanges,
  type BoundaryDataset, type BoundaryInput, type BoundaryOptions, type BoundaryOutput, type BoundaryPoint,
  type ChoiceOption, type ClassifierId, type NumericOption,
} from './classifierBoundaryShared';
import styles from './classifierBoundary.module.css';

const numericLabels: Record<NumericOption, string> = {
  c: 'Margin penalty (C)',
  gamma: 'Kernel coefficient (γ)',
  nu: 'Margin error limit (ν)',
  linearCPower: 'Loss weight (C)',
  alphaPower: 'Penalty (α)',
  regularization: 'Covariance regularization',
  prior: 'Prior of class 1',
  varSmoothing: 'Variance smoothing',
  neighbors: 'Neighbors (k)',
  radius: 'Radius',
  lengthScale: 'Length scale',
  signalVariance: 'Signal variance',
  hiddenUnits: 'Hidden units',
  epochs: 'Epoch limit',
  estimators: 'Number of trees',
  depth: 'Maximum tree depth',
  learningRate: 'Learning rate',
  folds: 'Cross-validation folds',
};

function numericLabel(key: NumericOption, model: ClassifierId) {
  if (key === 'regularization' && model === 'lda') return 'Covariance shrinkage';
  if (key === 'depth' && (model === 'voting' || model === 'stacking')) return 'Extra Trees depth';
  if (key === 'estimators' && model !== 'extraTrees' && model !== 'bagging') return 'Boosting rounds';
  return numericLabels[key];
}

function formatOption(key: NumericOption, value: number) {
  return key === 'linearCPower' || key === 'alphaPower' ? String(Number((10 ** value).toPrecision(2))) : String(value);
}

const modelHints: Record<ClassifierId, string> = {
  lda: 'LDA fits a single linear boundary. Shrink the shared covariance to see how the line rotates on overlapping blobs.',
  qda: 'QDA fits a covariance for each class. On the blobs, increase regularization to see how the two estimated shapes become more alike.',
  ridge: 'Ridge Classifier fits a penalized least-squares line to the labels. Raise the penalty and the line turns toward the one that Nearest Centroid draws, which ignores how the clouds are stretched.',
  svc: 'Switch between a linear and an RBF kernel on the moons to see how a margin can follow a curve. The circled points are the support vectors, the only ones that define the boundary.',
  nuSvc: 'ν is a lower limit on the share of support vectors, circled here, and an upper limit on the share of points that violate the margin. With the RBF kernel, raise it and count the circles. The slider stops below the largest ν that the class sizes allow.',
  linearSvc: 'Only the circled points add loss: they lie inside the margin or on the wrong side. Keep C at 1 and add two or three class 1 points in the lower right corner. They get no circle and the line hardly moves. Then switch to Ridge Classifier, whose line the same points do pull.',
  knn: 'Each cell takes the vote of its k nearest training points, however far away they are. Raise k until the vote reaches across to the other moon.',
  radiusNeighbors: 'Each cell takes the vote of all training points within the radius. Blank cells have none, so the model returns its outlierLabel instead of a class. Held-out points without a label count as errors.',
  nearestCentroid: 'The model keeps one center per class, marked with a plus, and the boundary lies halfway between them. It ignores how the clouds are stretched. Switch to LDA, which takes that into account.',
  gaussianNB: 'Gaussian Naive Bayes treats the features as independent within a class, so it cannot see that the blobs are tilted. Switch to QDA, which can. In hatched cells the more likely class has a probability below 75%.',
  gaussianProcess: 'In hatched cells the more likely class has a probability below 75%. Far from the training points both classes approach equal odds. Shorten the length scale to see the certain area shrink, then compare with MLP Classifier.',
  mlp: 'One hidden unit can only draw a straight line. Add units to let the boundary bend, or choose the identity activation to take the bends away. In hatched cells the more likely class has a probability below 75%.',
  bagging: 'Each tree learns from a bootstrap sample. Increase the tree count to see which decisions survive the vote.',
  extraTrees: 'Extra Trees varies the candidate splits at random. Try a shallow forest and then increase its depth on XOR.',
  adaBoost: 'Each new stump gives more weight to missed training points. Try adding a contrary label and varying the number of rounds.',
  gradientBoosting: 'Each tree adjusts the scores from earlier rounds. Compare a few deep trees with many shallow ones.',
  xgboost: 'Each round grows a tree using gradients and curvature. Lower the learning rate to give each tree less influence.',
  histGradientBoosting: 'This model groups feature values into bins before splitting. Vary depth and rounds to see how finely it divides the plane.',
  voting: 'Gaussian Naive Bayes, LDA, and Extra Trees cast class votes in hard mode. Soft voting averages their probabilities.',
  stacking: 'Logistic regression learns from the out-of-fold probabilities of Gaussian Naive Bayes, LDA, and Extra Trees. Change the fold count to refit the stack.',
  dummy: 'This baseline never looks at the features, so moving a point would change nothing. With two classes of equal size it is right about half the time. On the blobs, one added class 1 point breaks the tie and changes the most frequent class for the whole map.',
};

const plot = { left: 44, top: 12, width: 492, height: 300 };
const ticks = [-2, 0, 2];
const scaleX = (x: number) => plot.left + (x + 3) * plot.width / 6;
const scaleY = (y: number) => plot.top + (3 - y) * plot.height / 6;

// Draw one horizontal run per contiguous region in each row of predicted cells.
function regionPath(cells: boolean[], columns: number, rows: number) {
  const segments: string[] = [];
  for (let row = 0; row < rows; row++) {
    let column = 0;
    while (column < columns) {
      if (!cells[row * columns + column]) {
        column++;
        continue;
      }
      const start = column;
      while (column < columns && cells[row * columns + column]) column++;
      segments.push(`M${start} ${row}H${column}v1H${start}Z`);
    }
  }
  return segments.join('');
}

/** The place in the region of a class where its name is farthest from the points, or null where it would cover some. */
function labelSpot(grid: number[], label: number, columns: number, rows: number, points: BoundaryPoint[]) {
  let best = { clearance: 4, x: 0, y: 0 };
  for (let row = 1; row < rows - 1; row++) {
    for (let column = 2; column < columns - 2; column++) {
      // The text covers about five by three cells.
      const covered = [-1, 0, 1].flatMap(dy => grid.slice((row + dy) * columns + column - 2, (row + dy) * columns + column + 3));
      if (covered.some(value => value !== label)) continue;
      const x = plot.left + (column + 0.5) * plot.width / columns;
      const y = plot.top + (row + 0.5) * plot.height / rows;
      const clearance = Math.min(...points.map(point => Math.max(Math.abs(scaleX(point.x) - x) - 30, Math.abs(scaleY(point.y) - y) - 10)));
      if (clearance > best.clearance) best = { clearance, x, y };
    }
  }
  return best.clearance > 4 ? { label, x: best.x, y: best.y } : null;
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

function CenterMark({ x, y, label }: BoundaryPoint) {
  const fill = label === 0 ? 'var(--class-zero)' : 'var(--class-one)';
  return (
    <g transform={`translate(${scaleX(x).toFixed(3)} ${scaleY(y).toFixed(3)})`} strokeWidth="2">
      {label === 0 ? <circle r="9" fill={fill} stroke="var(--plot-surface)" /> : <path d="M0 -12 12 0 0 12 -12 0Z" fill={fill} stroke="var(--plot-surface)" />}
      <path d="M-4.5 0H4.5M0 -4.5V4.5" fill="none" stroke="var(--plot-surface)" />
    </g>
  );
}

export function ClassifierBoundaryPlayground({ algorithm = 'svc' }: { algorithm?: ClassifierId }) {
  const id = useId();
  const [model, setModel] = useState<ClassifierId>(algorithm);
  const [dataset, setDataset] = useState<BoundaryDataset>(initialDatasets[algorithm]);
  const [options, setOptions] = useState<BoundaryOptions>(defaultBoundaryOptions);
  const [activeLabel, setActiveLabel] = useState(0);
  const [added, setAdded] = useState<BoundaryPoint[]>([]);

  const sample = useMemo(() => makeBoundaryDataset(dataset), [dataset]);
  const train = useMemo(() => [...sample.train, ...added], [sample, added]);
  const largestNu = largestUsableNu(train);
  const input = useMemo<BoundaryInput>(() => ({
    model, dataset, train, holdout: sample.holdout, options: { ...options, nu: Math.min(options.nu, largestNu) },
  }), [model, dataset, train, sample, options, largestNu]);
  const { output, error, pending } = useEngine<BoundaryInput, BoundaryOutput>('boundary', input);
  const fit = error === null ? output : null;
  // An older result stays on screen while a new one is computed, but its marks belong to the sample it was fitted on.
  const marks = fit?.dataset === dataset ? fit : null;
  const paths = useMemo(() => {
    if (!output) return null;
    const { grid, uncertain, columns, rows } = output;
    return {
      one: regionPath(grid.map(label => label === 1), columns, rows),
      unlabeled: regionPath(grid.map(label => label === NO_LABEL), columns, rows),
      uncertain: uncertain ? regionPath(uncertain, columns, rows) : '',
    };
  }, [output]);
  const regionLabels = useMemo(() => output && [0, 1].map(label => (
    labelSpot(output.grid, label, output.columns, output.rows, [...train, ...sample.holdout])
  )), [output, train, sample]);
  const cells = output ? `translate(${plot.left} ${plot.top}) scale(${plot.width / output.columns} ${plot.height / output.rows})` : undefined;
  const choice = modelChoices[model];
  const missing = error === null ? '…' : 'n/a';

  function setOption(key: keyof BoundaryOptions, value: string | number) {
    setOptions(current => ({ ...current, [key]: value }));
  }

  function addPoint(x: number, y: number) {
    if (!(x >= -3 && x <= 3 && y >= -3 && y <= 3)) return;
    setAdded(points => points.length < MAX_ADDED ? [...points, { x, y, label: activeLabel }] : points);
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
            {classifierGroups.map(([group, names]) => (
              <optgroup label={group} key={group}>
                {Object.entries(names).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
              </optgroup>
            ))}
          </select>
        </label>
        <label className={styles.control}>
          <span>Dataset</span>
          <select value={dataset} onChange={event => { setDataset(event.target.value as BoundaryDataset); setAdded([]); }}>
            {Object.entries(boundaryDatasetNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
          </select>
        </label>
      </div>

      <div className={styles.tuning}>
        {choice && (
          <label className={styles.control}>
            <span>{choices[choice].label}</span>
            <select value={options[choice]} onChange={event => setOption(choice, event.target.value)}>
              {Object.entries(choices[choice as ChoiceOption].values).map(([value, name]) => <option value={value} key={value}>{name}</option>)}
            </select>
          </label>
        )}
        {modelControls[model].filter(key => key !== 'gamma' || options.kernel !== 'linear').map(key => {
          const { min, max, step } = numericRanges[key];
          const value = input.options[key];
          return (
            <div className={styles.control} key={key}>
              <div className={styles.rangeHeading}>
                <label htmlFor={id + key}>{numericLabel(key, model)}</label>
                <output htmlFor={id + key}>{formatOption(key, value)}</output>
              </div>
              <input id={id + key} type="range" min={min} max={key === 'nu' ? largestNu : max} step={step}
                value={value} aria-valuetext={formatOption(key, value)} onChange={event => setOption(key, Number(event.target.value))} />
            </div>
          );
        })}
      </div>
      <p className={styles.hint}>{modelHints[model]}</p>

      <div className={styles.plotCard} data-pending={pending || undefined} aria-busy={pending || undefined}>
        <div className={styles.metrics} aria-live="polite">
          <span>Training accuracy <strong>{fit ? Math.round(fit.trainAccuracy * 100) + '%' : missing}</strong> <small>({train.length} points)</small></span>
          <span>Holdout accuracy <strong>{fit ? Math.round(fit.holdoutAccuracy * 100) + '%' : missing}</strong> <small>({sample.holdout.length} points)</small></span>
          {fit?.details.map(({ label, value }) => <span key={label}>{label} <strong>{value}</strong></span>)}
        </div>
        <svg className={styles.plot} viewBox="0 0 552 354" role="img" aria-labelledby={id + 'title'} aria-describedby={id + 'legend'}>
          <title id={id + 'title'}>{`${classifierNames[model]} decision regions for ${boundaryDatasetNames[dataset].toLowerCase()}`}</title>
          <defs>
            <clipPath id={id + 'clip'}><rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} /></clipPath>
            <clipPath id={id + 'uncertain'}><path d={paths?.uncertain} transform={cells} /></clipPath>
            <pattern id={id + 'hatch'} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line y2="7" className={styles.hatchLine} />
            </pattern>
          </defs>
          <g clipPath={`url(#${id}clip)`}>
            {fit && paths && <>
              <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} className={styles.zeroRegion} />
              <path d={paths.one} transform={cells} className={styles.oneRegion} shapeRendering="crispEdges" />
              <path d={paths.unlabeled} transform={cells} className={styles.noRegion} shapeRendering="crispEdges" />
              {fit.uncertain && <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height}
                fill={`url(#${id}hatch)`} clipPath={`url(#${id}uncertain)`} />}
            </>}
            {ticks.map(tick => <g key={tick} className={styles.gridLine}>
              <line x1={scaleX(tick)} x2={scaleX(tick)} y1={plot.top} y2={plot.top + plot.height} />
              <line x1={plot.left} x2={plot.left + plot.width} y1={scaleY(tick)} y2={scaleY(tick)} />
            </g>)}
            {fit && regionLabels?.map(spot => spot && (
              <text x={spot.x} y={spot.y} dy="0.35em" textAnchor="middle" className={styles.regionLabel} key={spot.label}>Class {spot.label}</text>
            ))}
            {train.map((point, index) => <PointMark point={point} key={index} />)}
            {marks?.ringed?.points.map((point, index) => (
              <circle cx={scaleX(point.x)} cy={scaleY(point.y)} r="7" className={styles.supportRing} key={index} />
            ))}
            {sample.holdout.map((point, index) => <PointMark point={point} holdout
              missed={marks !== null && marks.holdoutPredictions[index] !== point.label} key={index} />)}
            {marks?.centers?.map(center => <CenterMark {...center} key={center.label} />)}
          </g>
          <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} className={styles.hitArea}
            onClick={addFromPlot} style={{ cursor: added.length < MAX_ADDED ? 'crosshair' : 'default' }} />
          <g className={styles.axis}>
            {ticks.map(tick => <g key={tick}>
              <text x={scaleX(tick)} y={plot.top + plot.height + 15} textAnchor="middle">{tick}</text>
              <text x={plot.left - 7} y={scaleY(tick) + 4} textAnchor="end">{tick}</text>
            </g>)}
            <text x={plot.left + plot.width / 2} y="346" textAnchor="middle">Feature 1</text>
            <text transform="translate(11 162) rotate(-90)" textAnchor="middle">Feature 2</text>
          </g>
        </svg>
        {(error ?? fit?.notice) && <p role="alert" className={styles.error}>{error ?? fit?.notice}</p>}
        <p className={styles.legend} id={id + 'legend'}>
          <span><i className={styles.circle} aria-hidden="true" /> Class 0</span>
          <span><i className={styles.diamond} aria-hidden="true" /> Class 1</span>
          <span>Filled = training · Hollow = held out · × = missed</span>
          {fit?.ringed && <span><i className={styles.ring} aria-hidden="true" /> {fit.ringed.name}</span>}
          {fit?.centers && <span><b aria-hidden="true">+</b> Class center</span>}
          {fit?.uncertain && <span><i className={styles.hatch} aria-hidden="true" /> Uncertain</span>}
          {model === 'radiusNeighbors' && <span><i className={styles.blank} aria-hidden="true" /> No label</span>}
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
          <span className={styles.count} role="status">{added.length === MAX_ADDED ? `${MAX_ADDED}-point limit reached` : `${added.length} added`}</span>
        </div>
        <details className={styles.coordinates}>
          <summary>Enter coordinates</summary>
          <form onSubmit={addFromForm}>
            <label>Feature 1<input type="number" name="x" min="-3" max="3" step="any" defaultValue="0" required /></label>
            <label>Feature 2<input type="number" name="y" min="-3" max="3" step="any" defaultValue="0" required /></label>
            <button type="submit" disabled={added.length >= MAX_ADDED}>Add point</button>
          </form>
        </details>
      </fieldset>
    </section>
  );
}
