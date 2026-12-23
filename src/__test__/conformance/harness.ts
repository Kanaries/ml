/**
 * Generic conformance checks that every estimator in the library must pass.
 *
 * Each module owns a `__test__/conformance.test.ts` that calls
 * `runEstimatorConformance` with one spec per estimator. The harness verifies
 * the BaseEstimator contract: registration, getParams/setParams, clone,
 * deterministic refit, and serialize → revive → identical-behavior parity.
 */
import { InvalidInputError, InvalidParameterError, NotFittedError } from '../../base/errors';
import { BaseEstimator, getRegisteredEstimators, loadModel } from '../../base/estimator';
import {
    coefficientImportances,
    hasCoefficientCapability,
    hasFeatureImportanceCapability,
} from '../../base/capabilities';
import {
    Dataset,
    binaryDataset,
    binaryFeaturesDataset,
    blobsDataset,
    countsDataset,
    multiclassDataset,
    regressionDataset,
    positiveRegressionDataset,
} from './datasets';

export type EstimatorKind =
    /** fit(X, y) + predict(X) */
    | 'classifier'
    | 'regressor'
    /** fitPredict(X) */
    | 'cluster'
    /** fit(X[, y]) + transform(X) */
    | 'transformer'
    /** fitTransform(X) only (no out-of-sample transform) */
    | 'embedding'
    /** fit(X) + predict(X) */
    | 'outlier'
    /** fit(X) + mahalanobis(X) */
    | 'covariance';

export type DatasetName = 'binary' | 'multiclass' | 'regression' | 'positiveRegression' | 'blobs' | 'counts' | 'binaryFeatures';

export interface EstimatorSpec {
    /** Name used in registerEstimator(); also the describe-block label. */
    name: string;
    /** A fully-seeded, small-config instance. Must be deterministic. */
    create: () => BaseEstimator;
    kind: EstimatorKind;
    /** Which dataset to fit on; defaults per kind. */
    dataset?: DatasetName;
    /**
     * Set when refitting a clone cannot reproduce identical output (estimator
     * has irreducible randomness). The serialization parity check still runs.
     */
    nonDeterministic?: boolean;
    /** Input policy given to registerEstimator(); `any` accepts almost everything. */
    input?: 'missing' | 'any';
    /** Works without fit(), like Normalizer or the prior of a Gaussian process. */
    stateless?: boolean;
    /** Methods that exist but are refused with these parameters. */
    unavailable?: string[];
    /** predict() and predictProba() come from separate models, as in SVC. */
    probabilitiesMayDisagree?: boolean;
}

const DATASETS: Record<DatasetName, () => Dataset> = {
    binary: binaryDataset,
    multiclass: multiclassDataset,
    regression: regressionDataset,
    positiveRegression: positiveRegressionDataset,
    blobs: blobsDataset,
    counts: countsDataset,
    binaryFeatures: binaryFeaturesDataset,
};

const DEFAULT_DATASET: Record<EstimatorKind, DatasetName> = {
    classifier: 'multiclass',
    regressor: 'regression',
    cluster: 'blobs',
    transformer: 'blobs',
    embedding: 'blobs',
    outlier: 'blobs',
    covariance: 'blobs',
};

interface FittableEstimator extends BaseEstimator {
    fit?(X: number[][], y?: number[]): void;
    predict?(X: number[][]): number[];
    transform?(X: number[][]): number[][];
    fitTransform?(X: number[][], y?: number[]): number[][];
    fitPredict?(X: number[][]): number[];
    mahalanobis?(X: number[][]): number[];
}

/** Fit the estimator on the dataset and return its primary output. */
function fitAndRun(est: BaseEstimator, kind: EstimatorKind, data: Dataset): unknown {
    const e = est as FittableEstimator;
    switch (kind) {
        case 'classifier':
        case 'regressor':
            e.fit!(data.X, data.y);
            return e.predict!(data.X);
        case 'cluster':
            return e.fitPredict!(data.X);
        case 'transformer':
            e.fit!(data.X, data.y);
            return e.transform!(data.X);
        case 'embedding':
            return e.fitTransform!(data.X, data.y);
        case 'outlier':
            e.fit!(data.X);
            return e.predict!(data.X);
        case 'covariance':
            e.fit!(data.X);
            return e.mahalanobis!(data.X);
    }
}

/** Re-run the estimator's inference path without refitting (where possible). */
function runFitted(est: BaseEstimator, kind: EstimatorKind, data: Dataset): unknown {
    const e = est as FittableEstimator;
    switch (kind) {
        case 'classifier':
        case 'regressor':
        case 'outlier':
            return e.predict!(data.X);
        case 'covariance':
            return e.mahalanobis!(data.X);
        case 'transformer':
            return e.transform!(data.X);
        case 'cluster':
        case 'embedding':
            return null; // no out-of-sample inference path
    }
}

type Method = (...args: unknown[]) => unknown;
const methodOf = (est: BaseEstimator, name: string): Method | undefined => {
    const method = (est as unknown as Record<string, Method | undefined>)[name];
    return typeof method === 'function' ? method.bind(est) : undefined;
};

/** The shared contract on parameters, input and output of docs/estimator-contract.md. */
function checkContract(spec: EstimatorSpec, data: Dataset): void {
    const supervised = spec.kind === 'classifier' || spec.kind === 'regressor';
    const fitMethod = spec.kind === 'embedding' ? 'fitTransform' : 'fit';
    const fit = (est: BaseEstimator, X: unknown, y: unknown = data.y, ...rest: unknown[]) =>
        spec.kind === 'cluster' ? methodOf(est, 'fit')!(X, ...rest) : methodOf(est, fitMethod)!(X, y, ...rest);

    it('rejects unknown constructor parameters', () => {
        const Ctor = spec.create().constructor as new (props: object) => BaseEstimator;
        expect(() => new Ctor({ ...spec.create().getParams(), definitelyNotAParam: 1 })).toThrow(InvalidParameterError);
    });

    it('reports camelCase parameters and accepts their snake_case names', () => {
        const params = spec.create().getParams();
        for (const [name, value] of Object.entries(params)) {
            expect(name).not.toMatch(/_/);
            const alias = name.replace(/[A-Z]/g, letter => `_${letter.toLowerCase()}`);
            // capital abbreviations such as C, SVMType or L1 have no such alias
            if (/^[a-z]+(?:[A-Z][a-z]+)+$/.test(name)) expect(spec.create().setParams({ [alias]: value }).getParams()).toEqual(params);
        }
    });

    it('rejects bad training input with a named error', () => {
        const withCell = (value: unknown) => data.X.map((row, i) => (i === 1 ? [value, ...row.slice(1)] : row));
        const badInputs = spec.input === 'any' ? (spec.stateless ? [] : [[]]) : [
            [], [[]], data.X[0], withCell(Infinity), withCell('1'), [data.X[0].slice(1), ...data.X.slice(1)],
            ...(spec.input === 'missing' ? [] : [withCell(NaN)]),
        ];
        for (const X of badInputs) {
            expect(() => fit(spec.create(), X)).toThrow(InvalidInputError);
        }
        if (!supervised) return;
        for (const y of [undefined, [], data.y.slice(1), [NaN, ...data.y.slice(1)]]) {
            const est = spec.create();
            expect(() => methodOf(est, 'fit')!(data.X, y)).toThrow(InvalidInputError);
        }
    });

    it('rejects prediction before fit and with another number of features', () => {
        const fitted = spec.create();
        fitAndRun(fitted, spec.kind, data);
        for (const name of ['predict', 'predictProba', 'decisionFunction', 'scoreSamples', 'transform', 'mahalanobis']) {
            if (!methodOf(fitted, name) || spec.unavailable?.includes(name)) continue;
            const wrong = data.X.map(row => [...row, 0]);
            if (spec.input !== 'any') {
                expect(() => methodOf(fitted, name)!(wrong)).toThrow(InvalidInputError);
                expect(() => methodOf(fitted, name)!([])).toThrow(InvalidInputError);
            }
            if (!spec.stateless) expect(() => methodOf(spec.create(), name)!(data.X)).toThrow(NotFittedError);
        }
    });

    it('uses sampleWeight or refuses it', () => {
        if (spec.kind === 'embedding' || spec.kind === 'transformer') return;
        const weights = data.X.map((_, i) => 1 + (i % 3));
        try {
            fit(spec.create(), data.X, data.y, weights);
        } catch (error) {
            expect((error as Error).message).toMatch(/does not support sampleWeight/);
            return;
        }
        for (const bad of [weights.slice(1), [-1, ...weights.slice(1)], weights.map(() => 0)]) {
            expect(() => fit(spec.create(), data.X, data.y, bad)).toThrow(InvalidInputError);
        }
    });

    if (spec.kind === 'classifier') it('returns probabilities that agree with predict', () => {
        const est = spec.create();
        const labels = fitAndRun(est, spec.kind, data) as number[];
        const predictProba = methodOf(est, 'predictProba');
        if (!predictProba || spec.unavailable?.includes('predictProba')) return;
        const classes = Array.from(new Set(data.y)).sort((a, b) => a - b);
        (predictProba(data.X) as number[][]).forEach((row, i) => {
            expect(row).toHaveLength(classes.length);
            expect(row.every(p => p >= 0 && p <= 1 + 1e-12)).toBe(true);
            expect(row.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 9);
            if (!spec.probabilitiesMayDisagree) expect(row[classes.indexOf(labels[i])]).toBeCloseTo(Math.max(...row), 9);
        });
    });

    if (spec.kind === 'cluster') it('has fit() and labels, equal to fitPredict()', () => {
        const est = spec.create();
        fit(est, data.X);
        const labels = (est as unknown as { labels: number[] }).labels;
        expect(labels).toHaveLength(data.X.length);
        if (!spec.nonDeterministic) expect(methodOf(spec.create(), 'fitPredict')!(data.X)).toEqual(labels);
    });

    if (spec.kind === 'outlier') it('labels outliers -1 and inliers 1', () => {
        const labels = fitAndRun(spec.create(), spec.kind, data) as number[];
        expect(labels.every(label => label === 1 || label === -1)).toBe(true);
    });
}

export function runEstimatorConformance(specs: EstimatorSpec[]): void {
    for (const spec of specs) {
        const data = DATASETS[spec.dataset ?? DEFAULT_DATASET[spec.kind]]();
        describe(`${spec.name} conformance`, () => {
            checkContract(spec, data);

            it('is registered under its declared name', () => {
                const est = spec.create();
                expect(getRegisteredEstimators().get(spec.name)).toBe(est.constructor);
            });

            it('getParams/setParams round-trips and validates keys', () => {
                const est = spec.create();
                const params = est.getParams();
                est.setParams(params);
                expect(est.getParams()).toEqual(params);
                expect(() => est.setParams({ __definitely_not_a_param__: 1 })).toThrow(/Invalid parameter/);
            });

            it('clone copies params onto a fresh instance', () => {
                const est = spec.create();
                const copy = est.clone();
                expect(copy).not.toBe(est);
                expect(copy.constructor).toBe(est.constructor);
                expect(copy.getParams()).toEqual(est.getParams());
            });

            it('fits and produces output on its reference dataset', () => {
                const est = spec.create();
                const out = fitAndRun(est, spec.kind, data);
                expect(out).toBeTruthy();
                expect((out as unknown[]).length).toBe(data.X.length);
            });

            it('validates every optional capability declared by the estimator', () => {
                const est = spec.create();
                fitAndRun(est, spec.kind, data);
                const nFeatures = data.X[0].length;
                if (hasCoefficientCapability(est)) {
                    const importance = coefficientImportances(est.coef);
                    expect(importance).toHaveLength(nFeatures);
                    expect(importance.every(Number.isFinite)).toBe(true);
                }
                if (hasFeatureImportanceCapability(est)) {
                    const importance = est.featureImportances;
                    expect(importance).toHaveLength(nFeatures);
                    expect(importance.every(value => Number.isFinite(value) && value >= 0)).toBe(true);
                    const total = importance.reduce((sum, value) => sum + value, 0);
                    expect(total === 0 || Math.abs(total - 1) < 1e-9).toBe(true);
                }
            });

            (spec.nonDeterministic ? it.skip : it)('refitting a clone reproduces identical output', () => {
                const est = spec.create();
                const out1 = fitAndRun(est, spec.kind, data);
                const out2 = fitAndRun(est.clone(), spec.kind, data);
                expect(out2).toEqual(out1);
            });

            it('survives serialize → JSON text → revive with identical state and behavior', () => {
                const est = spec.create();
                const out1 = fitAndRun(est, spec.kind, data);
                const revived = loadModel(JSON.stringify(est));
                expect(revived.constructor).toBe(est.constructor);
                expect(revived.getParams()).toEqual(est.getParams());
                // state parity: re-serializing the revived model must be identical
                expect(JSON.parse(JSON.stringify(revived))).toEqual(JSON.parse(JSON.stringify(est)));
                // behavior parity where an out-of-sample inference path exists
                const replay = runFitted(revived, spec.kind, data);
                if (replay !== null) {
                    expect(replay).toEqual(out1);
                }
            });

            (spec.nonDeterministic ? it.skip : it)('a revived model refits identically to the original and stays serializable', () => {
                const est = spec.create();
                fitAndRun(est, spec.kind, data);
                const revived = loadModel(JSON.stringify(est));
                const out1 = fitAndRun(est, spec.kind, data);
                const out2 = fitAndRun(revived, spec.kind, data);
                expect(out2).toEqual(out1);
                // refit must not have turned hidden fields into enumerable
                // (unserializable) state
                expect(() => JSON.stringify(revived)).not.toThrow();
            });

            it('setParams after fit resets to a working unfitted estimator', () => {
                const est = spec.create();
                fitAndRun(est, spec.kind, data);
                est.setParams({});
                const out = fitAndRun(est, spec.kind, data);
                expect((out as unknown[]).length).toBe(data.X.length);
            });
        });
    }
}
