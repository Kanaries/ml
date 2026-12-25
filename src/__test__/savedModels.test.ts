/**
 * Every estimator of 1.2.0, fitted and saved by that release, must load and
 * give the same results. One fixture holds, for each conformance spec of
 * 1.2.0, the saved model and its output on the first 12 rows of its dataset;
 * the other, written by scripts/save-models-1-2-0.mjs, the remaining
 * estimators and some special cases, each with the calls to repeat.
 * Both are frozen records: do not regenerate them with later code.
 */
import fs from 'fs';
import path from 'path';
import { gunzipSync } from 'zlib';
import '../index';
import { GaussianNB } from '../bayes';
import { getRegisteredEstimators, loadModel, registerEstimator, type SerializedModel } from '../base/estimator';
import * as datasets from './conformance/datasets';

const readFixture = (name: string) => JSON.parse(gunzipSync(fs.readFileSync(path.join(__dirname, '../../test_data', name))).toString());
const SAVED: SavedModel[] = readFixture('saved_models_1_2_0.json.gz');
const SAVED_CALLS: SavedCalls[] = readFixture('saved_models_1_2_0_calls.json.gz');

interface SavedCalls {
    name: string;
    model: SerializedModel;
    calls: { method: string; args: unknown[]; result: unknown }[];
}

interface SavedModel {
    name: string;
    dataset: string;
    outputs: Record<string, unknown>;
    model: SerializedModel;
}

const DATASETS: Record<string, () => { X: number[][] }> = {
    binary: datasets.binaryDataset,
    multiclass: datasets.multiclassDataset,
    regression: datasets.regressionDataset,
    positiveRegression: datasets.positiveRegressionDataset,
    blobs: datasets.blobsDataset,
    counts: datasets.countsDataset,
    binaryFeatures: datasets.binaryFeaturesDataset,
};

// the calibration spec of 1.2.0 used a test-only subclass
registerEstimator('test.GaussianNBProba', class GaussianNBProba extends GaussianNB {});

/** Estimators that 1.2.0 did not have. */
const ADDED_SINCE = new Set<string>([]);

/** Outputs that changed on purpose; each one is in the 2.0 migration note. */
const CHANGED: Record<string, Record<string, (saved: any) => unknown>> = {
    IsolationForest: { predict: (labels: number[]) => labels.map(label => (label === 1 ? -1 : 1)) },
};

/**
 * Models that draw their predictions at random, so that the new sequence of a
 * seed changes them. Only the shape and the set of possible values compare.
 */
const REDRAWN = new Set(['DummyClassifier']);

const isRecord = (value: unknown): value is Record<string, unknown> =>
    typeof value === 'object' && value !== null && !Array.isArray(value);

function expectClose(actual: unknown, expected: unknown, path: string): void {
    if (typeof expected === 'number' && typeof actual === 'number') {
        if (Math.abs(actual - expected) > 1e-9 * Math.max(1, Math.abs(expected))) throw new Error(`${path}: ${actual} instead of ${expected}`);
    } else if (Array.isArray(expected) && Array.isArray(actual) && actual.length === expected.length) {
        expected.forEach((value, i) => expectClose(actual[i], value, `${path}[${i}]`));
    } else if (isRecord(expected) && isRecord(actual)) {
        expect(Object.keys(actual)).toEqual(Object.keys(expected));
        for (const key of Object.keys(expected)) expectClose(actual[key], expected[key], `${path}.${key}`);
    } else if (actual !== expected) {
        throw new Error(`${path}: ${JSON.stringify(actual)?.slice(0, 80)} instead of ${JSON.stringify(expected)?.slice(0, 80)}`);
    }
}

describe('models saved by 1.2.0', () => {
    for (const { name, dataset, outputs, model } of SAVED) {
        test(name, () => {
            const X = DATASETS[dataset]().X.slice(0, 12);
            const loaded = loadModel(JSON.stringify(model));
            const resaved = loadModel(JSON.stringify(loaded));
            for (const [method, saved] of Object.entries(outputs)) {
                const expected = CHANGED[name]?.[method]?.(saved) ?? saved;
                for (const [version, revived] of [['loaded', loaded], ['saved again', resaved]] as const) {
                    const call = (revived as unknown as Record<string, (X?: number[][]) => unknown>)[method];
                    expect(typeof call).toBe('function');
                    const result = method.startsWith('get') ? call.call(revived) : call.call(revived, X);
                    if (REDRAWN.has(name)) {
                        const values = (rows: unknown) => Array.from(new Set((rows as unknown[]).map(row => JSON.stringify(row)))).sort();
                        expect(result).toHaveLength((expected as unknown[]).length);
                        expect(values(expected)).toEqual(expect.arrayContaining(values(result)));
                        expectClose(result, call.call(loaded, X), `${name}.${method} (${version}, repeated)`);
                    } else {
                        expectClose(result, expected, `${name}.${method} (${version})`);
                    }
                }
            }
        });
    }

    for (const { name, model, calls } of SAVED_CALLS) {
        test(name, () => {
            const loaded = loadModel(JSON.stringify(model));
            const resaved = loadModel(JSON.stringify(loaded));
            for (const [version, revived] of [['loaded', loaded], ['saved again', resaved]] as const) {
                for (const { method, args, result } of calls) {
                    const actual = (revived as unknown as Record<string, (...args: unknown[]) => unknown>)[method](...args);
                    // through JSON, like the recorded result
                    expectClose(JSON.parse(JSON.stringify(actual)), result, `${name}.${method} (${version})`);
                }
            }
        });
    }

    test('keep their parameters', () => {
        const load = (name: string) => loadModel(SAVED_CALLS.find(saved => saved.name === name)!.model);
        const bagging = load('BaggingClassifier of small trees');
        expect(bagging.getParams().maxDepth).toBe(2);
        expect(bagging.clone().getParams().maxDepth).toBe(2);
        expect(load('BaggingClassifier, two spellings').getParams().maxDepth).toBe(2);
        expect(load('BaggingClassifier, refused parameters').clone().getParams()).toMatchObject({ maxDepth: 1, minSamplesSplit: 2, criterion: 'entropy' });
        expect(load('ExtraTreeClassifier with ties').getParams().maxFeatures).toBe('sqrt');
        expect(load('DecisionTreeClassifier, null parameters').getParams()).toMatchObject({ minSamplesSplit: 2, criterion: 'entropy' });
        expect(load('KNeighborsRegressor, weights null').getParams().weights).toBe('distance');
    });

    test('cover every estimator, with at least one result each', () => {
        const compared = new Set([
            ...SAVED.filter(saved => Object.keys(saved.outputs).length > 0).map(saved => saved.model.estimator),
            ...SAVED_CALLS.map(saved => saved.model.estimator),
        ]);
        const all = Array.from(getRegisteredEstimators().keys()).filter(name => !name.startsWith('test.'));
        expect(all.filter(name => !compared.has(name) && !ADDED_SINCE.has(name))).toEqual([]);
    });
});
