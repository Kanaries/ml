/**
 * Every estimator of 1.2.0, fitted and saved by that release, must load and
 * give the same results. The fixture holds, for each conformance spec of
 * 1.2.0, the saved model and its output on the first 12 rows of its dataset.
 * It is a frozen record: do not regenerate it with later code.
 */
import fs from 'fs';
import path from 'path';
import { gunzipSync } from 'zlib';
import '../index';
import { GaussianNB } from '../bayes';
import { loadModel, registerEstimator, type SerializedModel } from '../base/estimator';
import * as datasets from './conformance/datasets';

const SAVED: SavedModel[] = JSON.parse(
    gunzipSync(fs.readFileSync(path.join(__dirname, '../../test_data/saved_models_1_2_0.json.gz'))).toString(),
);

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

/** Outputs that changed on purpose; each one is in the 2.0 migration note. */
const CHANGED: Record<string, Record<string, (saved: any) => unknown>> = {
    IsolationForest: { predict: (labels: number[]) => labels.map(label => (label === 1 ? -1 : 1)) },
};

function expectClose(actual: unknown, expected: unknown, path: string): void {
    if (typeof expected === 'number' && typeof actual === 'number') {
        if (Math.abs(actual - expected) > 1e-9 * Math.max(1, Math.abs(expected))) throw new Error(`${path}: ${actual} instead of ${expected}`);
    } else if (Array.isArray(expected) && Array.isArray(actual) && actual.length === expected.length) {
        expected.forEach((value, i) => expectClose(actual[i], value, `${path}[${i}]`));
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
                    expectClose(result, expected, `${name}.${method} (${version})`);
                }
            }
        });
    }
});
