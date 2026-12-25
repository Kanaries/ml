import { InvalidInputError, InvalidParameterError } from '../../base/errors';
import { KMeans } from '../kmeans';
import { MeanShift } from '../meanShift';
import { IsolationForest } from '../../ensemble/isolationForest';

const X = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]];

test('KMeans fits, predicts new samples and exposes its result', () => {
    const model = new KMeans({ nClusters: 2, randomState: 0 });
    model.fit(X);
    const [low, , , high] = model.labels;
    expect(model.labels).toEqual([low, low, low, high, high, high]);
    expect(model.predict([[0.5, 0.5], [12, 12]])).toEqual([low, high]);
    expect(model.clusterCenters[low][0]).toBeCloseTo(1 / 3, 12);
    expect(model.inertia).toBeCloseTo(8 / 3, 12);
    expect(model.getCentroids()).toEqual(model.clusterCenters);
    // the results are copies
    model.labels[0] = 99;
    model.clusterCenters[0][0] = 99;
    expect(model.labels[0]).toBe(low);
    expect(model.clusterCenters[0][0]).not.toBe(99);
});

test('labels, centers and inertia of KMeans belong together after few iterations', () => {
    const points = Array.from({ length: 60 }, (_, i) => [(i * 37) % 50, (i * 17) % 23]);
    const model = new KMeans({ nClusters: 5, maxIter: 1, nInit: 1, randomState: 1 });
    model.fit(points);
    expect(model.predict(points)).toEqual(model.labels);
    const sum = points.reduce((total, row, i) => {
        const center = model.clusterCenters[model.labels[i]];
        return total + (row[0] - center[0]) ** 2 + (row[1] - center[1]) ** 2;
    }, 0);
    expect(model.inertia).toBeCloseTo(sum, 8);
});

test('KMeans explains impossible requests', () => {
    expect(() => new KMeans({ nClusters: 7 }).fit(X)).toThrow(InvalidInputError);
    expect(() => new KMeans({ nClusters: 0 })).toThrow(InvalidParameterError);
    expect(() => new KMeans({ nClustres: 3 } as object)).toThrow('Did you mean "nClusters"?');
    expect(() => new KMeans({ nClusters: 2, initCenters: [[0, 0]] })).toThrow(/one row per cluster/);
});

test('MeanShift predicts the closest center', () => {
    const model = new MeanShift({ bandwidth: 3 });
    model.fit(X);
    expect(model.clusterCenters).toHaveLength(2);
    expect(model.predict([[1, 1], [9, 9]])).toEqual([model.labels[0], model.labels[3]]);
});

test('IsolationForest scores: higher is more normal, negative decisions are outliers', () => {
    const data = [...Array.from({ length: 40 }, (_, i) => [i % 7, i % 5]), [60, 60]];
    const model = new IsolationForest({ randomState: 0, contamination: 0.05 });
    model.fit(data);
    const scores = model.scoreSamples(data);
    expect(scores[40]).toBe(Math.min(...scores));
    expect(scores[0]).toBe(-model.anomalyScore(data[0]));
    const decisions = model.decisionFunction(data);
    expect(model.predict(data)).toEqual(decisions.map(value => (value < 0 ? -1 : 1)));
    expect(model.predict(data)[40]).toBe(-1);
});

test('IsolationForest ignores a constant column', () => {
    const data = [[0], [1], [2], [3], [50]];
    const scores = (rows: number[][]) => {
        const model = new IsolationForest({ randomState: 5 });
        model.fit(rows);
        return model.scoreSamples(rows);
    };
    expect(scores(data.map(row => [...row, 1, 1, 1]))).toEqual(scores(data));
});

test('KMeans goes on after moving the center of an empty cluster', () => {
    const model = new KMeans({ nClusters: 3, initCenters: [[-1], [15], [-1]] });
    model.fit([[4], [3], [9]]);
    expect(model.inertia).toBe(0);
});
