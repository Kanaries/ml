// Run after building. Pass an earlier build/index.mjs to compare both versions
// in the same process on identical data, alternating their measurement order.
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as current from '../build/index.mjs';

function samples(count, dimensions, seed) {
    let state = seed;
    return Array.from({ length: count }, () => Array.from({ length: dimensions }, () => {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        return state / 2 ** 32;
    }));
}

const training = samples(4096, 4, 726);
const queries = samples(16, 4, 521);
const regression = samples(512, 96, 726);
const targets = regression.map(row => row[0] - 2 * row[1] + row[2] / 4);
const points = samples(1024, 2, 726);

function workloads(ml) {
    const cases = new Map();
    for (const algorithm of ['kdTree', 'ballTree']) {
        const createModel = () => {
            const model = new ml.Neighbors.NearestNeighbors({ algorithm, metric: 'euclidean', nNeighbors: 5 });
            model.fit(training);
            return model;
        };
        cases.set(`${algorithm} fit + first query`, () => createModel().kneighbors([queries[0]]));
        const fitted = createModel();
        fitted.kneighbors([queries[0]]);
        cases.set(`${algorithm} 16 individual queries`, () => {
            for (const query of queries) fitted.kneighbors([query]);
        });
    }
    cases.set('BayesianRidge fit (512 x 96, 4 iterations)', () => {
        const model = new ml.Linear.BayesianRidge({ maxIter: 4, tol: 1e-15 });
        model.fit(regression, targets);
    });
    for (const eps of [0.02, 0.055, 2]) {
        cases.set(`DBSCAN fitPredict (1024 x 2, eps=${eps})`, () => {
            new ml.Clusters.DBSCAN({ eps, minSamples: 5 }).fitPredict(points);
        });
    }
    return cases;
}

const builds = new Map([['current', workloads(current)]]);
if (process.argv[2]) {
    const baseline = await import(pathToFileURL(resolve(process.argv[2])).href);
    builds.set('baseline', workloads(baseline));
}

const results = [];
for (const scenario of builds.get('current').keys()) {
    const durations = new Map(Array.from(builds.keys(), key => [key, []]));
    const order = Array.from(builds.keys());
    for (let round = 0; round < 9; round++) {
        for (const key of order) {
            const run = builds.get(key).get(scenario);
            const start = performance.now();
            run();
            const elapsed = performance.now() - start;
            if (round >= 2) durations.get(key).push(elapsed);
        }
        order.reverse();
    }
    const row = { scenario };
    for (const [key, times] of durations) {
        times.sort((a, b) => a - b);
        row[`${key} (ms)`] = Number(times[Math.floor(times.length / 2)].toFixed(3));
    }
    results.push(row);
}
console.table(results);
