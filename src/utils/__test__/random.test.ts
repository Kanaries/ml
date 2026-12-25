import { createRandomGenerator } from '../random';
import { trainTestSplit } from '../sampling';
import { makeBlobs } from '../../datasets/makeBlobs';

const seeds = Array.from({ length: 1000 }, (_, i) => i);

/** Largest distance between the sorted values and an even spread over [0, 1). */
function unevenness(values: number[]): number {
    const sorted = values.slice().sort((a, b) => a - b);
    return Math.max(...sorted.map((v, i) => Math.abs(v - (i + 0.5) / sorted.length)));
}

test('each of the first draws is spread evenly over consecutive seeds', () => {
    const streams = seeds.map(seed => {
        const random = createRandomGenerator(seed);
        return Array.from({ length: 5 }, () => random());
    });
    for (let draw = 0; draw < 5; draw++) {
        // Kolmogorov-Smirnov, 0.1% level: 1.95 / sqrt(1000)
        expect(unevenness(streams.map(s => s[draw]))).toBeLessThan(0.062);
    }
    // neighbouring seeds do not give neighbouring numbers
    const steps = streams.slice(1).map((s, i) => ((s[1] - streams[i][1]) % 1 + 1) % 1);
    expect(unevenness(steps)).toBeLessThan(0.062);
});

test('a seed repeats its sequence, and other seeds give other sequences', () => {
    const start = (seed: number) => { const random = createRandomGenerator(seed); return [random(), random()].join(); };
    expect(start(7)).toBe(start(7));
    const all = [...seeds, ...seeds.map(s => -1 - s), 2 ** 31 - 1, 2 ** 31, 2 ** 32, 2 ** 32 + 1, 2 ** 40, -(2 ** 31), Number.MAX_SAFE_INTEGER];
    expect(new Set(all.map(start)).size).toBe(all.length);
});

test('every seed gives numbers in [0, 1)', () => {
    for (const seed of [0, -1, -2147483646, -2147483647, 2147483646, 2147483647, 2 ** 53, 1e300, 1.5]) {
        const random = createRandomGenerator(seed);
        for (let i = 0; i < 100; i++) {
            const v = random();
            expect(v).toBeGreaterThanOrEqual(0);
            expect(v).toBeLessThan(1);
        }
    }
});

test('trainTestSplit does not keep one row in the test set for every small seed', () => {
    const X = Array.from({ length: 40 }, (_, i) => i);
    const hits = new Array(40).fill(0);
    for (let seed = 0; seed < 200; seed++) {
        for (const i of trainTestSplit(X, undefined, { testSize: 0.25, randomState: seed }).XTest) hits[i]++;
    }
    // 200 draws with probability 1/4: mean 50, standard deviation 6
    expect(Math.min(...hits)).toBeGreaterThan(25);
    expect(Math.max(...hits)).toBeLessThan(75);
});

test('makeBlobs does not always place a center at the edge of the box', () => {
    const nearEdge = Array.from({ length: 50 }, (_, seed) => {
        const { X } = makeBlobs({ nSamples: 3, centers: 3, clusterStd: 0, randomState: seed });
        return X.some(row => row.some(v => Math.abs(v) > 9.9));
    }).filter(Boolean).length;
    // six coordinates, each with probability 1/100
    expect(nearEdge).toBeLessThan(12);
});
