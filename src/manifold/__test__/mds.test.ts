import { MDS } from '../mds';

function pairwise(X: number[][]): number[][] {
    const n = X.length;
    const D: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < i; j++) {
            let s = 0;
            for (let k = 0; k < X[i].length; k++) {
                const d = X[i][k] - X[j][k];
                s += d * d;
            }
            const v = Math.sqrt(s);
            D[i][j] = v;
            D[j][i] = v;
        }
    }
    return D;
}

test('mds preserves distances', () => {
    const X = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1]
    ];
    const dist = pairwise(X);
    const mds = new MDS({ nComponents: 2 });
    const Y = mds.fitTransform(X);
    const distY = pairwise(Y);
    for (let i = 0; i < dist.length; i++) {
        for (let j = 0; j < dist.length; j++) {
            expect(distY[i][j]).toBeCloseTo(dist[i][j], 2);
        }
    }
});

test('mds is reproducible with randomState', () => {
    const X = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
        [2, 2]
    ];
    const a = new MDS({ nComponents: 2, randomState: 7 }).fitTransform(X);
    const b = new MDS({ nComponents: 2, randomState: 7 }).fitTransform(X);
    expect(b).toEqual(a);
});

test('mds returns zero coordinates when all distances are zero', () => {
    const identical = [[1, 1], [1, 1], [1, 1]];
    const expected = [[0, 0], [0, 0], [0, 0]];
    expect(new MDS({ randomState: 1 }).fitTransform(identical)).toEqual(expected);
    expect(new MDS({ dissimilarity: 'precomputed' }).fitTransform(pairwise(identical))).toEqual(expected);
});

test.each([1e-200, 1, 1e200])('mds preserves rank-one distances at scale %s', scale => {
    const X = [[0], [1], [2], [4]];
    const embedding = new MDS({ nComponents: 2, randomState: 1 }).fitTransform(X.map(([value]) => [value * scale]));
    expect(embedding.map(row => row[1])).toEqual([0, 0, 0, 0]);
    const Y = embedding.map(row => row.map(value => value / scale));
    pairwise(Y).forEach((row, i) => row.forEach((distance, j) => {
        expect(distance).toBeCloseTo(Math.abs(X[i][0] - X[j][0]), 12);
    }));
});

test('mds keeps the largest positive direction of a non-Euclidean dissimilarity matrix', () => {
    // Within-group distances are 3 and cross-group distances are 1.
    // The centered Gram matrix has eigenvalues 4.5 (four times), 0, and -7.5.
    const D = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => {
        if (i === j) return 0;
        return (i < 3) === (j < 3) ? 3 : 1;
    }));
    const Y = new MDS({ nComponents: 1, dissimilarity: 'precomputed', randomState: 1 }).fitTransform(D);
    expect(Y.reduce((total, [value]) => total + value ** 2, 0)).toBeCloseTo(4.5, 12);
});
