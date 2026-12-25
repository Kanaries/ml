import { LocallyLinearEmbedding } from '../lle';

test('basic lle', () => {
    const X = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1]
    ];
    const lle = new LocallyLinearEmbedding(2, 2);
    const Y = lle.fitTransform(X);
    expect(Y.length).toBe(4);
    const T = lle.transform([[0.5, 0.5]]);
    expect(T.length).toBe(1);
});

test('lle is reproducible with randomState', () => {
    const X = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
        [2, 0],
        [2, 1]
    ];
    const a = new LocallyLinearEmbedding(3, 2, 0.001, 42).fitTransform(X);
    const b = new LocallyLinearEmbedding(3, 2, 0.001, 42).fitTransform(X);
    expect(b).toEqual(a);
});

test('lle rejects more components than the eigenvectors that exist', () => {
    const X = [[0, 0], [1, 0], [0, 1], [1, 1]];
    expect(() => new LocallyLinearEmbedding({ nNeighbors: 2, nComponents: 4 }).fit(X)).toThrow('nComponents must be less than the number of samples');
});

test('the first axis follows a bent strip for every randomState', () => {
    const n = 150;
    const X = Array.from({ length: n }, (_, i) => {
        const a = 3 * Math.PI * ((i + 0.5) / n - 0.5);
        return [10 * Math.sin(a), 20 * ((i * 0.6180339887498949) % 1), 10 * Math.sign(a) * (Math.cos(a) - 1)];
    });
    for (const randomState of [0, 1, 2]) {
        const axis = new LocallyLinearEmbedding({ nNeighbors: 10, nComponents: 2, randomState }).fitTransform(X).map(row => row[0]);
        const mean = axis.reduce((sum, v) => sum + v, 0) / n;
        const cov = axis.reduce((sum, v, i) => sum + (v - mean) * (i - (n - 1) / 2), 0);
        const norm = Math.sqrt(axis.reduce((sum, v) => sum + (v - mean) ** 2, 0) * (n * (n * n - 1)) / 12);
        expect(Math.abs(cov / norm)).toBeGreaterThan(0.999);
    }
});
