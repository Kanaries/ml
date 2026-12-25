import { SparsePCA } from '../sparsePCA';

test('basic sparse pca', () => {
    const X = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 1],
        [2, 4, 5],
        [3, 6, 0]
    ];
    const spca = new SparsePCA({ nComponents: 2, alpha: 1 });
    const T = spca.fitTransform(X);
    expect(T.length).toBe(5);
    const comps = spca.getComponents();
    let zeroCount = 0;
    let total = 0;
    for (const row of comps) {
        for (const v of row) {
            if (v === 0) zeroCount += 1;
            total += 1;
        }
    }
    expect(zeroCount).toBeGreaterThan(0);
    expect(total).toBeGreaterThan(0);
});

test('sparse pca throws when alpha shrinks all loadings to zero', () => {
    const X = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 1],
        [2, 4, 5],
        [3, 6, 0]
    ];
    const spca = new SparsePCA({ nComponents: 2, alpha: 1e6 });
    expect(() => spca.fit(X)).toThrow('alpha too large: all loadings shrank to zero');
});

test('throws only for an alpha above every covariance column norm', () => {
    // two equal columns: covariance [[v, v], [v, v]] with v = 16 / 3
    const X = [[-2, -2], [2, 2], [-2, -2], [2, 2]];
    const largest = Math.hypot(16 / 3, 16 / 3);
    const fit = (alpha: number) => {
        const spca = new SparsePCA({ nComponents: 1, alpha });
        spca.fit(X);
        return spca.getComponents()[0];
    };
    fit(largest - 0.01).forEach(v => expect(v).toBeCloseTo(Math.SQRT1_2, 10));
    expect(() => fit(largest + 0.01)).toThrow('alpha too large');
});

test('the start does not hide a strong component behind one large variable', () => {
    // variable 0 has the largest variance; the four others together have more
    const rows = [[3, 1], [3, -1], [-3, 1], [-3, -1]];
    const X = rows.map(([a, b]) => [a, 2 * b, 2 * b, 2 * b, 2 * b]);
    const spca = new SparsePCA({ nComponents: 1, alpha: 0.1 });
    spca.fit(X);
    const [first] = spca.getComponents();
    expect(first[0]).toBe(0);
    first.slice(1).forEach(v => expect(v).toBeCloseTo(0.5, 10));
});
