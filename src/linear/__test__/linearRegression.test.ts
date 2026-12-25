import { LinearRegression } from '../linearRegression';

test('init', () => {
    const lr = new LinearRegression();
    expect(lr).toBeDefined();
});

test('basic one variable', () => {
    const X: number[][] = [];
    const Y: number[] = [];
    for (let i = 0; i < 20; i++) {
        const x = i;
        X.push([x]);
        Y.push(2 * x + 3);
    }
    const lr = new LinearRegression();
    lr.fit(X, Y);
    const pred = lr.predict([[30], [40]]);
    expect(pred[0]).toBeCloseTo(63);
    expect(pred[1]).toBeCloseTo(83);
});

test('two variables', () => {
    const X = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1]
    ];
    const Y = [4, 6, 1, 3]; // y = 4 + 2*x1 -3*x2
    const lr = new LinearRegression();
    lr.fit(X, Y);
    const pred = lr.predict([[2, 3]]);
    expect(pred[0]).toBeCloseTo(4 + 2 * 2 - 3 * 3);
});

describe('collinear and near-collinear inputs (QR least squares)', () => {
    test('exactly collinear features share the weight, like sklearn', () => {
        const m = new LinearRegression();
        m.fit([[1, 1], [2, 2], [3, 3]], [1, 2, 3]);
        m.coef.forEach(weight => expect(weight).toBeCloseTo(0.5, 12));
        expect(m.intercept).toBeCloseTo(0, 12);
    });

    test('more features than samples gives the smallest solution', () => {
        const m = new LinearRegression({ fitIntercept: false });
        m.fit([[3, 0, 4]], [10]);
        expect(m.coef).toEqual([expect.closeTo(1.2, 12), expect.closeTo(0, 12), expect.closeTo(1.6, 12)]);
    });

    test('an integer sample weight is the same as repeating the row', () => {
        const X = [[1, 2], [2, 1], [3, 5], [4, 0], [5, 3]];
        const y = [1, 3, 2, 5, 4];
        const weighted = new LinearRegression();
        weighted.fit(X, y, [2, 1, 3, 1, 0]);
        const repeated = new LinearRegression();
        repeated.fit([X[0], X[0], X[1], X[2], X[2], X[2], X[3]], [1, 1, 3, 2, 2, 2, 5]);
        weighted.coef.forEach((weight, j) => expect(weight).toBeCloseTo(repeated.coef[j], 10));
        expect(weighted.intercept).toBeCloseTo(repeated.intercept, 10);
    });

    test('near-collinear features do not silently produce garbage', () => {
        const m = new LinearRegression();
        m.fit(
            [
                [1, 1.0000001],
                [2, 2.0000002],
                [3, 3.0000004],
            ],
            [1, 2, 3]
        );
        expect(m.predict([[4, 4]])[0]).toBeCloseTo(4, 2);
    });

    test('predict before fit throws', () => {
        expect(() => new LinearRegression().predict([[1]])).toThrow();
    });

    test('empty input throws', () => {
        expect(() => new LinearRegression().fit([], [])).toThrow();
    });
});
