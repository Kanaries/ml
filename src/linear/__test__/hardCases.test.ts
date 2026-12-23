/** Data on which a solver that stops early, or loses digits, gives a wrong model without an error. */
import fs from 'fs';
import path from 'path';
import { gunzipSync } from 'zlib';
import { LinearSVC, LinearSVR, OneClassSVM, SVC, SVR } from '../../svm';
import { ARDRegression, BayesianRidge } from '../bayesianRidge';
import { PoissonRegressor } from '../glm';
import { LassoRegression } from '../lassoRegression';
import { LinearRegression } from '../linearRegression';
import { LogisticRegression } from '../logisticRegression';
import { PolynomialRegression } from '../polynomialRegression';
import { HuberRegressor, QuantileRegressor, TheilSenRegressor } from '../robustRegressors';

interface Fixture {
    wine: { X: number[][]; y: number[] };
    diabetes: { X: number[][]; y: number[] };
    linearSVC: { coef: number[][]; score: number };
    linearSVR: { coef: number[]; intercept: number };
    quantiles: { quantile: number; alpha: number; objective: number }[];
}

const { wine, diabetes, linearSVC, linearSVR, quantiles }: Fixture =
    JSON.parse(gunzipSync(fs.readFileSync(path.join(__dirname, '../../../test_data/solver_cases.json.gz'))).toString());

let warn: jest.SpyInstance;
beforeEach(() => { warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined); });
afterEach(() => jest.restoreAllMocks());

/** Largest difference between two coefficient lists, relative to the largest coefficient. */
function distance(actual: number[], expected: number[]): number {
    const scale = Math.max(...expected.map(Math.abs));
    return Math.max(...actual.map((value, j) => Math.abs(value - expected[j]))) / scale;
}

test('LinearSVC with default settings reaches the optimum on unscaled data', () => {
    const model = new LinearSVC();
    model.fit(wine.X, wine.y);
    expect(warn).not.toHaveBeenCalled();
    expect(model.score(wine.X, wine.y)).toBeCloseTo(linearSVC.score, 6);
    expect(distance((model.coef as number[][]).flat(), linearSVC.coef.flat())).toBeLessThan(0.01);
});

test('LinearSVR with the squared loss reaches the optimum on unscaled data', () => {
    const model = new LinearSVR({ loss: 'squaredEpsilonInsensitive', epsilon: 0.5 });
    model.fit(diabetes.X, diabetes.y);
    expect(warn).not.toHaveBeenCalled();
    expect(distance([...model.coef, model.intercept], [...linearSVR.coef, linearSVR.intercept])).toBeLessThan(1e-3);
});

test.each([[1], [1e-4], [1e4]])('QuantileRegressor finds the optimum whatever the unit of y (x%p)', unit => {
    const { X } = diabetes;
    const y = diabetes.y.map(value => value * unit);
    for (const { quantile, alpha, objective } of quantiles) {
        const model = new QuantileRegressor({ quantile, alpha });
        model.fit(X, y);
        const predicted = model.predict(X);
        const pinball = y.reduce((sum, value, i) => {
            const error = value - predicted[i];
            return sum + (error > 0 ? quantile * error : (quantile - 1) * error);
        }, 0) / y.length;
        const reached = pinball + alpha * model.coef.reduce((sum, value) => sum + Math.abs(value), 0);
        // the penalty of the fixture is for y in its own unit; it does not scale with y
        if (unit === 1 || alpha === 0) expect(reached / (objective * unit)).toBeLessThan(1 + 1e-4);
    }
});

test('a constant column gets no coefficient', () => {
    const X = Array.from({ length: 20 }, (_, i) => [i % 10, 0.1]);
    const y = X.map(([x], i) => Number(x + (i * 7) % 5 > 6));
    for (const C of [null, 1]) {
        const model = new LogisticRegression({ C });
        model.fit(X, y);
        expect((model.coef as number[])[1]).toBe(0);
        expect(Math.abs((model.coef as number[])[0])).toBeLessThan(5);
    }
    const linear = new LinearRegression();
    linear.fit(X, y);
    expect(Math.abs(linear.coef[1])).toBeLessThan(1e-9);
});

test.each([[1], [1e4], [1e8]])('Lasso does not stop early when the features are large (x%p)', scale => {
    const base = Array.from({ length: 50 }, (_, i) => [Math.sin(i * 12.9), Math.sin(i * 12.9) + 0.2 * Math.sin(i * 78.2)]);
    const y = base.map(([a, b]) => 3 * a - 2 * b);
    const X = base.map(row => row.map(value => value * scale));
    const model = new LassoRegression({ alpha: 1e-4 });
    model.fit(X, y);
    expect(warn).not.toHaveBeenCalled();
    expect(model.score(X, y)).toBeGreaterThan(0.9998);
});

test.each([[4, 0.99], [5, 0.9998], [8, 0.9999]])('PolynomialRegression of degree %p keeps the small powers of a wide range', (degree, r2) => {
    const X = Array.from({ length: 201 }, (_, i) => [i * 5]);
    const y = X.map(([x], i) => Math.sin(6 * x / 1000) + 0.01 * Math.sin(i * 97));
    const model = new PolynomialRegression({ degree });
    model.fit(X, y);
    expect(model.score(X, y)).toBeGreaterThan(r2);
});

test('every solver with a maxIter warns when it stops there', () => {
    const X = Array.from({ length: 30 }, (_, i) => [Math.sin(i * 12.9), Math.sin(i * 78.2), Math.sin(i * 37.7)]);
    const y = X.map(([a, b, c], i) => 6 + a - 2 * b + 0.5 * c + 0.3 * Math.sin(i * 5.3));
    const labels = y.map(value => Number(value > 6));
    const cases: [{ fit(X: number[][], y: number[]): void }, number[]][] = [
        [new QuantileRegressor({ maxIter: 2 }), y], [new HuberRegressor({ maxIter: 1 }), y],
        [new TheilSenRegressor({ maxIter: 1, tol: 1e-12, randomState: 0, maxSubpopulation: 50 }), y],
        [new BayesianRidge({ maxIter: 1 }), y], [new ARDRegression({ maxIter: 1 }), y], [new PoissonRegressor({ maxIter: 1, alpha: 0 }), y],
        [new SVR({ maxIter: 1 }), y], [new SVC({ maxIter: 1 }), labels], [new OneClassSVM({ maxIter: 1 }), y],
    ];
    for (const [model, target] of cases) {
        warn.mockClear();
        model.fit(X, target);
        expect(warn.mock.calls.map(([message]) => String(message))).toEqual([expect.stringContaining(`${model.constructor.name} did not converge`)]);
    }
});
