import { LinearSVC, LinearSVR } from '../../svm';
import { minimizeLBFGS } from '../../utils/lbfgs';
import { LassoRegression } from '../lassoRegression';
import { LinearRegression } from '../linearRegression';
import { LogisticRegression } from '../logisticRegression';

afterEach(() => jest.restoreAllMocks());

const X = [[0, 1], [1, 0.5], [2, 3], [3, 1], [4, 4], [5, 2], [6, 5], [7, 1]];
const y = [0, 0, 1, 0, 1, 1, 1, 0];

test('L-BFGS finds the minimum of the Rosenbrock function', () => {
    const result = minimizeLBFGS(([a, b], gradient) => {
        gradient[0] = -2 * (1 - a) - 400 * a * (b - a * a);
        gradient[1] = 200 * (b - a * a);
        return (1 - a) ** 2 + 100 * (b - a * a) ** 2;
    }, [-1.2, 1], { maxIter: 200, tol: 1e-8 });
    expect(result.converged).toBe(true);
    expect(result.x[0]).toBeCloseTo(1, 6);
    expect(result.x[1]).toBeCloseTo(1, 6);
});

test('solvers warn when maxIter is too small, and say what to do', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const models = [
        new LogisticRegression({ maxIter: 1 }),
        new LinearSVC({ maxIter: 1 }),
        new LinearSVR({ maxIter: 1, C: 100 }),
        new LassoRegression({ maxIter: 1, alpha: 0.001 }),
    ];
    for (const model of models) {
        warn.mockClear();
        model.fit(X, y);
        expect(warn).toHaveBeenCalledTimes(1);
        expect(warn.mock.calls[0][0]).toContain(`${model.constructor.name} did not converge`);
        expect(warn.mock.calls[0][0]).toContain('maxIter');
    }
    warn.mockClear();
    new LogisticRegression().fit(X, y);
    expect(warn).not.toHaveBeenCalled();
});

test('LogisticRegression explains the removed learningRate', () => {
    for (const props of [{ learningRate: 0.1 }, { learning_rate: 0.1 }]) {
        expect(() => new LogisticRegression(props as object)).toThrow(/learningRate.*removed.*L-BFGS/);
    }
});

test('LogisticRegression is regularized by default and C=null turns that off', () => {
    const separable = [[-2], [-1], [1], [2]];
    const penalized = new LogisticRegression();
    penalized.fit(separable, [0, 0, 1, 1]);
    const weaker = new LogisticRegression({ C: 100 });
    weaker.fit(separable, [0, 0, 1, 1]);
    expect((weaker.coef as number[])[0]).toBeGreaterThan(2 * (penalized.coef as number[])[0]);
    const overlapping = new LogisticRegression({ C: null, tol: 1e-10 });
    overlapping.fit([[0], [0], [0], [1], [1], [1]], [0, 0, 1, 0, 1, 1]);
    // the unpenalized fit reproduces the observed shares exactly
    expect(overlapping.predictProba([[0], [1]]).map(row => row[1])).toEqual([expect.closeTo(1 / 3, 6), expect.closeTo(2 / 3, 6)]);
});

test('LinearRegression gives the shortest solution on collinear columns', () => {
    const model = new LinearRegression();
    model.fit([[1, 1], [2, 2], [3, 3]], [2, 4, 6]);
    expect(model.coef[0]).toBeCloseTo(1, 10);
    expect(model.coef[1]).toBeCloseTo(1, 10);
    expect(model.intercept).toBeCloseTo(0, 10);
});
