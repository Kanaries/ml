import { MatrixShapeError, MatrixValueError } from '../errors';
import { corrcoef, covariance, max, mean, min, norm, std, sum, trace, variance, vectorNorm } from '../reductions';

function expectVectorClose(actual: number[], expected: number[], precision = 12): void {
    expect(actual).toHaveLength(expected.length);
    actual.forEach((value, i) => expect(value).toBeCloseTo(expected[i], precision));
}

function expectMatrixClose(actual: number[][], expected: number[][]): void {
    expect(actual).toHaveLength(expected.length);
    actual.forEach((row, i) => expectVectorClose(row, expected[i]));
}

describe('matrix reductions', () => {
    const A = [[1, -2, 3], [4, 5, -6]];

    it('reduces all entries by default and gives one result per column or row', () => {
        expect(sum(A)).toBeCloseTo(5);
        expectVectorClose(sum(A, 0), [5, 3, -3]);
        expectVectorClose(sum(A, 1), [2, 3]);
        expect(mean(A)).toBeCloseTo(5 / 6);
        expectVectorClose(mean(A, 0), [2.5, 1.5, -1.5]);
        expectVectorClose(mean(A, 1), [2 / 3, 1]);
        expect(min(A)).toBe(-6);
        expect(min(A, 0)).toEqual([1, -2, -6]);
        expect(min(A, 1)).toEqual([-2, -6]);
        expect(max(A)).toBe(5);
        expect(max(A, 0)).toEqual([4, 5, 3]);
        expect(max(A, 1)).toEqual([3, 5]);
    });

    it('handles singleton shapes without changing the selected reduction shape', () => {
        expect(sum([[5]])).toBe(5);
        expect(sum([[5]], 0)).toEqual([5]);
        expect(mean([[5]], 1)).toEqual([5]);
        expect(variance([[5]])).toBe(0);
        expect(std([[5]], { axis: 0 })).toEqual([0]);
    });

    it('uses compensation for cancellation and scales means before overflow', () => {
        expect(sum([[1e16, 1, -1e16]])).toBeCloseTo(1);
        expect(sum([[1e308, 1e-100, -1e308]])).toBe(1e-100);
        expect(mean([[1e308, 1e-100, -1e308]])).toBe(1e-100 / 3);
        expect(sum([[1e308, 1e308, -1e308]])).toBe(1e308);
        expect(mean([[1e308, 1e308]])).toBe(1e308);
        expect(mean([[1e308, -1e308]])).toBe(0);
        expect(() => sum([[Number.MAX_VALUE, Number.MAX_VALUE]])).toThrow(MatrixValueError);
    });

    it.each([sum, mean, min, max])('rejects invalid shapes, values, and axes', reducer => {
        expect(() => reducer([])).toThrow(MatrixShapeError);
        expect(() => reducer([[1], [1, 2]])).toThrow(MatrixShapeError);
        expect(() => reducer([[NaN]])).toThrow(MatrixValueError);
        expect(() => reducer([[Infinity]])).toThrow(MatrixValueError);
        expect(() => reducer(A, 2 as any)).toThrow(MatrixValueError);
        expect(() => reducer(A, null as any)).toThrow(MatrixValueError);
    });

    it('supports readonly input without mutation', () => {
        const frozen = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, 4])]);
        expectVectorClose(sum(frozen, 0), [4, 6]);
        expectVectorClose(variance(frozen, { axis: 1 }), [0.25, 0.25]);
        expect(covariance(frozen)).toEqual([[2, 2], [2, 2]]);
        expectMatrixClose(corrcoef(frozen), [[1, 1], [1, 1]]);
    });
});

describe('variance and standard deviation', () => {
    const A = [[1, 2, 9], [2, 5, 7], [4, 4, 5], [8, 8, 1]];

    it('matches NumPy var/std with explicit axis and ddof', () => {
        // numpy.var(A, axis=0), numpy.std(A, axis=1, ddof=1)
        expectVectorClose(variance(A, { axis: 0 }), [7.1875, 4.6875, 8.75]);
        expectVectorClose(std(A, { axis: 1, ddof: 1 }), [4.358898943540674, 2.516611478423583, 0.5773502691896258, 4.041451884327381]);
        expect(variance([[1, 2], [3, 4]])).toBeCloseTo(1.25);
        expect(variance([[1, 2], [3, 4]], { ddof: 1 })).toBeCloseTo(5 / 3);
        expect(std([[1, 2], [3, 4]])).toBeCloseTo(Math.sqrt(1.25));
    });

    it('retains finite standard deviations when unscaled squares overflow or underflow', () => {
        expect(std([[1e200, -1e200]]) / 1e200).toBeCloseTo(1);
        expect(std([[1e-200, -1e-200]]) / 1e-200).toBeCloseTo(1);
        expect(std([[-1e308, 1e308, 1e308, 1e308]]) / 1e308).toBeCloseTo(Math.sqrt(0.75));
        expect(variance([[1e150, -1e150]]) / 1e300).toBeCloseTo(1);
        expect(variance([[1e12 + 1, 1e12 + 2, 1e12 + 3]])).toBeCloseTo(2 / 3);
        expect(variance([[1e16 + 2, 1e16 + 4]])).toBe(1);
        expect(variance([[1e16, 1e16 + 2]])).toBe(1);
        expect(std([[Number.MIN_VALUE, 0]])).toBe(0);
        expect(() => variance([[1e200, -1e200]])).toThrow(MatrixValueError);
    });

    it.each([variance, std])('validates degrees of freedom against each reduced axis', reducer => {
        for (const ddof of [-1, 0.5, NaN, Infinity, 12, null]) {
            expect(() => reducer(A, { ddof: ddof as any })).toThrow(MatrixValueError);
        }
        expect(() => reducer(A, { axis: 0, ddof: 4 })).toThrow(MatrixValueError);
        expect(() => reducer(A, { axis: 1, ddof: 3 })).toThrow(MatrixValueError);
        expect(() => reducer(A, { axis: -1 as any })).toThrow(MatrixValueError);
        expect(() => reducer(A, null as any)).toThrow(MatrixValueError);
        expect(() => reducer([], {})).toThrow(MatrixShapeError);
    });
});

describe('trace and norms', () => {
    const A = [[1, -2, 3], [4, 5, -6]];

    it('sums rectangular diagonals and returns zero outside the matrix', () => {
        expect(trace(A)).toBe(6);
        expect(trace(A, 1)).toBe(-8);
        expect(trace(A, -1)).toBe(4);
        expect(trace(A, 2)).toBe(3);
        expect(trace(A, 3)).toBe(0);
        expect(trace(A, -2)).toBe(0);
        expect(trace(A, Number.MAX_SAFE_INTEGER)).toBe(0);
        expect(() => trace(A, Number.MAX_VALUE)).toThrow(MatrixValueError);
        expect(() => trace(A, 0.5)).toThrow(MatrixValueError);
        expect(() => trace(A, Infinity)).toThrow(MatrixValueError);
        expect(() => trace([[Number.MAX_VALUE, 0], [0, Number.MAX_VALUE]])).toThrow(MatrixValueError);
    });

    it('distinguishes Frobenius, induced matrix, and vector norms', () => {
        expect(norm(A)).toBeCloseTo(Math.sqrt(91));
        expect(norm(A, 'fro')).toBeCloseTo(Math.sqrt(91));
        expect(norm(A, 1)).toBeCloseTo(9);
        expect(norm(A, Infinity)).toBeCloseTo(15);
        expect(vectorNorm([-3, 4])).toBe(5);
        expect(vectorNorm([-3, 4], 1)).toBe(7);
        expect(vectorNorm([-3, 4], Infinity)).toBe(4);
        expect(norm([[0, 0]])).toBe(0);
        expect(vectorNorm([0])).toBe(0);
    });

    it('computes Euclidean norms at extreme scales and rejects unsupported orders', () => {
        expect(norm([[3e200, 4e200]]) / 1e200).toBeCloseTo(5);
        expect(vectorNorm([3e-200, 4e-200]) / 1e-200).toBeCloseTo(5);
        const subnormal = Array(100).fill(Number.MIN_VALUE);
        expect(norm([subnormal])).toBe(10 * Number.MIN_VALUE);
        expect(vectorNorm(subnormal)).toBe(10 * Number.MIN_VALUE);
        expect(() => norm(A, 2)).toThrow(MatrixValueError);
        expect(() => norm(A, 'nuc' as any)).toThrow(MatrixValueError);
        expect(() => vectorNorm([1], 0)).toThrow(MatrixValueError);
        expect(() => vectorNorm([])).toThrow(MatrixShapeError);
        expect(() => vectorNorm([Infinity])).toThrow(MatrixValueError);
        expect(() => norm([[Number.MAX_VALUE, Number.MAX_VALUE]])).toThrow(MatrixValueError);
        expect(() => vectorNorm([Number.MAX_VALUE, Number.MAX_VALUE])).toThrow(MatrixValueError);
    });
});

describe('feature covariance and correlation', () => {
    const A = [[1, 2, 9], [2, 5, 7], [4, 4, 5], [8, 8, 1]];

    it('matches NumPy covariance and corrcoef using rowvar=False', () => {
        expectMatrixClose(covariance(A), [
            [9.583333333333332, 6.916666666666666, -10.5],
            [6.916666666666666, 6.25, -7.833333333333333],
            [-10.5, -7.833333333333333, 11.666666666666666],
        ]);
        expectMatrixClose(corrcoef(A), [
            [1, 0.8937139574165547, -0.993019111861267],
            [0.8937139574165548, 1, -0.9173460685716213],
            [-0.9930191118612669, -0.9173460685716212, 1],
        ]);
    });

    it('produces symmetric outputs with the expected covariance diagonal', () => {
        const result = covariance(A, 0);
        const diagonal = variance(A, { axis: 0 });
        result.forEach((row, i) => {
            expect(row[i]).toBeCloseTo(diagonal[i]);
            row.forEach((value, j) => expect(value).toBe(result[j][i]));
        });
        expectMatrixClose(corrcoef([[1, 2], [2, 0], [3, -2]]), [[1, -1], [-1, 1]]);
        expect(covariance([[1, 2]], 0)).toEqual([[0, 0], [0, 0]]);
        expect(corrcoef([[1], [2]])).toEqual([[1]]);
        expectMatrixClose(corrcoef([[1e16, 0], [1e16 + 2, 1]]), [[1, 1], [1, 1]]);
        expectMatrixClose(covariance([[1e16, 0], [1e16 + 2, 1]]), [[2, 1], [1, 0.5]]);
    });

    it('keeps correlations finite even when covariance would overflow', () => {
        const large = [[1e200, -1e200], [0, 0], [-1e200, 1e200]];
        expectMatrixClose(corrcoef(large), [[1, -1], [-1, 1]]);
        expect(() => covariance(large)).toThrow(MatrixValueError);
        expectMatrixClose(corrcoef([[1e-200, -1e200], [-1e-200, 1e200]]), [[1, -1], [-1, 1]]);
    });

    it('rejects insufficient observations, invalid ddof, and undefined correlations', () => {
        expect(() => covariance([[1]])).toThrow(MatrixValueError);
        expect(() => covariance(A, 4)).toThrow(MatrixValueError);
        expect(() => covariance(A, 0.5)).toThrow(MatrixValueError);
        expect(() => covariance(A, -1)).toThrow(MatrixValueError);
        expect(() => corrcoef([[1, 2]])).toThrow(MatrixValueError);
        expect(() => corrcoef([[1, 1], [1, 2]])).toThrow(MatrixValueError);
        expect(() => covariance([[NaN]])).toThrow(MatrixValueError);
        expect(() => corrcoef([])).toThrow(MatrixShapeError);
    });
});
