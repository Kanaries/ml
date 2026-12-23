import { abs, add, allClose, clip, divide, equal, exp, log, multiply, pow, sqrt, subtract } from '../elementwise';
import { dot, kron, matmul, matrixPower, matvec, outer } from '../products';
import { MatrixShapeError, MatrixValueError } from '../errors';
import type { MatrixInput } from '../types';

describe('matrix elementwise arithmetic', () => {
    const A = [[1, 2, 3], [4, 5, 6]];
    const B = [[6, 5, 4], [3, 2, 1]];

    test.each([
        ['add', add, [[7, 7, 7], [7, 7, 7]], [[3, 4, 5], [6, 7, 8]]],
        ['subtract', subtract, [[-5, -3, -1], [1, 3, 5]], [[-1, 0, 1], [2, 3, 4]]],
        ['multiply', multiply, [[6, 10, 12], [12, 10, 6]], [[2, 4, 6], [8, 10, 12]]],
        ['divide', divide, [[1 / 6, 2 / 5, 3 / 4], [4 / 3, 5 / 2, 6]], [[0.5, 1, 1.5], [2, 2.5, 3]]],
    ] as const)('%s accepts matrices of the same shape and scalars', (_name, operation, matrixExpected, scalarExpected) => {
        expect(operation(A, B)).toEqual(matrixExpected);
        expect(operation(A, 2)).toEqual(scalarExpected);
    });

    test.each([add, subtract, multiply, divide])('%p rejects broadcasting and nonfinite scalars', (operation) => {
        expect(() => operation(A, [[1, 2, 3]])).toThrow(MatrixShapeError);
        expect(() => operation(A, [[1], [2]])).toThrow(MatrixShapeError);
        expect(() => operation(A, Infinity)).toThrow(MatrixValueError);
        expect(() => operation(A, NaN)).toThrow(MatrixValueError);
    });

    test('supports powers and common scalar transforms', () => {
        expect(pow([[-2, 0, 3]], 2)).toEqual([[4, 0, 9]]);
        expect(pow([[4, 9]], 0.5)).toEqual([[2, 3]]);
        expect(pow([[0, 2]], 0)).toEqual([[1, 1]]);
        expect(abs([[-2, 0, 3]])).toEqual([[2, 0, 3]]);
        expect(sqrt([[0, 4, 9]])).toEqual([[0, 2, 3]]);
        expect(exp([[0, 1]])).toEqual([[1, Math.E]]);
        expect(log([[1, Math.E]])).toEqual([[0, 1]]);
        expect(clip([[-3, 0, 2, 9]], 0, 2)).toEqual([[0, 0, 2, 2]]);
        expect(clip([[-3, 0, 9]], 2, 2)).toEqual([[2, 2, 2]]);
    });

    test.each([
        () => divide([[1]], 0),
        () => divide([[0]], -0),
        () => divide([[1, 2]], [[1, 0]]),
        () => sqrt([[-1]]),
        () => log([[0]]),
        () => log([[-1]]),
        () => pow([[-1]], 0.5),
        () => pow([[0]], -1),
        () => pow([[1]], Infinity),
        () => clip([[1]], 2, 1),
        () => clip([[1]], -Infinity, 1),
        () => clip([[1]], 0, NaN),
        () => add([[Number.MAX_VALUE]], Number.MAX_VALUE),
        () => subtract([[-Number.MAX_VALUE]], Number.MAX_VALUE),
        () => multiply([[Number.MAX_VALUE]], 2),
        () => divide([[Number.MAX_VALUE]], Number.MIN_VALUE),
        () => pow([[Number.MAX_VALUE]], 2),
        () => exp([[1000]]),
    ])('rejects domain errors and nonfinite results', (operation) => {
        expect(operation).toThrow(MatrixValueError);
    });

    test('allows finite underflow results', () => {
        expect(exp([[-1000]])).toEqual([[0]]);
        expect(multiply([[Number.MIN_VALUE]], 0.5)).toEqual([[0]]);
    });

    test('does not mutate inputs and returns independent rows', () => {
        const original = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, 4])]);
        const other = Object.freeze([Object.freeze([2, 4]), Object.freeze([6, 8])]);
        for (const operation of [add, subtract, multiply, divide]) {
            const result = operation(original, other);
            expect(result).not.toBe(original);
            expect(result[0]).not.toBe(original[0]);
            expect(result[0]).not.toBe(result[1]);
            result[0][0] = 999;
        }
        const result = abs(original);
        result[0][0] = 999;
        expect(original).toEqual([[1, 2], [3, 4]]);
        expect(other).toEqual([[2, 4], [6, 8]]);
    });

    test.each([
        { invalid: [] as number[][] },
        { invalid: [[]] },
        { invalid: [[1, 2], [3]] },
    ])('rejects invalid matrix shapes', ({ invalid }) => {
        expect(() => add(invalid, 1)).toThrow(MatrixShapeError);
        expect(() => abs(invalid)).toThrow(MatrixShapeError);
    });

    test.each([NaN, Infinity, -Infinity])('rejects nonfinite matrix entries: %p', (invalid) => {
        expect(() => add([[invalid]], 1)).toThrow(MatrixValueError);
        expect(() => add([[1]], [[invalid]])).toThrow(MatrixValueError);
        expect(() => abs([[invalid]])).toThrow(MatrixValueError);
    });
});

describe('matrix comparisons', () => {
    test('exact equality compares both shape and values', () => {
        expect(equal([[1, 2]], [[1, 2]])).toBe(true);
        expect(equal([[0]], [[-0]])).toBe(true);
        expect(equal([[1, 2]], [[1, 2 + Number.EPSILON * 2]])).toBe(false);
        expect(equal([[1, 2]], [[1], [2]])).toBe(false);
        expect(allClose([[1, 2]], [[1], [2]])).toBe(false);
    });

    test('uses documented absolute and relative tolerances', () => {
        expect(allClose([[1 + 1e-6, 1e-9]], [[1, 0]])).toBe(true);
        expect(allClose([[1.01]], [[1]])).toBe(false);
        expect(allClose([[1.125]], [[1]], { rtol: 0.125, atol: 0 })).toBe(true);
        expect(allClose([[1.125]], [[1]], { rtol: 0.124, atol: 0 })).toBe(false);
        expect(allClose([[0.125]], [[0]], { rtol: 0, atol: 0.125 })).toBe(true);
        expect(allClose([[1]], [[1 + Number.EPSILON]], { rtol: 0, atol: 0 })).toBe(false);
        expect(allClose([[1]], [[1]], { rtol: 0, atol: 0 })).toBe(true);
    });

    test('uses the second matrix as the relative-tolerance reference', () => {
        expect(allClose([[1]], [[2]], { rtol: 0.5, atol: 0 })).toBe(true);
        expect(allClose([[2]], [[1]], { rtol: 0.5, atol: 0 })).toBe(false);
    });

    test('handles extreme finite entries without Infinity <= Infinity false positives', () => {
        const max = Number.MAX_VALUE;
        expect(allClose([[max]], [[-max]], { rtol: 1.5, atol: 0 })).toBe(false);
        expect(allClose([[max]], [[-max]], { rtol: 2, atol: 0 })).toBe(true);
        expect(allClose([[max]], [[-max]], { rtol: 0, atol: max })).toBe(false);
    });

    test.each([{ rtol: -1 }, { atol: -1 }, { rtol: Infinity }, { atol: NaN }])('rejects invalid tolerances', (options) => {
        expect(() => allClose([[1]], [[1]], options)).toThrow(MatrixValueError);
    });

    test.each([equal, allClose])('validates both inputs, even if shapes differ', (compare) => {
        expect(() => compare([[1]], [[1, NaN]])).toThrow(MatrixValueError);
        expect(() => compare([[1]], [[1], []])).toThrow(MatrixShapeError);
    });
});

describe('matrix and vector products', () => {
    test('computes dot and outer products', () => {
        expect(dot([1, -2, 3], [4, 5, -6])).toBe(-24);
        expect(dot([2], [3])).toBe(6);
        expect(outer([1, -2], [3, 4, 5])).toEqual([[3, 4, 5], [-6, -8, -10]]);
    });

    test('computes rectangular matrix products and matrix-vector products', () => {
        const A = [[1, 2, 3], [4, 5, 6]];
        const B = [[7, 8], [9, 10], [11, 12]];
        expect(matmul(A, B)).toEqual([[58, 64], [139, 154]]);
        expect(matmul(B, A)).toEqual([[39, 54, 69], [49, 68, 87], [59, 82, 105]]);
        expect(matvec(A, [2, -1, 3])).toEqual([9, 21]);
        expect(matmul([[2]], [[3]])).toEqual([[6]]);
    });

    test('compensates cancellation error in product accumulation', () => {
        const values = [1e16, 1, -1e16];
        expect(dot(values, [1, 1, 1])).toBe(1);
        expect(matvec([values], [1, 1, 1])).toEqual([1]);
        expect(matmul([values], [[1], [1], [1]])).toEqual([[1]]);
    });

    test('satisfies dot/outer and transpose-product identities', () => {
        const a = [2, -3, 4];
        const b = [5, 1];
        const transpose = (M: MatrixInput) => M[0].map((_, j) => M.map((row) => row[j]));
        const A = [[1, 2, 3], [4, 5, 6]];
        const B = [[7, 8], [9, 10], [11, 12]];
        expect(matvec(outer(a, b), b)).toEqual(a.map((value) => value * dot(b, b)));
        expect(transpose(matmul(A, B))).toEqual(matmul(transpose(B), transpose(A)));
    });

    test.each([
        () => dot([1], [1, 2]),
        () => matvec([[1, 2]], [1]),
        () => matmul([[1, 2]], [[3], [4], [5]]),
        () => matmul([[1]], [[1, 2], [3, 4]]),
        () => dot([], []),
        () => outer([], [1]),
        () => matvec([[]], []),
        () => matmul([[1], []], [[1]]),
    ])('rejects incompatible or empty shapes', (operation) => {
        expect(operation).toThrow(MatrixShapeError);
    });

    test.each([
        () => dot([NaN], [1]),
        () => dot([1], [Infinity]),
        () => outer([1], [-Infinity]),
        () => matvec([[1]], [NaN]),
        () => matmul([[1]], [[Infinity]]),
        () => dot([Number.MAX_VALUE], [2]),
        () => dot([Number.MAX_VALUE, Number.MAX_VALUE], [1, 1]),
        () => outer([Number.MAX_VALUE], [2]),
        () => matvec([[Number.MAX_VALUE]], [2]),
        () => matmul([[Number.MAX_VALUE]], [[2]]),
    ])('rejects nonfinite entries and overflowing intermediate arithmetic', (operation) => {
        expect(operation).toThrow(MatrixValueError);
    });

    test('supports readonly inputs and returns fresh data', () => {
        const A = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, 4])]);
        const v = Object.freeze([1, 2]);
        expect(dot(v, v)).toBe(5);
        const result = matmul(A, A);
        result[0][0] = 999;
        const vectorResult = matvec(A, v);
        vectorResult[0] = 999;
        const outerResult = outer(v, v);
        outerResult[0][0] = 999;
        expect(A).toEqual([[1, 2], [3, 4]]);
        expect(v).toEqual([1, 2]);
        expect(result[1]).toEqual([15, 22]);
        expect(outerResult[1]).toEqual([2, 4]);
    });
});

describe('Kronecker products and integer matrix powers', () => {
    test('computes a rectangular Kronecker product with block ordering', () => {
        expect(kron([[1, 2, 3], [4, 5, 6]], [[0, 1], [2, 3]])).toEqual([
            [0, 1, 0, 2, 0, 3],
            [2, 3, 4, 6, 6, 9],
            [0, 4, 0, 5, 0, 6],
            [8, 12, 10, 15, 12, 18],
        ]);
        expect(kron([[1, 2], [3, 4]], [[0, 5, 6]])).toEqual([
            [0, 5, 6, 0, 10, 12],
            [0, 15, 18, 0, 20, 24],
        ]);
    });

    test('Kronecker products support scalar, identity and zero blocks', () => {
        expect(kron([[2]], [[1, 2], [3, 4]])).toEqual([[2, 4], [6, 8]]);
        expect(kron([[1, 0], [0, 1]], [[2, 3]])).toEqual([[2, 3, 0, 0], [0, 0, 2, 3]]);
        expect(kron([[0, 0]], [[1], [2]])).toEqual([[0, 0], [0, 0]]);
    });

    test('satisfies the mixed-product Kronecker identity', () => {
        const A = [[1, 2], [3, 4]];
        const B = [[2, 3]];
        const C = [[0, 1], [1, 0]];
        const D = [[4], [5]];
        expect(matmul(kron(A, B), kron(C, D))).toEqual(kron(matmul(A, C), matmul(B, D)));
    });

    test('matches known NumPy matrix_power values', () => {
        const A = [[1, 2], [3, 4]];
        expect(matrixPower(A, 2)).toEqual([[7, 10], [15, 22]]);
        expect(matrixPower(A, 3)).toEqual([[37, 54], [81, 118]]);
        expect(matrixPower(A, 5)).toEqual([[1069, 1558], [2337, 3406]]);
        expect(matrixPower([[3]], 4)).toEqual([[81]]);
    });

    test('zero powers are identities, including for singular and zero matrices', () => {
        expect(matrixPower([[1, 2], [2, 4]], 0)).toEqual([[1, 0], [0, 1]]);
        expect(matrixPower([[0, 0], [0, 0]], 0)).toEqual([[1, 0], [0, 1]]);
        expect(matrixPower([[0]], 0)).toEqual([[1]]);
        expect(matrixPower([[0, 0], [0, 0]], 4)).toEqual([[0, 0], [0, 0]]);
    });

    test('handles powers larger than 32-bit integers without truncation', () => {
        const swap = [[0, 1], [1, 0]];
        expect(matrixPower(swap, 2 ** 32)).toEqual([[1, 0], [0, 1]]);
        expect(matrixPower(swap, Number.MAX_SAFE_INTEGER)).toEqual(swap);
    });

    test('does not square the final factor unnecessarily', () => {
        expect(matrixPower([[Number.MAX_VALUE]], 1)).toEqual([[Number.MAX_VALUE]]);
        expect(matrixPower([[1e100]], 3)).toEqual([[1e300]]);
    });

    test.each([-1, 0.5, NaN, Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1])('rejects unsupported exponents: %p', (exponent) => {
        expect(() => matrixPower([[1]], exponent)).toThrow(MatrixValueError);
    });

    test.each([
        () => kron([], [[1]]),
        () => kron([[1]], [[]]),
        () => kron([[1], [2, 3]], [[1]]),
        () => matrixPower([[1, 2]], 0),
        () => matrixPower([], 0),
    ])('rejects invalid or incompatible shapes', (operation) => {
        expect(operation).toThrow(MatrixShapeError);
    });

    test.each([
        () => kron([[NaN]], [[1]]),
        () => kron([[1]], [[Infinity]]),
        () => kron([[Number.MAX_VALUE]], [[2]]),
        () => matrixPower([[NaN]], 0),
        () => matrixPower([[Infinity]], 1),
        () => matrixPower([[Number.MAX_VALUE]], 2),
    ])('rejects nonfinite inputs and overflow', (operation) => {
        expect(operation).toThrow(MatrixValueError);
    });

    test('preserves readonly inputs and returns independent arrays for every power', () => {
        const A = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, 4])]);
        for (const exponent of [0, 1, 2]) {
            const result = matrixPower(A, exponent);
            const otherRow = [...result[1]];
            expect(result).not.toBe(A);
            expect(result[0]).not.toBe(A[0]);
            result[0][0] = 999;
            expect(result[1]).toEqual(otherRow);
        }
        const result = kron([[1], [1]], A);
        result[0][0] = 999;
        expect(result[2]).toEqual([1, 2]);
        expect(A).toEqual([[1, 2], [3, 4]]);
    });
});
