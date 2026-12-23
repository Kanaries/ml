import { eigh, svd } from '../spectral';
import { MatrixConvergenceError, MatrixShapeError, MatrixValueError } from '../errors';
import { matmul } from '../products';
import { transpose } from '../manipulation';
import { eye } from '../creation';
import type { MatrixInput } from '../types';

function expectMatrixNear(actual: MatrixInput, expected: MatrixInput, tolerance = 2e-12): void {
    expect(actual.length).toBe(expected.length);
    for (let i = 0; i < actual.length; i++) {
        expect(actual[i].length).toBe(expected[i].length);
        for (let j = 0; j < actual[i].length; j++) {
            expect(Number.isFinite(actual[i][j])).toBe(true);
            expect(Math.abs(actual[i][j] - expected[i][j])).toBeLessThanOrEqual(tolerance);
        }
    }
}

function verifySVD(A: MatrixInput, tolerance = 2e-12): ReturnType<typeof svd> {
    const { U, S, Vt } = svd(A);
    const k = Math.min(A.length, A[0].length);
    expect(U.length).toBe(A.length);
    expect(U[0].length).toBe(k);
    expect(Vt.length).toBe(k);
    expect(Vt[0].length).toBe(A[0].length);
    expect(S.length).toBe(k);
    expect(S.every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
    expect(S).toEqual([...S].sort((a, b) => b - a));
    expectMatrixNear(matmul(transpose(U), U), eye(k), tolerance);
    expectMatrixNear(matmul(Vt, transpose(Vt)), eye(k), tolerance);
    const scale = Math.max(...A.flat().map(Math.abs)) || 1;
    const reconstructed = matmul(U.map((row) => row.map((value, j) => value * (S[j] / scale))), Vt);
    expectMatrixNear(reconstructed, A.map((row) => row.map((value) => value / scale)), tolerance);
    return { U, S, Vt };
}

function verifyEigh(A: MatrixInput, tolerance = 2e-12): ReturnType<typeof eigh> {
    const result = eigh(A);
    const { values, vectors } = result;
    expect(values).toEqual([...values].sort((a, b) => a - b));
    expect(values.every(Number.isFinite)).toBe(true);
    expectMatrixNear(matmul(transpose(vectors), vectors), eye(A.length), tolerance);
    const scale = Math.max(...A.flat().map(Math.abs)) || 1;
    const scaled = A.map((row) => row.map((value) => value / scale));
    expectMatrixNear(
        matmul(scaled, vectors),
        vectors.map((row) => row.map((value, j) => value * (values[j] / scale))),
        tolerance,
    );
    expectMatrixNear(
        matmul(vectors.map((row) => row.map((value, j) => value * (values[j] / scale))), transpose(vectors)),
        scaled,
        tolerance,
    );
    return result;
}

describe('reduced singular value decomposition', () => {
    test.each([
        { name: 'square', A: [[1, 2, 3], [4, 5, 7], [2, -3, 1]] },
        { name: 'tall', A: [[1, 2], [3, -4], [5, 8], [0, -2]] },
        { name: 'wide', A: [[1, 2, -3, 4], [5, 0, 1, -2]] },
        { name: 'single row', A: [[-3, 4, 12]] },
        { name: 'single column', A: [[3], [-4], [12]] },
        { name: 'scalar', A: [[-7]] },
        { name: 'zero scalar', A: [[0]] },
        { name: 'tall zero', A: [[0, 0], [0, 0], [0, 0]] },
        { name: 'wide zero', A: [[0, 0, 0], [0, 0, 0]] },
        { name: 'rank one', A: [[1, 2, 3], [2, 4, 6], [3, 6, 9]] },
        { name: 'rank two', A: [[1, 2, 3], [4, 5, 9], [-2, 1, -1], [0, 3, 3]] },
        { name: 'wide deficient', A: [[1, 2, 3, 4], [2, 4, 6, 8], [0, 0, 0, 0]] },
        { name: 'interspersed zero columns', A: [[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]] },
        { name: 'repeated singular values', A: [[0, -2, 0], [2, 0, 0], [0, 0, -2]] },
        { name: 'clustered singular values', A: [[1, 1e-10, 0], [1e-10, 1, 1e-12], [0, 1e-12, 1]] },
    ])('reconstructs $name and returns orthonormal factors', ({ A }) => {
        verifySVD(A);
    });

    test.each([1e-200, 1, 1e200])('is stable under uniform scaling by %p', (scale) => {
        const A = [[1, 2, -3], [4, -5, 6], [7, 8, -9], [-2, 1, 4]];
        const reference = svd(A);
        const result = verifySVD(A.map((row) => row.map((value) => value * scale)));
        result.S.forEach((value, i) => expect(value / scale).toBeCloseTo(reference.S[i], 10));
    });

    test('preserves small positive singular values without applying a rank threshold', () => {
        expect(svd([[1, 0, 0], [0, 1e-18, 0], [0, 0, 1e-200]]).S).toEqual([1, 1e-18, 1e-200]);
        expect(svd([[1e200, 0], [0, 1e-200]]).S).toEqual([1e200, 1e-200]);
        verifySVD([[1e200, 1e-200], [0, 1e-200], [0, 0]]);
    });

    test('keeps subnormal norms and unit singular vectors independently', () => {
        const hundred = svd(Array.from({ length: 100 }, () => [Number.MIN_VALUE]));
        expect(hundred.S).toEqual([10 * Number.MIN_VALUE]);
        expectMatrixNear(matmul(transpose(hundred.U), hundred.U), [[1]]);
        for (const A of [
            [[Number.MIN_VALUE], [Number.MIN_VALUE]],
            [[1e200, 0], [0, Number.MIN_VALUE], [0, Number.MIN_VALUE]],
            [[1e200, Number.MIN_VALUE], [0, Number.MIN_VALUE]],
        ]) {
            const { U, S, Vt } = svd(A);
            expect(S[S.length - 1]).toBe(Number.MIN_VALUE);
            expectMatrixNear(matmul(transpose(U), U), eye(S.length));
            expectMatrixNear(matmul(Vt, transpose(Vt)), eye(S.length));
        }
    });

    test('reconstructs a moderate dense matrix and a nontrivial low-rank matrix', () => {
        const A = Array.from({ length: 24 }, (_, i) => Array.from({ length: 17 }, (_, j) => Math.sin(i * 19 + j * 7 + i * j)));
        verifySVD(A, 1e-11);
        const left = A.map((row) => row.slice(0, 4));
        verifySVD(matmul(left, A.slice(0, 4)), 1e-11);
    });

    test('rejects a nonrepresentable singular value', () => {
        expect(() => svd([[Number.MAX_VALUE], [Number.MAX_VALUE]])).toThrow(MatrixValueError);
    });

    test('reports exhaustion rather than returning unconverged vectors', () => {
        const A = [[1, 2, 4], [3, 7, 6], [8, 5, 9], [2, 4, 1]];
        expect(() => svd(A, { maxSweeps: 1 })).toThrow(MatrixConvergenceError);
        verifySVD(A);
    });
});

describe('real symmetric eigenvalue decomposition', () => {
    test.each([
        { name: 'indefinite diagonal', A: [[1, 0], [0, -1]] },
        { name: 'equal diagonal', A: [[2, 1], [1, 2]] },
        { name: 'symmetric indefinite', A: [[4, 1, 2], [1, -3, 1], [2, 1, 0]] },
        { name: 'repeated spectrum', A: [[3, 0, 0], [0, 3, 0], [0, 0, 1]] },
        { name: 'rank one', A: [[1, 2, 3], [2, 4, 6], [3, 6, 9]] },
        { name: 'zero', A: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] },
        { name: 'scalar', A: [[-5]] },
    ])('reconstructs $name with orthonormal eigenvectors as columns', ({ A }) => {
        verifyEigh(A);
    });

    test('sorts signed eigenvalues in ascending order', () => {
        expect(eigh([[1, 0], [0, -1]]).values).toEqual([-1, 1]);
        expect(eigh([[0, 1], [1, 0]]).values).toEqual([-1, 1]);
        expect(eigh([[2, 1], [1, 2]]).values).toEqual([1, 3]);
    });

    test.each([1e-200, 1, 1e200])('is stable under uniform scaling by %p', (scale) => {
        const A = [[4, 1, -2], [1, 3, 1], [-2, 1, -5]];
        const reference = eigh(A);
        const result = verifyEigh(A.map((row) => row.map((value) => value * scale)));
        result.values.forEach((value, i) => expect(value / scale).toBeCloseTo(reference.values[i], 10));
    });

    test('accepts and averages only asymmetry within the relative tolerance', () => {
        const A = [[2, 1 + 1e-13], [1, 3]];
        const result = eigh(A);
        expectMatrixNear(
            matmul(result.vectors.map((row) => row.map((v, j) => v * result.values[j])), transpose(result.vectors)),
            [[2, 1 + 5e-14], [1 + 5e-14, 3]],
        );
        expect(() => eigh(A, { symmetryTolerance: 0 })).toThrow(MatrixValueError);
        expect(() => eigh([[2, 1], [1.001, 3]])).toThrow(MatrixValueError);
        expect(() => eigh([[2e-200, 1e-200], [1.001e-200, 3e-200]])).toThrow(MatrixValueError);
        expect(() => eigh([[1e308, 1e308], [-1e308, 1e308]])).toThrow(MatrixValueError);
    });

    test('preserves representable tiny diagonal eigenvalues beside large entries', () => {
        expect(eigh([[1e200, 0], [0, 1e-200]]).values).toEqual([1e-200, 1e200]);
        expect(eigh([[Number.MIN_VALUE]]).values).toEqual([Number.MIN_VALUE]);
        expect(eigh([[Number.MIN_VALUE, 0], [0, -Number.MIN_VALUE]]).values).toEqual([-Number.MIN_VALUE, Number.MIN_VALUE]);
    });

    test('uses both triangles even when one contains an invalid value', () => {
        expect(() => eigh([[1, 0], [NaN, 2]])).toThrow(MatrixValueError);
        expect(() => eigh([[1, Infinity], [0, 2]])).toThrow(MatrixValueError);
    });

    test('reports exhaustion and eigenvalue overflow explicitly', () => {
        expect(() => eigh([[4, 1, 2], [1, 3, 1], [2, 1, 5]], { maxSweeps: 1 })).toThrow(MatrixConvergenceError);
        expect(() => eigh([[1e308, 1e308], [1e308, 1e308]])).toThrow(MatrixValueError);
    });

    test.each([-1, NaN, Infinity, null, "0"])('rejects invalid symmetryTolerance %p', (symmetryTolerance) => {
        expect(() => eigh([[1]], { symmetryTolerance: symmetryTolerance as number })).toThrow(MatrixValueError);
    });

    test('rejects rectangular inputs', () => {
        expect(() => eigh([[1, 2, 3], [4, 5, 6]])).toThrow(MatrixShapeError);
    });
});

describe.each([['svd', svd], ['eigh', eigh]] as const)('%s input contract', (_name, factorize) => {
    test.each([{ A: [] }, { A: [[]] }, { A: [[1], [2, 3]] }])('rejects empty or ragged input $A', ({ A }) => {
        expect(() => factorize(A as number[][])).toThrow(MatrixShapeError);
    });

    test.each([NaN, Infinity, -Infinity])('rejects nonfinite entries %p', (value) => {
        expect(() => factorize([[value]])).toThrow(MatrixValueError);
    });

    test.each([0, -1, NaN, Infinity, null, "1"])('rejects invalid tol %p', (tol) => {
        expect(() => factorize([[1]], { tol: tol as number })).toThrow(MatrixValueError);
    });

    test.each([0, -1, 1.5, Infinity, NaN, Number.MAX_SAFE_INTEGER + 1, null, "10"])('rejects invalid maxSweeps %p', (maxSweeps) => {
        expect(() => factorize([[1]], { maxSweeps: maxSweeps as number })).toThrow(MatrixValueError);
    });

    test.each([{ options: null }, { options: [] }, { options: 42 }])('rejects invalid option objects $options', ({ options }) => {
        expect(() => factorize([[1]], options as never)).toThrow(MatrixValueError);
    });

    test('accepts readonly input and does not alias or mutate it', () => {
        const A = Object.freeze([Object.freeze([4, 1]), Object.freeze([1, 3])]);
        const result = factorize(A);
        const output = 'U' in result ? result.U : result.vectors;
        expect(output).not.toBe(A);
        expect(output[0]).not.toBe(A[0]);
        const secondRow = [...output[1]];
        output[0][0] = 999;
        expect(output[1]).toEqual(secondRow);
        expect(A).toEqual([[4, 1], [1, 3]]);
    });
});
