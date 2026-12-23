import { cholesky, lu, qr } from '../factorizations';
import { MatrixShapeError, MatrixValueError } from '../errors';
import { matmul } from '../products';
import { transpose } from '../manipulation';
import { eye } from '../creation';

function expectClose(actual: number[][], expected: number[][], tolerance = 2e-13): void {
    expect(actual.length).toBe(expected.length);
    const scale = Math.max(...expected.flat().map(Math.abs)) || 1;
    for (let i = 0; i < expected.length; i++) {
        expect(actual[i].length).toBe(expected[i].length);
        for (let j = 0; j < expected[i].length; j++) {
            expect(Number.isFinite(actual[i][j])).toBe(true);
            expect(Math.abs(actual[i][j] / scale - expected[i][j] / scale)).toBeLessThanOrEqual(tolerance);
        }
    }
}

const matrices = [
    { name: 'square with row swaps', A: [[0, 2, 4], [1, 2, 3], [5, -1, 2]] },
    { name: 'tall', A: [[1, 2], [-5, 3], [0, 2], [2, 8]] },
    { name: 'wide', A: [[1, 2, -5, 8], [4, -3, 2, 1]] },
    { name: 'rank deficient', A: [[1, 2, 3], [2, 4, 6], [0, 0, 0]] },
    { name: 'zero leading column', A: [[0, 1, 2], [0, 3, 4], [0, 2, 0], [0, 5, 4]] },
    { name: 'zero matrix', A: [[0, 0, 0], [0, 0, 0]] },
    { name: 'scalar', A: [[-3]] },
    { name: 'column vector', A: [[1], [3], [-2]] },
    { name: 'row vector', A: [[1, -2, 4]] },
];

describe('LU with row partial pivoting', () => {
    test.each(matrices)('reconstructs $name with triangular factors', ({ A }) => {
        const { L, U, permutation, sign } = lu(A);
        const k = Math.min(A.length, A[0].length);
        expect(L.length).toBe(A.length);
        expect(L[0].length).toBe(k);
        expect(U.length).toBe(k);
        expect(U[0].length).toBe(A[0].length);
        expectClose(matmul(L, U), permutation.map(i => A[i]));
        let inversions = 0;
        for (let i = 0; i < permutation.length; i++) {
            for (let j = i + 1; j < permutation.length; j++) {
                if (permutation[i] > permutation[j]) inversions++;
            }
        }
        expect(sign).toBe(inversions % 2 === 0 ? 1 : -1);
        expect([...permutation].sort((a, b) => a - b)).toEqual(A.map((_, i) => i));
        L.forEach((row, i) => row.forEach((value, j) => {
            if (i === j) expect(value).toBe(1);
            if (i < j) expect(value).toBe(0);
            if (i > j) expect(Math.abs(value)).toBeLessThanOrEqual(1);
        }));
        U.forEach((row, i) => row.forEach((value, j) => {
            if (i > j) expect(value).toBe(0);
        }));
    });

    test.each([1e-200, 1e200])('preserves reconstruction at scale %p', scale => {
        const A = [[1, 2, 3], [3, 2, 1], [2, 5, 7]].map(row => row.map(v => v * scale));
        const { L, U, permutation } = lu(A);
        expectClose(matmul(L, U), permutation.map(i => A[i]));
    });

    test('preserves mixed diagonal scales', () => {
        const A = [[1e200, 0], [0, 1e-200]];
        expect(lu(A).U).toEqual(A);
    });

    test('reports unrepresentable elimination results', () => {
        expect(() => lu([[1e308, 1e308], [1e308, -1e308]])).toThrow(MatrixValueError);
    });
});

describe('Householder QR', () => {
    describe.each(['reduced', 'complete'] as const)('%s mode', mode => {
        test.each(matrices)('reconstructs $name and has orthonormal Q columns', ({ A }) => {
            const { Q, R } = qr(A, { mode });
            const k = mode === 'complete' ? A.length : Math.min(A.length, A[0].length);
            expect(Q.length).toBe(A.length);
            expect(Q[0].length).toBe(k);
            expect(R.length).toBe(k);
            expect(R[0].length).toBe(A[0].length);
            expectClose(matmul(Q, R), A);
            expectClose(matmul(transpose(Q), Q), eye(k));
            R.forEach((row, i) => row.forEach((value, j) => {
                if (i > j) expect(value).toBe(0);
            }));
        });
    });

    test('defaults to reduced mode', () => {
        const A = [[1, 2], [3, 4], [5, 6]];
        expect(qr(A)).toEqual(qr(A, { mode: 'reduced' }));
    });

    test.each([1e-200, 1e200])('preserves reconstruction at scale %p', scale => {
        const A = [[1, 2], [3, -1], [2, 7]].map(row => row.map(v => v * scale));
        const { Q, R } = qr(A);
        expectClose(matmul(Q, R), A);
        expectClose(matmul(transpose(Q), Q), eye(2));
    });

    test('preserves small columns alongside large ones', () => {
        const { Q, R } = qr([[1e200, 0], [0, 1e-200]]);
        expect(Math.abs(R[0][0])).toBe(1e200);
        expect(Math.abs(R[1][1])).toBe(1e-200);
        expectClose(matmul(transpose(Q), Q), eye(2));
    });

    test('does not overflow a reflector dot product for finite R', () => {
        const A = [[1e308, 1e308], [0, 1]];
        const { Q, R } = qr(A);
        expectClose(matmul(Q, R), A);
        expectClose(matmul(transpose(Q), Q), eye(2));
    });

    test('rejects a norm that cannot be represented', () => {
        expect(() => qr([[Number.MAX_VALUE], [Number.MAX_VALUE]])).toThrow(MatrixValueError);
    });

    test.each([null, 4, [], { mode: 'raw' }, { mode: null }].map(options => ({ options })))('rejects bad options $options', ({ options }) => {
        expect(() => qr([[1]], options as any)).toThrow(MatrixValueError);
    });
});

describe('Cholesky', () => {
    test.each([
        [[4, 12, -16], [12, 37, -43], [-16, -43, 98]],
        [[1]],
        [[2, -1], [-1, 2]],
        [[1, 0.999999], [0.999999, 1]],
    ].map(A => ({ A })))('reconstructs positive definite input $A', ({ A }) => {
        const L = cholesky(A);
        expectClose(matmul(L, transpose(L)), A);
        L.forEach((row, i) => row.forEach((value, j) => {
            if (i === j) expect(value).toBeGreaterThan(0);
            if (i < j) expect(value).toBe(0);
        }));
    });

    test.each([1e-200, 1e200])('factors SPD input at scale %p', scale => {
        const A = [[4, 1], [1, 3]].map(row => row.map(v => v * scale));
        const L = cholesky(A);
        expectClose(matmul(L, transpose(L)), A);
    });

    test('retains mixed scales without imposing an absolute pivot cutoff', () => {
        const L = cholesky([[1e200, 0], [0, 1e-200]]);
        expect(L).toEqual([[1e100, 0], [0, 1e-100]]);
        expect(cholesky([[Number.MIN_VALUE]])[0][0]).toBe(Math.sqrt(Number.MIN_VALUE));
    });

    test('equilibrates a mixed-scale SPD matrix with a meaningful off diagonal', () => {
        const L = cholesky([[1e200, 0.5], [0.5, 1e-200]]);
        expect(L[1][0] / 1e-100).toBeCloseTo(0.5, 14);
        expect(L[1][1] / 1e-100).toBeCloseTo(Math.sqrt(0.75), 14);
    });

    test('symmetrizes asymmetry within relative tolerance', () => {
        const A = [[4, 1 + 2e-13], [1, 3]];
        const L = cholesky(A);
        expectClose(matmul(L, transpose(L)), [[4, 1 + 1e-13], [1 + 1e-13, 3]], 2e-15);
        expect(() => cholesky(A, { symmetryTolerance: 0 })).toThrow(MatrixValueError);
    });

    test.each([1e-200, 1, 1e200])('symmetry tolerance is relative at scale %p', scale => {
        const A = [[4, 1.02], [1, 3]].map(row => row.map(v => v * scale));
        expect(() => cholesky(A)).toThrow(MatrixValueError);
        const L = cholesky(A, { symmetryTolerance: 0.01 });
        expectClose(matmul(L, transpose(L)), [[4, 1.01], [1.01, 3]].map(row => row.map(v => v * scale)));
    });

    test.each([
        [[0]],
        [[-1]],
        [[1, 1], [1, 1]],
        [[1, 2], [2, 1]],
        [[1, 0], [3, 1]],
        [[1, 3], [0, 1]],
    ].map(A => ({ A })))('rejects nonpositive definite or asymmetric input $A', ({ A }) => {
        expect(() => cholesky(A)).toThrow(MatrixValueError);
    });

    test.each([null, 4, [], { symmetryTolerance: -1 }, { symmetryTolerance: NaN }, { symmetryTolerance: Infinity },
        { symmetryTolerance: null }].map(options => ({ options })))('rejects bad options $options', ({ options }) => {
        expect(() => cholesky([[1]], options as any)).toThrow(MatrixValueError);
    });

    test('requires a square matrix', () => {
        expect(() => cholesky([[1, 2]])).toThrow(MatrixShapeError);
    });
});

describe.each([lu, qr, cholesky])('%p validation and ownership', factor => {
    test.each([[], [[]], [[1, 2], [3]]].map(A => ({ A })))('rejects invalid shape $A', ({ A }) => {
        expect(() => factor(A)).toThrow(MatrixShapeError);
    });
    test.each([NaN, Infinity, -Infinity])('rejects nonfinite value %p', value => {
        expect(() => factor([[value]])).toThrow(MatrixValueError);
    });
    test('accepts frozen readonly input without mutation or output aliases', () => {
        const A = Object.freeze([Object.freeze([4, 1]), Object.freeze([1, 3])]);
        const result = factor(A);
        const factors = Array.isArray(result) ? [result] : 'L' in result ? [result.L, result.U] : [result.Q, result.R];
        factors.forEach(output => output.forEach(row => {
            expect(A.some(inputRow => row === inputRow)).toBe(false);
            expect(output.filter(otherRow => otherRow === row).length).toBe(1);
            row[0] = 123;
        }));
        expect(A).toEqual([[4, 1], [1, 3]]);
    });
});
