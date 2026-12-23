import * as M from '../index';

function close(A: number[][], B: number[][], tolerance = 1e-11): void {
    expect(M.shape(A)).toEqual(M.shape(B));
    for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) {
        expect(Number.isFinite(A[i][j])).toBe(true);
        expect(Math.abs(A[i][j] - B[i][j])).toBeLessThanOrEqual(tolerance * Math.max(1, Math.abs(B[i][j])));
    }
}

describe('LU-derived solving and determinants', () => {
    const A = Object.freeze([Object.freeze([0, 2, 1]), Object.freeze([1, -2, -3]), Object.freeze([3, -1, 2])]);
    const B = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, -1]), Object.freeze([2, 4])]);

    test('pivoted square solve handles vector and multiple RHS without mutation', () => {
        const X = M.solve(A, B);
        close(M.matmul(A, X), B.map(row => [...row]));
        close([M.solve(A, [1, 3, 2])], [X.map(row => row[0])]);
        expect(A[0]).toEqual([0, 2, 1]);
        expect(B[0]).toEqual([1, 2]);
        close(M.matmul(A, M.inv(A)), M.eye(3));
        close(M.matmul(M.inv(A), A), M.eye(3));
    });

    test.each([1e-200, 1e200])('solve/inverse are scale-aware at %s', scale => {
        close([M.solve([[scale, 0], [0, scale]], [scale, 2 * scale])], [[1, 2]]);
        const inverse = M.inv([[scale, 0], [0, scale]]);
        expect(inverse[0][0] * scale).toBeCloseTo(1, 12);
        expect(inverse[1][1] * scale).toBeCloseTo(1, 12);
    });

    test('RHS or forward substitution can overflow without the solution overflowing', () => {
        close([M.solve([[1e-308, 1e-308], [1e-308, -1e-308]], [2, 0])], [[1e308, 1e308]]);
        close([M.solve([[1, 1], [1, -1]], [1e308, -1e308])], [[0, 1e308]]);
    });

    test('rcond=0 retains all nonzero pivots, even when their ratio underflows', () => {
        close([M.solve([[1e200, 1e-200], [0, 1e-200]], [1e200, 1e-200], {rcond: 0})], [[1, 1]]);
        close([M.solve([[1e200, 1e-200], [1e200, -1e-200]], [2, 0], {rcond: 0})], [[1e-200, 1e200]]);
    });

    test('singular and near-singular solves throw the specific compatible error class', () => {
        expect(() => M.solve([[1, 2], [2, 4]], [1, 2])).toThrow(M.MatrixSingularError);
        expect(() => M.inv([[0]])).toThrow(M.MatrixSingularError);
        expect(() => M.solve([[1, 1], [1, 1 + Number.EPSILON]], [2, 2])).toThrow(M.MatrixSingularError);
        expect(M.solve([[1, 1], [1, 1 + Number.EPSILON]], [2, 2], {rcond: 0})).toEqual([2, 0]);
        expect(new M.MatrixSingularError()).toBeInstanceOf(M.MatrixValueError);
        expect(new M.MatrixConvergenceError()).toBeInstanceOf(RangeError);
    });

    test('determinant parity, singular input and log magnitude', () => {
        expect(M.det([[0, 1], [1, 0]])).toBe(-1);
        expect(M.det([[7]])).toBe(7);
        expect(M.det([[1, 2], [2, 4]])).toBe(0);
        expect(M.slogdet([[1, 2], [2, 4]])).toEqual({sign: 0, logAbsDet: -Infinity});
        expect(M.slogdet([[0, 1], [1, 0]])).toEqual({sign: -1, logAbsDet: 0});
    });

    test('determinant avoids intermediate overflow/underflow and normalization precision loss', () => {
        expect(M.det([[1e200, 0], [0, 1e-200]])).toBeCloseTo(1, 14);
        expect(M.det([[1e200, 1e-200], [1e200, -1e-200]])).toBeCloseTo(-2, 14);
        expect(M.det([[1e308, 1e-15], [1e308, 2e-15]]) / 1e293).toBeCloseTo(1, 14);
        expect(M.slogdet([[1e200, 0], [0, 1e200]]).logAbsDet).toBeCloseTo(400 * Math.log(10), 10);
        expect(M.det([[1e-200, 0], [0, 1e-200]])).toBe(0);
        expect(() => M.det([[1e200, 0], [0, 1e200]])).toThrow(M.MatrixValueError);
        expect(M.slogdet([[1e-200, 0], [0, 1e-200]]).sign).toBe(1);
    });

    test.each([M.inv, M.det, M.slogdet])('rejects rectangular/invalid inputs (%p)', fn => {
        expect(() => fn([[1, 2]])).toThrow(M.MatrixShapeError);
        expect(() => fn([])).toThrow(M.MatrixShapeError);
        expect(() => fn([[Infinity]])).toThrow(M.MatrixValueError);
    });
});

describe('SVD-derived minimum-norm solutions and diagnostics', () => {
    test('wide system returns the minimum-norm solution', () => {
        const A = [[1, 0, 1], [0, 1, 1]], b = [1, 1];
        const result = M.lstsq(A, b);
        close([result.solution], [[1 / 3, 1 / 3, 2 / 3]]);
        expect(result.rank).toBe(2);
        expect(result.residuals).toEqual([]);
        close([M.matvec(A, result.solution)], [b]);
        // Every other exact solution adds a multiple of [-1,-1,1].
        expect(M.dot(result.solution, [-1, -1, 1])).toBeCloseTo(0, 12);
    });

    test('rank-deficient and zero matrices have finite minimum-norm fits', () => {
        const A = [[1, 2], [2, 4], [3, 6]];
        const fit = M.lstsq(A, [1, 2, 3]);
        close([fit.solution], [[0.2, 0.4]]);
        expect(fit.rank).toBe(1);
        expect(fit.residuals).toEqual([]);
        expect(M.pinv(M.zeros(3, 2))).toEqual(M.zeros(2, 3));
        expect(M.lstsq(M.zeros(3, 2), [1, 2, 3]).solution).toEqual([0, 0]);
    });

    test('multiple RHS have distinct residuals and vector RHS keeps vector shape', () => {
        const A = [[1], [1], [1]], B = [[1, 1], [2, 3], [3, 5]];
        const fit = M.lstsq(A, B);
        close(fit.solution, [[2, 3]]);
        close([fit.residuals], [[2, 8]]);
        close([M.lstsq(A, [1, 2, 3]).residuals], [[2]]);
        expect(M.lstsq([[1, 0], [0, 1]], [1, 2]).residuals).toEqual([]);
    });

    test('pseudoinverse satisfies all four Moore-Penrose identities', () => {
        for (const A of [[[1, 2], [2, 4], [3, 6]], [[1, 0, 2], [0, 1, 3]]]) {
            const P = M.pinv(A), AP = M.matmul(A, P), PA = M.matmul(P, A);
            close(M.matmul(AP, A), A);
            close(M.matmul(PA, P), P);
            close(M.transpose(AP), AP);
            close(M.transpose(PA), PA);
        }
    });

    test('rcond is explicit and consistent between lstsq, pinv and matrixRank', () => {
        const A = [[1, 0], [0, 1e-8]];
        expect(M.matrixRank(A)).toBe(2);
        expect(M.matrixRank(A, {rcond: 1e-6})).toBe(1);
        expect(M.lstsq(A, [1, 1], {rcond: 1e-6}).rank).toBe(1);
        expect(M.pinv(A, {rcond: 1e-6})[1][1]).toBe(0);
        expect(M.cond(A)).toBeCloseTo(1e8, 3);
        expect(M.cond([[1, 0], [0, 0]])).toBe(Infinity);
        expect(M.cond([[0]])).toBe(Infinity);
    });

    test('rcond=0 preserves mixed-scale independent components and exponent-safe terms', () => {
        const A = [[1e200, 0], [0, 1e-200]];
        expect(M.matrixRank(A, {rcond: 0})).toBe(2);
        const P = M.pinv(A, {rcond: 0});
        expect(P[0][0] * 1e200).toBeCloseTo(1, 12);
        expect(P[1][1] * 1e-200).toBeCloseTo(1, 12);
        close([M.lstsq(A, [1e200, 1e-200], {rcond: 0}).solution], [[1, 1]]);
        close([M.lstsq([[0.5, 0.5], [0.4, -0.4]], [1.6e308, 0]).solution], [[1.6e308, 1.6e308]]);
    });

    test('finite-output contract also covers overflowing residual sums', () => {
        expect(() => M.lstsq([[1], [1]], [1e200, -1e200])).toThrow(M.MatrixValueError);
        expect(() => M.pinv([[Number.MIN_VALUE]])).toThrow(M.MatrixValueError);
    });

    test('spectral nonconvergence propagates instead of returning a partial fit', () => {
        const A = [[1, 2, 3], [4, 2, 7], [2, 9, 1], [8, 3, 2]];
        expect(() => M.lstsq(A, [1, 2, 3, 4], {maxSweeps: 1, tol: 1e-16})).toThrow(M.MatrixConvergenceError);
        expect(() => M.pinv(A, {maxSweeps: 1, tol: 1e-16})).toThrow(M.MatrixConvergenceError);
    });
});

describe('solver validation and ownership', () => {
    test.each([NaN, Infinity, -1, null, '0'])('rejects invalid rcond %p', rcond => {
        const options = {rcond} as any;
        for (const fn of [M.inv, M.pinv, M.matrixRank]) expect(() => fn([[1]], options)).toThrow(M.MatrixValueError);
        expect(() => M.solve([[1]], [1], options)).toThrow(M.MatrixValueError);
        expect(() => M.lstsq([[1]], [1], options)).toThrow(M.MatrixValueError);
    });

    test.each([
        { b: [] }, { b: [1] }, { b: [1, 2, 3] }, { b: [[1]] }, { b: [[1, 2], [3]] }, { b: null },
    ])('rejects incompatible RHS $b', ({ b }) => {
        expect(() => M.solve([[1, 0], [0, 1]], b as any)).toThrow(M.MatrixShapeError);
        expect(() => M.lstsq([[1, 0], [0, 1]], b as any)).toThrow(M.MatrixShapeError);
    });

    test('rejects nonfinite RHS and leaves readonly data untouched', () => {
        expect(() => M.solve([[1]], [NaN])).toThrow(M.MatrixValueError);
        expect(() => M.lstsq([[1]], [[Infinity]])).toThrow(M.MatrixValueError);
        const A = Object.freeze([Object.freeze([1, 2]), Object.freeze([3, 5]), Object.freeze([2, -1])]);
        const b = Object.freeze([1, 2, 3]);
        M.lstsq(A, b);
        M.pinv(A);
        expect(A[0]).toEqual([1, 2]);
        expect(b).toEqual([1, 2, 3]);
    });
});
