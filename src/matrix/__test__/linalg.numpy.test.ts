import * as M from '../index';
import fixtures from '../../../test_data/matrix_linalg.json';

// Compare scaled errors, including tiny/huge values; no fixed absolute tolerance
// that would accidentally accept an all-zero result for a tiny matrix.
function close(actual: number[][], expected: number[][], tolerance = 1e-9): void {
    expect(M.shape(actual)).toEqual(M.shape(expected));
    const scale = Math.max(...expected.flat().map(Math.abs));
    for (let i = 0; i < expected.length; i++) for (let j = 0; j < expected[0].length; j++) {
        expect(Number.isFinite(actual[i][j])).toBe(true);
        if (scale === 0) expect(Math.abs(actual[i][j])).toBeLessThan(1e-12);
        else expect(Math.abs(actual[i][j] / scale - expected[i][j] / scale)).toBeLessThan(tolerance);
    }
}

describe('NumPy decomposition and solver reference fixtures', () => {
    test.each(fixtures.cases)('$name', c => {
        const tolerance = c.name === 'ill_conditioned' ? 1e-6 : 1e-9;
        const factor = M.svd(c.A);
        close([factor.S], [c.singularValues], tolerance);
        close(M.matmul(M.matmul(factor.U, M.diag(factor.S)), factor.Vt), c.A, tolerance);
        const result = M.lstsq(c.A, c.B);
        expect(result.rank).toBe(c.rank);
        close(result.solution, c.solution, tolerance);
        expect(result.residuals.length).toBe(c.residuals.length);
        result.residuals.forEach((value, i) => expect(Math.abs(value - c.residuals[i])).toBeLessThan(1e-6 * Math.max(1, c.residuals[i])));
        close(M.pinv(c.A), c.pinv, tolerance);
        expect(M.matrixRank(c.A)).toBe(c.rank);
        const {Q, R} = M.qr(c.A);
        close(M.matmul(Q, R), c.A);
        close(M.matmul(M.transpose(Q), Q), M.eye(Q[0].length));
        if ('det' in c) {
            expect(M.det(c.A)).toBeCloseTo(c.det, 8);
            expect(M.slogdet(c.A).sign).toBe(c.sign);
            if (c.sign === 0) expect(M.slogdet(c.A).logAbsDet).toBe(-Infinity);
            else expect(M.slogdet(c.A).logAbsDet).toBeCloseTo(c.logAbsDet, 10);
        }
        if ('solve' in c) {
            close(M.solve(c.A, c.B), c.solve);
            close(M.inv(c.A), c.inv);
        }
    });

    test.each(fixtures.symmetric)('symmetric $name', c => {
        const {values, vectors} = M.eigh(c.A);
        close([values], [c.values]);
        close(M.matmul(M.matmul(vectors, M.diag(values)), M.transpose(vectors)), c.A);
        close(M.matmul(M.transpose(vectors), vectors), M.eye(c.A.length));
        if ('L' in c) close(M.cholesky(c.A), c.L);
    });
});
