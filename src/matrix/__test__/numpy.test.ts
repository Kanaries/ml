import * as Matrix from '../index';
import cases from '../../../test_data/matrix_basics.json';

function expectClose(actual: unknown, expected: unknown): void {
    if (Array.isArray(expected)) {
        expect(Array.isArray(actual)).toBe(true);
        expect((actual as unknown[]).length).toBe(expected.length);
        expected.forEach((value, i) => expectClose(actual[i], value));
    } else {
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs((actual as number) - (expected as number))).toBeLessThanOrEqual(
            1e-12 * Math.max(1, Math.abs(expected as number)),
        );
    }
}

describe('NumPy reference fixtures (python scripts/gen_matrix_basics.py)', () => {
    test.each(cases)('products, statistics and norms for $A.length rows', c => {
        expectClose(Matrix.matmul(c.A, c.B), c.matmul);
        expectClose(Matrix.matvec(c.A, c.v), c.matvec);
        expectClose(Matrix.sum(c.A), c.sum);
        expectClose(Matrix.mean(c.A), c.mean);
        expectClose(Matrix.sum(c.A, 0), c.sum0);
        expectClose(Matrix.mean(c.A, 1), c.mean1);
        expectClose(Matrix.variance(c.A, { axis: 0, ddof: 1 }), c.variance0);
        expectClose(Matrix.std(c.A, { axis: 1 }), c.std1);
        expectClose(Matrix.norm(c.A), c.norm);
        expectClose(Matrix.covariance(c.A), c.covariance);
        expectClose(Matrix.corrcoef(c.A), c.corrcoef);
    });
});
