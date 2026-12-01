import { gaussianElimination, Inverse } from '../index';
import { transpose, augmentMatrix } from '../basic';
import { solveLinear } from '../../utils/numerics';
test('basic gussian elimination', () => {
    const A = [
        [0, -1, -1, 1],
        [1, 1, 1, 1],
        [2, 4, 1, -2],
        [3, 1, -2, 2]
    ]
    const Y = [[0], [6], [-1], [3]];
    const AM = augmentMatrix(A, Y);
    const result = gaussianElimination(AM) as number[][];
    expect(result instanceof Array).toBe(true)
    expect(result.length > 0).toBe(true);
    // partial pivoting changes the intermediate echelon rows, so verify the
    // SOLUTION via back substitution instead of a hardcoded echelon form
    const n = A.length;
    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
        let s = result[i][n];
        for (let k = i + 1; k < n; k++) {
            s -= result[i][k] * x[k];
        }
        x[i] = s / result[i][i];
    }
    const expected = [2, -1, 3, 2];
    for (let i = 0; i < n; i++) {
        expect(x[i]).toBeCloseTo(expected[i]);
    }
})

test('inverse of matrix', () => {
    const A = [
        [1, 4, 3],
        [-1, -2, 0],
        [2, 2, 3]
    ];
    const A_Inverse = Inverse.elementary(A) as number[][];
    const ans = [
        [-1/2, -1/2, 1/2],
        [1/4, -1/4, -1/4],
        [1/6, 1/2, 1/6]
    ];
    for (let i = 0; i < ans.length; i++) {
        for (let j = 0; j < ans[i].length; j++) {
            expect(A_Inverse[i][j]).toBeCloseTo(ans[i][j]);
        }
    }
})

test.each([1e-20, 1, 1e20])('inverts and solves a well-conditioned matrix at scale %s', scale => {
    const matrix = [[2 * scale, scale], [scale, 2 * scale]];
    const inverse = Inverse.elementary(matrix);
    if (inverse === false) throw new Error('expected an invertible matrix');
    expect(inverse[0][0] * scale).toBeCloseTo(2 / 3, 14);
    expect(inverse[0][1] * scale).toBeCloseTo(-1 / 3, 14);
    const solution = solveLinear(matrix, [1, 0]);
    expect(solution[0] * scale).toBeCloseTo(2 / 3, 14);
    expect(solution[1] * scale).toBeCloseTo(-1 / 3, 14);
    const singular = [[scale, scale], [scale, scale]];
    expect(Inverse.elementary(singular)).toBe(false);
    expect(() => solveLinear(singular, [1, 0])).toThrow('matrix is singular');
});

test('transpose', () => {
    const width = 10;
    const height = 20;
    const matrix: number[][] = [];
    for (let i = 0; i < height; i++) {
        matrix.push([])
        for (let j = 0; j < width; j++) {
            matrix[i].push(Math.round(100 * Math.random()));
        }
    }
    const matrix_t = transpose(matrix);
    for (let i = 0; i < height; i++) {
        for (let j = 0; j < width; j++) {
            expect(matrix[i][j]).toBe(matrix_t[j][i])
        }
    }
})
