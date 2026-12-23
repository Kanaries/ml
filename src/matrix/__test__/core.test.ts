import {
    shape, clone, full, zeros, ones, eye, diag, diagonal, random,
    flatten, reshape, transpose, slice, selectRows, selectColumns,
    concatenate, hstack, vstack, MatrixShapeError, MatrixValueError,
} from '../index';

const A = Object.freeze([Object.freeze([1, 2, 3]), Object.freeze([4, 5, 6])]);

describe('matrix construction and the shared input contract', () => {
    test('readonly matrices have a validated shape and independent copies', () => {
        expect(shape(A)).toEqual([2, 3]);
        const copy = clone(A);
        copy[0][0] = 9;
        expect(A[0][0]).toBe(1);
        expect(copy[1][0]).toBe(4);
    });

    test.each([[], [[]], [[1], [2, 3]], [undefined], [[1], undefined], new Array(2)].map(input => ({input})))(
        'rejects malformed matrix $input', ({input}) => {
            expect(() => shape(input as any)).toThrow(MatrixShapeError);
            expect(() => transpose(input as any)).toThrow(MatrixShapeError);
        },
    );

    test.each([NaN, Infinity, -Infinity, undefined, null, '1'])('rejects nonfinite or nonnumeric entry %s', value => {
        expect(() => clone([[value]] as any)).toThrow(MatrixValueError);
    });

    test('rejects sparse JS arrays rather than skipping holes', () => {
        expect(() => shape([new Array(2)])).toThrow(MatrixValueError);
        expect(() => reshape(new Array(2), 1, 2)).toThrow(MatrixValueError);
    });

    test('creation gives independent rows', () => {
        expect(zeros(2, 3)).toEqual([[0, 0, 0], [0, 0, 0]]);
        expect(ones(1, 2)).toEqual([[1, 1]]);
        const F = full(2, 2, -3);
        F[0][0] = 7;
        expect(F).toEqual([[7, -3], [-3, -3]]);
    });

    test.each([0, -1, 1.2, NaN, Infinity, 2 ** 32])('rejects invalid dimension %s', n => {
        expect(() => zeros(n, 2)).toThrow(MatrixShapeError);
        expect(() => ones(2, n)).toThrow(MatrixShapeError);
    });

    test('identity and offset diagonal construction/extraction', () => {
        expect(eye(2)).toEqual([[1, 0], [0, 1]]);
        expect(eye(2, 3, 1)).toEqual([[0, 1, 0], [0, 0, 1]]);
        expect(eye(2, 3, -1)).toEqual([[0, 0, 0], [1, 0, 0]]);
        expect(diag([2, 4], -1)).toEqual([[0, 0, 0], [2, 0, 0], [0, 4, 0]]);
        for (const offset of [-2, 0, 2]) expect(diagonal(diag([2, 4], offset), offset)).toEqual([2, 4]);
        expect(diagonal(A, 1)).toEqual([2, 6]);
        expect(diagonal(A, 20)).toEqual([]);
        expect(eye(2, 2, -20)).toEqual(zeros(2, 2));
        expect(() => diag([], 0)).toThrow(MatrixShapeError);
        expect(() => diagonal(A, 0.5)).toThrow(MatrixValueError);
        expect(() => full(2, 2, Infinity)).toThrow(MatrixValueError);
    });

    test('random generation is reproducible, bounded and independent', () => {
        const options = { seed: 42, min: -2, max: 5 };
        const R = random(5, 3, options);
        expect(R).toEqual(random(5, 3, options));
        expect(R).not.toEqual(random(5, 3, { ...options, seed: 43 }));
        expect(flatten(R).every(x => x >= -2 && x < 5)).toBe(true);
        expect(flatten(random(2, 2, {seed: 0, min: -1e308, max: 1e308})).every(Number.isFinite)).toBe(true);
        expect(() => random(1, 1, {seed: NaN})).toThrow(MatrixValueError);
        expect(() => random(1, 1, {min: 1, max: 1})).toThrow(MatrixValueError);
        expect(() => random(1, 1, {min: 2, max: 1})).toThrow(MatrixValueError);
    });
});

describe('matrix layout operations', () => {
    test('transpose twice and row-major reshaping preserve values', () => {
        expect(transpose(transpose(A))).toEqual(A);
        expect(transpose(A)).toEqual([[1, 4], [2, 5], [3, 6]]);
        expect(reshape(A, 3, 2)).toEqual([[1, 2], [3, 4], [5, 6]]);
        expect(reshape(flatten(A), 2, 3)).toEqual(A);
        expect(() => reshape(A, 2, 2)).toThrow(MatrixShapeError);
        expect(() => reshape(A, -1, 6)).toThrow(MatrixShapeError);
    });

    test('slicing uses half-open bounds and copies', () => {
        expect(slice(A, {rowStart: 1, columnStart: 1})).toEqual([[5, 6]]);
        expect(slice(A, {rowEnd: 1, columnEnd: 2})).toEqual([[1, 2]]);
        const copy = slice(A);
        copy[0][0] = 42;
        expect(A[0][0]).toBe(1);
        for (const options of [{rowStart: -1}, {rowEnd: 3}, {columnEnd: 4}, {rowStart: 1, rowEnd: 1}, {columnEnd: 0}, {columnStart: 0.5}]) {
            expect(() => slice(A, options)).toThrow(MatrixShapeError);
        }
    });

    test('selection preserves specified order and allows duplicates without aliasing', () => {
        const rows = selectRows(A, [1, 0, 1]);
        expect(rows).toEqual([[4, 5, 6], [1, 2, 3], [4, 5, 6]]);
        rows[0][0] = 99;
        expect(rows[2][0]).toBe(4);
        expect(selectColumns(A, [2, 0, 2])).toEqual([[3, 1, 3], [6, 4, 6]]);
        for (const indices of [[], [-1], [2.5], [9], new Array(1)]) {
            expect(() => selectRows(A, indices)).toThrow(MatrixShapeError);
            expect(() => selectColumns(A, indices)).toThrow(MatrixShapeError);
        }
    });

    test('joining split matrices reconstructs the original in either direction', () => {
        const left = slice(A, {columnEnd: 1});
        const right = slice(A, {columnStart: 1});
        expect(hstack([left, right])).toEqual(A);
        expect(vstack([selectRows(A, [0]), selectRows(A, [1])])).toEqual(A);
        expect(concatenate([left, right], 1)).toEqual(A);
        expect(concatenate([A])).toEqual(A);
        const copy = hstack([A]); copy[0][0] = 99;
        expect(A[0][0]).toBe(1);
        expect(() => hstack([])).toThrow(MatrixShapeError);
        expect(() => hstack([A, [[1]]])).toThrow(MatrixShapeError);
        expect(() => vstack([A, [[1]]])).toThrow(MatrixShapeError);
        expect(() => concatenate([A], 2 as any)).toThrow(MatrixValueError);
        expect(() => concatenate(new Array(1))).toThrow(MatrixShapeError);
    });
});
