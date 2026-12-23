import type { MatrixInput, VectorInput, Axis } from './types';
import { MatrixShapeError } from './errors';
import { validateMatrix, validateVector, validateDimension, validateAxis } from './validation';

/** Row-major flattening into a fresh vector. */
export function flatten(A: MatrixInput): number[] {
    validateMatrix(A);
    return A.flat();
}

/** Row-major reshape of a vector or matrix; the element count must be unchanged. */
export function reshape(data: MatrixInput | VectorInput, rows: number, columns: number): number[][] {
    validateDimension(rows, 'rows');
    validateDimension(columns, 'columns');
    let values: number[];
    if (Array.isArray(data) && Array.isArray(data[0])) values = flatten(data as MatrixInput);
    else {
        validateVector(data as VectorInput);
        values = [...data as VectorInput];
    }
    if (values.length !== rows * columns) throw new MatrixShapeError('reshape must preserve the number of elements');
    return Array.from({ length: rows }, (_, i) => values.slice(i * columns, (i + 1) * columns));
}

export function transpose(A: MatrixInput): number[][] {
    const [rows, columns] = validateMatrix(A);
    return Array.from({ length: columns }, (_, j) => Array.from({ length: rows }, (_, i) => A[i][j]));
}

export interface SliceOptions {
    rowStart?: number;
    rowEnd?: number;
    columnStart?: number;
    columnEnd?: number;
}

/** Zero-based, half-open bounds; negative indices, steps, and empty results are not supported. */
export function slice(A: MatrixInput, options: SliceOptions = {}): number[][] {
    const [rows, columns] = validateMatrix(A);
    const { rowStart = 0, rowEnd = rows, columnStart = 0, columnEnd = columns } = options;
    if (![rowStart, rowEnd, columnStart, columnEnd].every(Number.isInteger) ||
        rowStart < 0 || rowEnd > rows || rowStart >= rowEnd ||
        columnStart < 0 || columnEnd > columns || columnStart >= columnEnd) {
        throw new MatrixShapeError('slice bounds must select a non-empty region within the matrix');
    }
    return A.slice(rowStart, rowEnd).map(row => row.slice(columnStart, columnEnd));
}

function validateIndices(indices: readonly number[], size: number): void {
    if (!Array.isArray(indices) || indices.length === 0) throw new MatrixShapeError('indices must be non-empty');
    for (const index of indices) if (!Number.isInteger(index) || index < 0 || index >= size) {
        throw new MatrixShapeError(`index must be an integer in [0, ${size})`);
    }
}

/** Repeated indices are allowed and produce independent row copies. */
export function selectRows(A: MatrixInput, indices: readonly number[]): number[][] {
    const [rows] = validateMatrix(A);
    validateIndices(indices, rows);
    return indices.map(i => [...A[i]]);
}

export function selectColumns(A: MatrixInput, indices: readonly number[]): number[][] {
    const [, columns] = validateMatrix(A);
    validateIndices(indices, columns);
    return A.map(row => indices.map(j => row[j]));
}

/** Join a non-empty list of matrices along axis 0 (rows) or 1 (columns). */
export function concatenate(matrices: readonly MatrixInput[], axis: Axis = 0): number[][] {
    validateAxis(axis);
    if (!Array.isArray(matrices) || matrices.length === 0) throw new MatrixShapeError('matrices must be non-empty');
    const shapes = Array.from(matrices, A => validateMatrix(A));
    const otherAxis = axis === 0 ? 1 : 0;
    if (shapes.some(s => s[otherAxis] !== shapes[0][otherAxis])) {
        throw new MatrixShapeError('non-concatenated dimensions must match');
    }
    if (axis === 0) return matrices.flatMap((A: MatrixInput) => A.map(row => [...row]));
    return Array.from({ length: shapes[0][0] }, (_, i) => matrices.flatMap(A => [...A[i]]));
}

export function hstack(matrices: readonly MatrixInput[]): number[][] {
    return concatenate(matrices, 1);
}

export function vstack(matrices: readonly MatrixInput[]): number[][] {
    return concatenate(matrices, 0);
}
