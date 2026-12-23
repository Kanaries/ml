import type { MatrixInput, VectorInput, Shape, Axis } from './types';
import { MatrixShapeError, MatrixValueError } from './errors';

export function validateFinite(value: number, name = 'value'): void {
    if (!Number.isFinite(value)) throw new MatrixValueError(`${name} must be a finite number`);
}

export function assertFiniteResult(value: number): number {
    if (!Number.isFinite(value)) throw new MatrixValueError('operation produced a non-finite result');
    return value;
}

export function validateDimension(value: number, name = 'dimension'): void {
    if (!Number.isInteger(value) || value <= 0 || value > 0xffffffff) {
        throw new MatrixShapeError(`${name} must be a positive integer array dimension`);
    }
}

export function validateMatrix(A: MatrixInput, name = 'matrix'): Shape {
    if (!Array.isArray(A) || A.length === 0 || !Array.isArray(A[0]) || A[0].length === 0) {
        throw new MatrixShapeError(`${name} must be a non-empty rectangular matrix`);
    }
    const columns = A[0].length;
    for (let i = 0; i < A.length; i++) {
        if (!Array.isArray(A[i]) || A[i].length !== columns) {
            throw new MatrixShapeError(`${name} must have equally sized rows`);
        }
        for (let j = 0; j < columns; j++) validateFinite(A[i][j], `${name}[${i}][${j}]`);
    }
    return [A.length, columns];
}

export function validateVector(v: VectorInput, name = 'vector'): number {
    if (!Array.isArray(v) || v.length === 0) throw new MatrixShapeError(`${name} must be a non-empty vector`);
    for (let i = 0; i < v.length; i++) validateFinite(v[i], `${name}[${i}]`);
    return v.length;
}

export function validateAxis(axis: Axis): void {
    if (axis !== 0 && axis !== 1) throw new MatrixValueError('axis must be 0 or 1');
}

export function validateOffset(offset: number): void {
    if (!Number.isSafeInteger(offset)) throw new MatrixValueError('offset must be a safe integer');
}
