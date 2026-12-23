import type { MatrixInput, VectorInput } from './types';
import { MatrixShapeError, MatrixValueError } from './errors';
import { assertFiniteResult, validateDimension, validateMatrix, validateVector } from './validation';

/** Neumaier summation reduces cancellation error; overflowing intermediate arithmetic throws. */
function sumProducts(length: number, product: (index: number) => number): number {
    let sum = 0;
    let correction = 0;
    for (let i = 0; i < length; i++) {
        const value = assertFiniteResult(product(i));
        const next = assertFiniteResult(sum + value);
        const error = Math.abs(sum) >= Math.abs(value) ? (sum - next) + value : (value - next) + sum;
        correction = assertFiniteResult(correction + error);
        sum = next;
    }
    return assertFiniteResult(sum + correction);
}

/** Inner product of two equally sized, non-empty vectors. */
export function dot(a: VectorInput, b: VectorInput): number {
    const length = validateVector(a, 'a');
    if (validateVector(b, 'b') !== length) {
        throw new MatrixShapeError('dot requires vectors with the same length.');
    }
    return sumProducts(length, (i) => a[i] * b[i]);
}

/** Outer product: an a.length by b.length matrix. */
export function outer(a: VectorInput, b: VectorInput): number[][] {
    validateVector(a, 'a');
    validateVector(b, 'b');
    return a.map((aValue) => b.map((bValue) => assertFiniteResult(aValue * bValue)));
}

/** Matrix-vector product; the vector length must equal A's column count. */
export function matvec(A: MatrixInput, v: VectorInput): number[] {
    const [rows, cols] = validateMatrix(A, 'A');
    if (validateVector(v, 'v') !== cols) {
        throw new MatrixShapeError('matvec requires the vector length to equal the matrix column count.');
    }
    return Array.from({ length: rows }, (_, i) => sumProducts(cols, (j) => A[i][j] * v[j]));
}

/** Matrix product (m by k) @ (k by n), returning a new m by n matrix. */
export function matmul(A: MatrixInput, B: MatrixInput): number[][] {
    const [rows, inner] = validateMatrix(A, 'A');
    const [bRows, cols] = validateMatrix(B, 'B');
    if (inner !== bRows) {
        throw new MatrixShapeError('matmul requires the left column count to equal the right row count.');
    }
    return Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) => sumProducts(inner, (k) => A[i][k] * B[k][j])),
    );
}

/** Kronecker product: replace each entry of A with that entry multiplied by B. */
export function kron(A: MatrixInput, B: MatrixInput): number[][] {
    const [aRows, aCols] = validateMatrix(A, 'A');
    const [bRows, bCols] = validateMatrix(B, 'B');
    const rows = aRows * bRows;
    const cols = aCols * bCols;
    validateDimension(rows, 'result rows');
    validateDimension(cols, 'result columns');
    return Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) =>
            assertFiniteResult(A[Math.floor(i / bRows)][Math.floor(j / bCols)] * B[i % bRows][j % bCols]),
        ),
    );
}

/**
 * Nonnegative integer power of a square matrix, using exponentiation by squaring.
 * Exponent zero returns an identity matrix. Negative powers are not supported.
 */
export function matrixPower(A: MatrixInput, exponent: number): number[][] {
    const [rows, cols] = validateMatrix(A, 'A');
    if (rows !== cols) throw new MatrixShapeError('matrixPower requires a square matrix.');
    if (!Number.isSafeInteger(exponent) || exponent < 0) {
        throw new MatrixValueError('exponent must be a nonnegative safe integer.');
    }
    let result: number[][] = Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => i === j ? 1 : 0));
    let factor: MatrixInput = A;
    let remaining = exponent;
    while (remaining > 0) {
        if (remaining % 2 === 1) result = matmul(result, factor);
        remaining = Math.floor(remaining / 2);
        // Avoid a needless final square, which can overflow even when A^exponent is finite.
        if (remaining > 0) factor = matmul(factor, factor);
    }
    return result;
}
