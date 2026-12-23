import type { MatrixInput } from './types';
import { MatrixShapeError, MatrixValueError } from './errors';
import { assertFiniteResult, validateFinite, validateMatrix } from './validation';

/** Tolerances for |a - b| <= atol + rtol * |b|. */
export interface AllCloseOptions {
    rtol?: number;
    atol?: number;
}

function unary(A: MatrixInput, operation: (value: number) => number): number[][] {
    validateMatrix(A, 'A');
    return A.map((row) => row.map((value) => assertFiniteResult(operation(value))));
}

function binary(A: MatrixInput, B: MatrixInput | number, operation: (a: number, b: number) => number): number[][] {
    const [rows, cols] = validateMatrix(A, 'A');
    if (typeof B === 'number') {
        validateFinite(B, 'B');
        return A.map((row) => row.map((value) => assertFiniteResult(operation(value, B))));
    }
    const [bRows, bCols] = validateMatrix(B, 'B');
    if (rows !== bRows || cols !== bCols) {
        throw new MatrixShapeError('Elementwise operations require matrices with the same shape.');
    }
    return A.map((row, i) => row.map((value, j) => assertFiniteResult(operation(value, B[i][j]))));
}

/** Add a scalar or a matrix of the same shape, without modifying either input. */
export function add(A: MatrixInput, B: MatrixInput | number): number[][] {
    return binary(A, B, (a, b) => a + b);
}

/** Subtract a scalar or a matrix of the same shape. */
export function subtract(A: MatrixInput, B: MatrixInput | number): number[][] {
    return binary(A, B, (a, b) => a - b);
}

/** Elementwise multiplication; use matmul for a matrix product. */
export function multiply(A: MatrixInput, B: MatrixInput | number): number[][] {
    return binary(A, B, (a, b) => a * b);
}

/** Elementwise division. A zero divisor throws MatrixValueError. */
export function divide(A: MatrixInput, B: MatrixInput | number): number[][] {
    return binary(A, B, (a, b) => {
        if (b === 0) throw new MatrixValueError('Division by zero is not defined.');
        return a / b;
    });
}

/** Raise each entry to a finite scalar power; non-real or non-finite results throw. */
export function pow(A: MatrixInput, exponent: number): number[][] {
    validateFinite(exponent, 'exponent');
    return unary(A, (value) => Math.pow(value, exponent));
}

export function abs(A: MatrixInput): number[][] {
    return unary(A, Math.abs);
}

export function sqrt(A: MatrixInput): number[][] {
    return unary(A, Math.sqrt);
}

export function exp(A: MatrixInput): number[][] {
    return unary(A, Math.exp);
}

/** Natural logarithm; all entries must be strictly positive. */
export function log(A: MatrixInput): number[][] {
    return unary(A, Math.log);
}

/** Clamp each entry to the inclusive finite interval [min, max]. */
export function clip(A: MatrixInput, min: number, max: number): number[][] {
    validateFinite(min, 'min');
    validateFinite(max, 'max');
    if (min > max) throw new MatrixValueError('min must be less than or equal to max.');
    return unary(A, (value) => Math.min(max, Math.max(min, value)));
}

/** Exact entrywise equality. Different valid shapes return false. */
export function equal(A: MatrixInput, B: MatrixInput): boolean {
    const [rows, cols] = validateMatrix(A, 'A');
    const [bRows, bCols] = validateMatrix(B, 'B');
    if (rows !== bRows || cols !== bCols) return false;
    return A.every((row, i) => row.every((value, j) => value === B[i][j]));
}

/**
 * Approximate entrywise equality, with B as the relative-tolerance reference.
 * Defaults to rtol=1e-5 and atol=1e-8. Different valid shapes return false.
 */
export function allClose(A: MatrixInput, B: MatrixInput, options: AllCloseOptions = {}): boolean {
    const [rows, cols] = validateMatrix(A, 'A');
    const [bRows, bCols] = validateMatrix(B, 'B');
    const rtol = options.rtol === undefined ? 1e-5 : options.rtol;
    const atol = options.atol === undefined ? 1e-8 : options.atol;
    validateFinite(rtol, 'rtol');
    validateFinite(atol, 'atol');
    if (rtol < 0 || atol < 0) throw new MatrixValueError('Tolerances must be nonnegative.');
    if (rows !== bRows || cols !== bCols) return false;
    return A.every((row, i) => row.every((value, j) => {
        const reference = B[i][j];
        if (value === reference) return true;
        if (rtol === 0 && atol === 0) return false;
        const distance = Math.abs(value - reference);
        const tolerance = atol + rtol * Math.abs(reference);
        if (Number.isFinite(distance) || Number.isFinite(tolerance)) return distance <= tolerance;
        // Scaling prevents overflow for large finite entries and tolerances.
        const scale = Math.max(Math.abs(value), Math.abs(reference), atol);
        return Math.abs(value / scale - reference / scale) <= atol / scale + rtol * (Math.abs(reference) / scale);
    }));
}
