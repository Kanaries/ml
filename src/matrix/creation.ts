import type { MatrixInput, VectorInput, Shape } from './types';
import { MatrixValueError } from './errors';
import { validateMatrix, validateVector, validateDimension, validateOffset, validateFinite, assertFiniteResult } from './validation';
import { createRandomGenerator } from '../utils/random';

export function shape(A: MatrixInput): Shape {
    return validateMatrix(A);
}

/** A deep copy: no output row aliases the input or another output row. */
export function clone(A: MatrixInput): number[][] {
    validateMatrix(A);
    return A.map(row => [...row]);
}

export function full(rows: number, columns: number, value: number): number[][] {
    validateDimension(rows, 'rows');
    validateDimension(columns, 'columns');
    validateFinite(value);
    return Array.from({ length: rows }, () => new Array<number>(columns).fill(value));
}

export function zeros(rows: number, columns: number): number[][] {
    return full(rows, columns, 0);
}

export function ones(rows: number, columns: number): number[][] {
    return full(rows, columns, 1);
}

/** Ones on the selected diagonal of a rectangular matrix; positive offset is above the main diagonal. */
export function eye(rows: number, columns = rows, offset = 0): number[][] {
    validateOffset(offset);
    const out = zeros(rows, columns);
    for (let i = 0; i < rows; i++) {
        const j = i + offset;
        if (j >= 0 && j < columns) out[i][j] = 1;
    }
    return out;
}

/** Construct a square matrix from a vector on the selected diagonal. */
export function diag(values: VectorInput, offset = 0): number[][] {
    const n = validateVector(values);
    validateOffset(offset);
    const size = n + Math.abs(offset);
    const out = zeros(size, size);
    for (let i = 0; i < n; i++) out[i + Math.max(0, -offset)][i + Math.max(0, offset)] = values[i];
    return out;
}

/** Extract a diagonal. Offsets outside the matrix return an empty vector. */
export function diagonal(A: MatrixInput, offset = 0): number[] {
    const [rows, columns] = validateMatrix(A);
    validateOffset(offset);
    const out: number[] = [];
    for (let i = Math.max(0, -offset), j = Math.max(0, offset); i < rows && j < columns; i++, j++) out.push(A[i][j]);
    return out;
}

export interface RandomOptions {
    /** Integer seed for reproducible output. Omit to use Math.random. */
    seed?: number;
    min?: number;
    max?: number;
}

/** Uniform random values in [min, max), up to floating-point rounding. */
export function random(rows: number, columns: number, options: RandomOptions = {}): number[][] {
    const { min = 0, max = 1, seed } = options;
    validateFinite(min, 'min');
    validateFinite(max, 'max');
    if (!(min < max)) throw new MatrixValueError('min must be less than max');
    if (seed !== undefined && !Number.isSafeInteger(seed)) throw new MatrixValueError('seed must be a safe integer');
    const out = zeros(rows, columns);
    const next = createRandomGenerator(seed);
    for (const row of out) for (let j = 0; j < columns; j++) {
        const t = next();
        // Convex interpolation avoids overflow in max - min for opposite signs.
        row[j] = assertFiniteResult((1 - t) * min + t * max);
    }
    return out;
}
