import { InvalidInputError } from './errors';

/**
 * How an estimator's `X` is checked before its own code runs.
 *  - `dense`: a rectangular matrix of finite numbers (or a CSRMatrix, when the
 *    estimator lists `csr` in `acceptedInputKinds`);
 *  - `missing`: like `dense`, but `NaN` marks a missing value;
 *  - `any`: not checked here. For estimators that accept text, categories or
 *    1-D input, and for wrappers whose inner estimators do the checking.
 */
export type InputCheck = 'dense' | 'missing' | 'any';

/** Structural view of CSRMatrix; importing the class would create a cycle. */
interface SparseLike { shape: readonly [number, number]; data: ArrayLike<number> }

function isSparse(X: unknown): X is SparseLike {
    return typeof X === 'object' && X !== null && !Array.isArray(X) && 'shape' in X && 'indptr' in X;
}

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

export interface ValidateXOptions {
    acceptsSparse?: boolean;
    /** Number of features the model was fitted with. */
    expectedFeatures?: number;
    /** Set to false to check only the outer shape. */
    scan?: boolean;
}

/** Validate a feature matrix and return `[rows, columns]`. */
export function validateX(
    caller: string,
    X: unknown,
    check: Exclude<InputCheck, 'any'>,
    { acceptsSparse = false, expectedFeatures, scan = true }: ValidateXOptions = {},
): [number, number] {
    let shape: [number, number];
    if (isSparse(X)) {
        if (!acceptsSparse) throw new InvalidInputError(`${caller}: CSRMatrix input is not supported; convert it with toDense().`);
        shape = [X.shape[0], X.shape[1]];
        if (scan) {
            const values = X.data; // the getter copies
            for (let i = 0; i < values.length; i++) {
                if (!Number.isFinite(values[i])) throw new InvalidInputError(`${caller}: X contains ${values[i]}.`);
            }
        }
    } else {
        if (!Array.isArray(X)) throw new InvalidInputError(`${caller}: X must be an array of rows.`);
        const width: unknown = X[0]?.length;
        shape = [X.length, typeof width === 'number' ? width : 0];
        for (let i = 0; scan && i < X.length; i++) {
            const row: unknown = X[i];
            if (!Array.isArray(row) && !(ArrayBuffer.isView(row) && 'length' in row)) {
                throw new InvalidInputError(`${caller}: X must be a 2-D array, but row ${i} is not an array.`);
            }
            const values = row as ArrayLike<unknown>;
            if (values.length !== width) {
                throw new InvalidInputError(`${caller}: all rows in X must have the same length; ` +
                    `row 0 has ${plural(shape[1], 'value')} and row ${i} has ${values.length}.`);
            }
            for (let j = 0; j < values.length; j++) {
                const value = values[j];
                if (Number.isFinite(value) || (check === 'missing' && Number.isNaN(value))) continue;
                throw new InvalidInputError(`${caller}: X must contain finite numbers, but X[${i}][${j}] is ` +
                    `${typeof value === 'string' ? JSON.stringify(value) : String(value)}.`);
            }
        }
    }
    if (expectedFeatures !== undefined && shape[0] > 0 && shape[1] !== expectedFeatures) {
        throw new InvalidInputError(`${caller}: X has ${plural(shape[1], 'feature')}, but the model was fitted with ` +
            `${expectedFeatures}; the feature size does not match.`);
    }
    return shape;
}

export function assertFitShape(caller: string, shape: [number, number]): void {
    if (shape[0] === 0) throw new InvalidInputError(`${caller}: X must be non-empty.`);
    if (shape[1] === 0) throw new InvalidInputError(`${caller}: X must have at least one feature.`);
}

/** Targets are finite numbers, or equally long rows of them for multi-output models. */
export function validateY(caller: string, y: unknown, rows: number, multiOutput = false): void {
    if (!Array.isArray(y) && !ArrayBuffer.isView(y)) throw new InvalidInputError(`${caller}: y must be an array.`);
    const values = y as ArrayLike<unknown>;
    if (values.length !== rows) {
        throw new InvalidInputError(`${caller}: X and y must have the same length, got ${rows} and ${values.length}.`);
    }
    const width = Array.isArray(values[0]) ? values[0].length : null;
    if (width !== null && !multiOutput) {
        throw new InvalidInputError(`${caller}: y must be a flat array with one target per sample, but y[0] is an array.`);
    }
    for (let i = 0; i < values.length; i++) {
        const target = values[i];
        if ((Array.isArray(target) ? target.length : null) !== width) {
            throw new InvalidInputError(`${caller}: every sample must have the same number of targets, but y[${i}] differs from y[0].`);
        }
        const finite = Array.isArray(target) ? target.every(value => Number.isFinite(value)) : Number.isFinite(target);
        if (!finite) {
            throw new InvalidInputError(`${caller}: y must contain finite numbers, but y[${i}] is ${JSON.stringify(target) ?? 'undefined'}.`);
        }
    }
}

export function validateSampleWeight(caller: string, sampleWeight: unknown, rows: number): void {
    if (!Array.isArray(sampleWeight) && !ArrayBuffer.isView(sampleWeight)) {
        throw new InvalidInputError(`${caller}: sampleWeight must be an array.`);
    }
    const values = sampleWeight as ArrayLike<number>;
    if (values.length !== rows) {
        throw new InvalidInputError(`${caller}: sampleWeight must have one value per sample, got ${values.length} for ${rows} samples.`);
    }
    let total = 0;
    for (let i = 0; i < values.length; i++) {
        if (!Number.isFinite(values[i]) || values[i] < 0) {
            throw new InvalidInputError(`${caller}: sampleWeight must contain finite non-negative numbers, but sampleWeight[${i}] is ${values[i]}.`);
        }
        total += values[i];
    }
    if (!(total > 0)) throw new InvalidInputError(`${caller}: sampleWeight must have a positive sum.`);
}
