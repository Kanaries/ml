import { InvalidParameterError } from '../base/errors';
/**
 * Define a function-valued working field (e.g. a seeded RNG) as a
 * non-enumerable own property so it is skipped by the estimator-contract
 * serializer (`toJSON` only walks enumerable own props). Later plain
 * assignments to the field keep the non-enumerable flag.
 */
export function defineHiddenField(obj: object, key: string, value: unknown): void {
    Object.defineProperty(obj, key, {
        value,
        writable: true,
        enumerable: false,
        configurable: true,
    });
}

/** Check the size limits of a tree; `null` means no depth limit, as in scikit-learn. */
export function resolveTreeLimits(maxDepth: number | null | undefined, minSamplesSplit: number): { maxDepth: number; minSamplesSplit: number } {
    const depth = maxDepth ?? Infinity;
    if (!(Number.isInteger(depth) || depth === Infinity) || depth < 1) {
        throw new InvalidParameterError('maxDepth must be null or an integer >= 1');
    }
    if (!Number.isInteger(minSamplesSplit) || minSamplesSplit < 2) {
        throw new InvalidParameterError('minSamplesSplit must be an integer >= 2');
    }
    return { maxDepth: depth, minSamplesSplit };
}
