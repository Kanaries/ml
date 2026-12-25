/** An unknown, duplicated or invalid constructor parameter. */
export class InvalidParameterError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'InvalidParameterError';
    }
}

/** Training or prediction data with a wrong shape or a non-finite value. */
export class InvalidInputError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'InvalidInputError';
    }
}

/** A prediction method was called before `fit`. */
export class NotFittedError extends Error {
    constructor(message: string) {
        super(message);
        this.name = 'NotFittedError';
    }
}

/** The same kind of error with a longer message, for errors passed on by a wrapper. */
export function prefixError(prefix: string, error: unknown): Error {
    const message = `${prefix}: ${error instanceof Error ? error.message : String(error)}`;
    const Named = [InvalidParameterError, InvalidInputError, NotFittedError].find(ctor => error instanceof ctor) ?? Error;
    return Object.assign(new Named(message), { cause: error });
}
