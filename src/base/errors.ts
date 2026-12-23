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
