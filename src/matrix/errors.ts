/** Invalid dimensions, ragged data, or incompatible operand shapes. */
export class MatrixShapeError extends RangeError {
    constructor(message: string) {
        super(message);
        this.name = 'MatrixShapeError';
    }
}

/** Non-finite input/result or an operation outside its real-valued domain. */
export class MatrixValueError extends RangeError {
    constructor(message: string) {
        super(message);
        this.name = 'MatrixValueError';
    }
}

/** A linear solve encountered a zero or numerically negligible pivot. */
export class MatrixSingularError extends MatrixValueError {
    constructor(message = 'matrix is singular to the requested pivot tolerance') {
        super(message);
        this.name = 'MatrixSingularError';
    }
}

/** An iterative factorization exhausted its configured iteration budget. */
export class MatrixConvergenceError extends MatrixValueError {
    constructor(message = 'matrix factorization did not converge') {
        super(message);
        this.name = 'MatrixConvergenceError';
    }
}
