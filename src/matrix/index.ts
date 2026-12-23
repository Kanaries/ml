/**
 * Pure dense matrix operations for browser and Node.js.
 * Inputs are non-empty, rectangular, finite real arrays; outputs never alias
 * inputs. MatrixShapeError describes shape failures, MatrixValueError numeric
 * failures. Scalar RHS arithmetic is supported, with no implicit broadcasting.
 */
export type { MatrixInput, VectorInput, Axis, Shape } from './types';
export { MatrixShapeError, MatrixValueError, MatrixSingularError, MatrixConvergenceError } from './errors';
export * from './creation';
export * from './manipulation';
export * from './elementwise';
export * from './products';
export * from './reductions';
export * from './factorizations';
export * from './spectral';
export * from './solvers';
