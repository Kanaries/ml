import { estimatorName } from './estimator';

/** Tell the caller that an iterative fit stopped at its iteration limit. */
export function warnNotConverged(estimator: object, maxIter: number, advice: string): void {
    console.warn(`[@kanaries/ml] ${estimatorName(estimator)} did not converge in ${maxIter} iterations; ${advice}`);
}
