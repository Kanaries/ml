import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { ElasticNetBase } from './elasticNet';

export interface LassoRegressionProps {
    alpha?: number;
    fitIntercept?: boolean;
    maxIter?: number;
    /** Stop when no coefficient changes by this much in one pass. */
    tol?: number;
}

/** Least squares with an L1 penalty, which sets some coefficients to exactly zero. */
export class LassoRegression extends ElasticNetBase {
    public constructor(props: ParamsInput<LassoRegressionProps> = {}) {
        super(resolveProps(LassoRegression, new.target, props));
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            fitIntercept: this.fitIntercept,
            maxIter: this.maxIter,
            tol: this.tol,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        this.fitElasticNet(1, X, y, sampleWeight);
    }
}
registerEstimator('LassoRegression', LassoRegression);
