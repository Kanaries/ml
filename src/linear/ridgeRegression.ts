import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { centeredIntercept, centerProblem, LinearRegressorBase, ridgeLeastSquares } from './linearModel';

export interface RidgeRegressionProps {
    alpha?: number;
    fitIntercept?: boolean;
}

/** Least squares with an L2 penalty `alpha |coef|^2`; the intercept is not penalized. */
export class RidgeRegression extends LinearRegressorBase {
    private alpha: number;
    private fitIntercept: boolean;

    public constructor(props: ParamsInput<RidgeRegressionProps> = {}) {
        super();
        props = resolveProps(RidgeRegression, new.target, props);
        const { alpha = 1, fitIntercept = true } = props;
        if (!Number.isFinite(alpha) || alpha < 0) {
            throw new InvalidParameterError('alpha must be a finite number >= 0');
        }
        this.alpha = alpha;
        this.fitIntercept = fitIntercept;
    }

    public getParams(): Params {
        return { alpha: this.alpha, fitIntercept: this.fitIntercept };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const problem = centerProblem(X, y, this.fitIntercept, sampleWeight);
        const coef = ridgeLeastSquares(problem, this.alpha);
        this.coefState = coef;
        this.intercept = centeredIntercept(problem, coef);
    }
}
registerEstimator('RidgeRegression', RidgeRegression);
