import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { centeredIntercept, centerProblem, LinearRegressorBase, minimumNormLeastSquares } from './linearModel';

export interface LinearRegressionProps {
    fitIntercept?: boolean;
}

/**
 * Ordinary least squares. With collinear features, or fewer samples than
 * features, it returns the solution with the smallest norm.
 */
export class LinearRegression extends LinearRegressorBase {
    private fitIntercept: boolean;

    public constructor(props: ParamsInput<LinearRegressionProps> = {}) {
        super();
        props = resolveProps(LinearRegression, new.target, props);
        this.fitIntercept = props.fitIntercept ?? true;
    }

    public getParams(): Params {
        return { fitIntercept: this.fitIntercept };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const problem = centerProblem(X, y, this.fitIntercept, sampleWeight);
        const coef = minimumNormLeastSquares(problem.rows, problem.target);
        this.coefState = coef;
        this.intercept = centeredIntercept(problem, coef);
    }
}
registerEstimator('LinearRegression', LinearRegression);
