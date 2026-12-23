import { InvalidParameterError } from '../base/errors';
import { RegressorBase } from '../base/regressor';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { centeredIntercept, centerProblem, linearPredict, minimumNormLeastSquares } from './linearModel';

export interface PolynomialRegressionProps {
    degree?: number;
}

export class PolynomialRegression extends RegressorBase {
    private degree: number;
    // Coefficients belong to expanded polynomial columns, not one-to-one
    // input features, so this estimator intentionally does not declare the
    // input-feature `coef` capability.
    private polynomialCoef: number[];
    /** Constant term of the fitted model. */
    public intercept: number;

    constructor(props: ParamsInput<PolynomialRegressionProps> = {}) {
        super();
        props = resolveProps(PolynomialRegression, new.target, props);
        const { degree = 2 } = props;
        if (!Number.isInteger(degree) || degree < 1) {
            throw new InvalidParameterError('degree must be an integer >= 1');
        }
        this.degree = degree;
        this.polynomialCoef = [];
        this.intercept = 0;
    }

    public getParams(): Params {
        return { degree: this.degree };
    }

    private transform(X: number[][]): number[][] {
        return X.map(row => {
            const features: number[] = [];
            for (const value of row) {
                for (let power = 1; power <= this.degree; power++) {
                    features.push(value ** power);
                }
            }
            return features;
        });
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const problem = centerProblem(this.transform(X), y, true, sampleWeight);
        // Powers differ by many orders of magnitude. Solving for columns of unit
        // length keeps the small ones from being taken for rounding errors.
        const lengths = problem.xMean.map((_, j) => Math.sqrt(problem.rows.reduce((total, row) => total + row[j] ** 2, 0)) || 1);
        const rows = problem.rows.map(row => row.map((value, j) => value / lengths[j]));
        const coef = minimumNormLeastSquares(rows, problem.target).map((value, j) => value / lengths[j]);
        this.polynomialCoef = coef;
        this.intercept = centeredIntercept(problem, coef);
    }

    public predict(X: number[][]): number[] {
        return linearPredict(this.transform(X), this.polynomialCoef, this.intercept);
    }
}
registerEstimator('PolynomialRegression', PolynomialRegression);
