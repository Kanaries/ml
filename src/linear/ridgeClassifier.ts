import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { centeredIntercept, centerProblem, LinearClassifierBase, ridgeLeastSquares } from './linearModel';
import type { RidgeRegressionProps } from './ridgeRegression';

export interface RidgeClassifierProps extends RidgeRegressionProps {}

/** Ridge regression on targets of -1 and 1; one-vs-rest for more than two classes. */
export class RidgeClassifier extends LinearClassifierBase {
    private alpha: number;
    private fitIntercept: boolean;

    constructor(props: ParamsInput<RidgeClassifierProps> = {}) {
        super();
        props = resolveProps(RidgeClassifier, new.target, props);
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
        const { classes, positives } = this.startFit(y);
        const models = positives.map(positive => {
            const problem = centerProblem(X, y.map(label => (label === positive ? 1 : -1)), this.fitIntercept, sampleWeight);
            const coef = ridgeLeastSquares(problem, this.alpha);
            return { coef, intercept: centeredIntercept(problem, coef) };
        });
        this.classes = classes;
        this.weights = models.map(model => model.coef);
        this.biases = models.map(model => model.intercept);
    }
}
registerEstimator('RidgeClassifier', RidgeClassifier);
