import { InvalidParameterError } from '../base/errors';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { warnNotConverged } from '../base/warnings';
import { LinearClassifierBase } from '../linear/linearModel';
import { createRandomGenerator } from '../utils/random';
import { denseBlock, solveClassificationDual } from './dualCoordinateDescent';

export interface LinearSVCProps {
    /** Inverse strength of the L2 penalty. */
    C?: number;
    /** `squaredHinge` (default) or `hinge`. */
    loss?: 'squaredHinge' | 'hinge';
    fitIntercept?: boolean;
    /**
     * Value of the constant feature whose weight is the intercept. The
     * intercept is part of the penalty; a larger value makes that part smaller.
     */
    interceptScaling?: number;
    maxIter?: number;
    tol?: number;
    randomState?: number;
}

export const LINEAR_SVM_ADVICE = 'increase maxIter or tol, or scale the features.';

/** The checks shared by LinearSVC and LinearSVR. */
export function validateLinearSVMParams({ C, interceptScaling, maxIter, tol }: { C: number; interceptScaling: number; maxIter: number; tol: number }): void {
    if (!Number.isFinite(C) || C <= 0) throw new Error('C must be a finite number > 0');
    if (!Number.isFinite(interceptScaling) || interceptScaling <= 0) throw new Error('interceptScaling must be a finite number > 0');
    if (!Number.isInteger(maxIter) || maxIter < 1) throw new Error('maxIter must be a positive integer');
    if (!Number.isFinite(tol) || tol <= 0) throw new Error('tol must be a finite number > 0');
}

/**
 * Linear support vector classifier, one-vs-rest for more than two classes.
 * Solved by dual coordinate descent, the algorithm of LIBLINEAR, for the same
 * objective as scikit-learn's LinearSVC.
 */
export class LinearSVC extends LinearClassifierBase {
    private C: number;
    private loss: 'squaredHinge' | 'hinge';
    private fitIntercept: boolean;
    private interceptScaling: number;
    private maxIter: number;
    private tol: number;
    private randomState?: number;
    private nIterState = 0;

    constructor(props: ParamsInput<LinearSVCProps> = {}) {
        super();
        props = resolveProps(LinearSVC, new.target, props);
        const { C = 1, loss = 'squaredHinge', fitIntercept = true, interceptScaling = 1, maxIter = 1000, tol = 1e-4, randomState } = props;
        validateLinearSVMParams({ C, interceptScaling, maxIter, tol });
        if (loss !== 'squaredHinge' && loss !== 'hinge') {
            throw new InvalidParameterError(`loss must be 'squaredHinge' or 'hinge', got ${String(loss)}`);
        }
        this.C = C;
        this.loss = loss;
        this.fitIntercept = fitIntercept;
        this.interceptScaling = interceptScaling;
        this.maxIter = maxIter;
        this.tol = tol;
        this.randomState = randomState;
    }

    public getParams(): Params {
        return {
            C: this.C,
            loss: this.loss,
            fitIntercept: this.fitIntercept,
            interceptScaling: this.interceptScaling,
            maxIter: this.maxIter,
            tol: this.tol,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const { classes, positives } = this.startFit(y);
        const p = X[0].length;
        const data = denseBlock(X, this.fitIntercept ? this.interceptScaling : null);
        const C = Float64Array.from(y, (_, i) => this.C * (sampleWeight ? sampleWeight[i] : 1));
        const random = createRandomGenerator(this.randomState);
        const solutions = positives.map(positive => solveClassificationDual({
            data, C, random,
            y: y.map(label => (label === positive ? 1 : -1)),
            squared: this.loss === 'squaredHinge',
            maxIter: this.maxIter,
            tol: this.tol,
        }));
        if (solutions.some(solution => !solution.converged)) warnNotConverged(this, this.maxIter, LINEAR_SVM_ADVICE);
        this.classes = classes;
        this.nIterState = Math.max(...solutions.map(solution => solution.nIter));
        this.weights = solutions.map(({ weights }) => Array.from(weights.subarray(0, p)));
        this.biases = solutions.map(({ weights }) => this.fitIntercept ? weights[p] * this.interceptScaling : 0);
    }

    /** Passes over the data in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}
registerEstimator('LinearSVC', LinearSVC, {
    removed: { learningRate: 'it had no effect.' },
});
