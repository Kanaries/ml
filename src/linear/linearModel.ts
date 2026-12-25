import { leastSquaresQR, reduceQR, solveUpperTriangular } from '../algebra/lstsq';
import { ClassifierBase } from '../base/classifier';
import { NotFittedError } from '../base/errors';
import { estimatorName } from '../base/estimator';
import { RegressorBase } from '../base/regressor';
import { lstsq } from '../matrix/solvers';

/** `X w + intercept` for one weight vector. */
export function linearPredict(X: number[][], coef: ArrayLike<number>, intercept: number): number[] {
    return X.map(row => {
        let total = intercept;
        for (let j = 0; j < coef.length; j++) total += coef[j] * row[j];
        return total;
    });
}

/** A regressor that predicts `X coef + intercept`. */
export abstract class LinearRegressorBase extends RegressorBase {
    protected coefState: number[] = [];
    /** Constant term of the fitted model. */
    public intercept = 0;

    public predict(X: number[][]): number[] {
        if (this.coefState.length === 0) throw new NotFittedError(`${estimatorName(this)}: the model is not fitted.`);
        return linearPredict(X, this.coefState, this.intercept);
    }

    public get coef(): number[] {
        return this.coefState.slice();
    }
}

/**
 * A classifier with one score `x . weights[k] + biases[k]` per class, or a
 * single score for the larger label when there are two classes.
 */
export abstract class LinearClassifierBase extends ClassifierBase {
    protected classes: number[] = [];
    protected weights: number[][] = [];
    protected biases: number[] = [];

    /** Sorted class labels, and for each score the class it is positive for. */
    protected startFit(y: number[]): { classes: number[]; positives: number[] } {
        const classes = Array.from(new Set(y)).sort((a, b) => a - b);
        if (classes.length < 2) throw new Error(`${estimatorName(this)} requires at least 2 classes, got ${classes.length}`);
        return { classes, positives: classes.length === 2 ? [classes[1]] : classes };
    }

    private scoreColumns(X: number[][]): number[][] {
        if (this.weights.length === 0) throw new NotFittedError(`${estimatorName(this)}: the model is not fitted.`);
        return this.weights.map((weights, k) => linearPredict(X, weights, this.biases[k]));
    }

    /**
     * Signed distance to the decision boundary: one number per sample for two
     * classes (positive for the larger label), one number per class otherwise.
     */
    public decisionFunction(X: number[][]): number[] | number[][] {
        const columns = this.scoreColumns(X);
        return columns.length === 1 ? columns[0] : X.map((_, i) => columns.map(column => column[i]));
    }

    public predict(X: number[][]): number[] {
        const columns = this.scoreColumns(X);
        if (columns.length === 1) return columns[0].map(score => this.classes[score > 0 ? 1 : 0]);
        return X.map((_, i) => {
            let best = 0;
            for (let k = 1; k < columns.length; k++) if (columns[k][i] > columns[best][i]) best = k;
            return this.classes[best];
        });
    }

    public getClasses(): number[] {
        return this.classes.slice();
    }

    /** One weight per feature for two classes, one row per class otherwise. */
    public get coef(): number[] | number[][] {
        return this.weights.length === 1 ? this.weights[0].slice() : this.weights.map(row => row.slice());
    }

    /** One constant term for two classes, one per class otherwise. */
    public get intercept(): number | number[] {
        return this.biases.length === 1 ? this.biases[0] : this.biases.slice();
    }
}

export interface CenteredProblem {
    /** Rows of X minus the column means, times the square root of the weight. */
    rows: number[][];
    /** y minus its mean, times the square root of the weight. */
    target: number[];
    xMean: number[];
    yMean: number;
    /** Sum of the weights; the number of samples without weights. */
    totalWeight: number;
}

/**
 * Columns with one value in all samples that count, up to the rounding of a sum
 * or two. Without its mean such a column is only noise, which must not be fitted.
 */
export function constantColumns(X: number[][], sampleWeight?: ArrayLike<number>): boolean[] {
    const rows = sampleWeight ? X.filter((_, i) => sampleWeight[i] > 0) : X;
    return rows[0].map((value, j) => {
        const limit = 8 * Number.EPSILON * Math.abs(value);
        return rows.every(row => Math.abs(row[j] - value) <= limit);
    });
}

/** Remove the (weighted) means, which removes an unpenalized intercept from the problem. */
export function centerProblem(X: number[][], y: number[], fitIntercept: boolean, sampleWeight?: ArrayLike<number>): CenteredProblem {
    const n = X.length;
    const p = X[0].length;
    const xMean = new Array<number>(p).fill(0);
    let yMean = 0;
    let totalWeight = 0;
    for (let i = 0; i < n; i++) totalWeight += sampleWeight ? sampleWeight[i] : 1;
    if (fitIntercept) {
        for (let i = 0; i < n; i++) {
            const share = (sampleWeight ? sampleWeight[i] : 1) / totalWeight;
            // relative to the first row, which keeps the digits of columns with a large offset
            for (let j = 0; j < p; j++) xMean[j] += share * (X[i][j] - X[0][j]);
            yMean += share * (y[i] - y[0]);
        }
        for (let j = 0; j < p; j++) xMean[j] += X[0][j];
        yMean += y[0];
    }
    const root = Array.from({ length: n }, (_, i) => sampleWeight ? Math.sqrt(sampleWeight[i]) : 1);
    const constant = fitIntercept ? constantColumns(X, sampleWeight) : new Array<boolean>(p).fill(false);
    return {
        rows: X.map((row, i) => row.map((value, j) => constant[j] ? 0 : root[i] * (value - xMean[j]))),
        target: y.map((value, i) => root[i] * (value - yMean)),
        xMean,
        yMean,
        totalWeight,
    };
}

/** Constant term of a model fitted on a centered problem. */
export function centeredIntercept({ xMean, yMean }: CenteredProblem, coef: number[]): number {
    return xMean.reduce((total, mean, j) => total - mean * coef[j], yMean);
}

/**
 * Least squares for any shape and rank. When the solution is not unique, it is
 * the one with the smallest norm, as in LAPACK's gelsd and scikit-learn.
 */
export function minimumNormLeastSquares(A: number[][], b: number[]): number[] {
    const n = A.length;
    const p = A[0].length;
    const qr = leastSquaresQR(A, b);
    if (qr !== false) {
        const diagonal = qr.R.map((row, j) => Math.abs(row[j]));
        // Without column pivoting a small pivot only hints at the rank, so
        // anything close to singular goes to the SVD.
        if (Math.min(...diagonal) > 1e-8 * Math.max(...diagonal)) return solveUpperTriangular(qr.R, qr.qtb);
    }
    const { R, qtb } = n > p ? reduceQR(A, b) : { R: A, qtb: b };
    return lstsq(R, qtb, { rcond: Math.max(n, p) * Number.EPSILON }).solution;
}

/** Minimizes `|target - rows w|^2 + alpha |w|^2`. */
export function ridgeLeastSquares({ rows, target }: CenteredProblem, alpha: number): number[] {
    if (alpha === 0) return minimumNormLeastSquares(rows, target);
    // Extra rows sqrt(alpha) * I keep the condition number of X, which the
    // normal equations would square.
    const p = rows[0].length;
    const root = Math.sqrt(alpha);
    const penalty = Array.from({ length: p }, (_, j) => {
        const row = new Array<number>(p).fill(0);
        row[j] = root;
        return row;
    });
    return minimumNormLeastSquares([...rows, ...penalty], [...target, ...new Array<number>(p).fill(0)]);
}

/**
 * Cyclic coordinate descent for
 * `|target - rows w|^2 / (2 totalWeight) + l1 |w|_1 + l2 / 2 |w|^2`.
 * It stops when a pass moves no prediction by more than `tol` standard
 * deviations of the target and, with an L1 penalty, the duality gap is at most
 * `tol` times the variance of the target. Neither depends on the units.
 */
export function coordinateDescent(
    { rows, target, totalWeight }: CenteredProblem,
    l1: number,
    l2: number,
    maxIter: number,
    tol: number,
): { coef: number[]; nIter: number; converged: boolean } {
    const n = rows.length;
    const p = rows[0].length;
    const columns = Array.from({ length: p }, (_, j) => Float64Array.from(rows, row => row[j]));
    const curvature = columns.map(column => column.reduce((total, value) => total + value * value, 0) / totalWeight);
    const residual = Float64Array.from(target);
    const coef = new Array<number>(p).fill(0);
    const variance = residual.reduce((total, value) => total + value * value, 0) / totalWeight;
    const smallestChange = tol * Math.sqrt(variance);

    /** Upper bound of the distance to the optimum, after scikit-learn. */
    const dualityGap = (): number => {
        let norm = 0;
        let product = 0;
        for (let i = 0; i < n; i++) {
            norm += residual[i] * residual[i] / totalWeight;
            product += residual[i] * target[i] / totalWeight;
        }
        let steepest = 0;
        let l1Norm = 0;
        let l2Norm = 0;
        for (let j = 0; j < p; j++) {
            let slope = -l2 * coef[j];
            for (let i = 0; i < n; i++) slope += columns[j][i] * residual[i] / totalWeight;
            steepest = Math.max(steepest, Math.abs(slope));
            l1Norm += Math.abs(coef[j]);
            l2Norm += coef[j] * coef[j];
        }
        const shrink = steepest > l1 ? l1 / steepest : 1;
        return norm * (1 + shrink * shrink) / 2 + l1 * l1Norm - shrink * product + l2 * (1 + shrink * shrink) * l2Norm / 2;
    };

    for (let nIter = 1; nIter <= maxIter; nIter++) {
        let largestChange = 0;
        for (let j = 0; j < p; j++) {
            const denominator = curvature[j] + l2;
            if (denominator === 0) continue;
            const column = columns[j];
            let rho = 0;
            for (let i = 0; i < n; i++) rho += column[i] * residual[i];
            rho = rho / totalWeight + curvature[j] * coef[j];
            const next = Math.sign(rho) * Math.max(Math.abs(rho) - l1, 0) / denominator;
            const change = next - coef[j];
            if (change === 0) continue;
            for (let i = 0; i < n; i++) residual[i] -= change * column[i];
            coef[j] = next;
            largestChange = Math.max(largestChange, Math.abs(change) * Math.sqrt(curvature[j]));
        }
        if (largestChange <= smallestChange && (l1 === 0 || dualityGap() <= tol * variance)) return { coef, nIter, converged: true };
    }
    return { coef, nIter: maxIter, converged: false };
}
