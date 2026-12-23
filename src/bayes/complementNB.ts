import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { NaiveBayesBase } from './naiveBayes';
import { forEachNonZeroInRow, matrixShape, type NumericMatrix } from '../data';
import { classLogPriorFromCounts, ensureClassPrior } from './utils';

export interface ComplementNBProps {
    alpha?: number;
    forceAlpha?: boolean;
    fitPrior?: boolean;
    classPrior?: number[] | null;
    norm?: boolean;
}

export class ComplementNB extends NaiveBayesBase {
    private alpha: number;
    private forceAlpha: boolean;
    private fitPrior: boolean;
    private classPrior: number[] | null;
    private norm: boolean;
    private classCount: number[] = [];
    private featureCount: number[][] = [];
    private featureAll: number[] = [];
    private classLogPrior: number[] = [];
    private featureLogProb: number[][] = [];

    constructor(props: ParamsInput<ComplementNBProps> = {}) {
        super();
        props = resolveProps(ComplementNB, new.target, props);
        const { alpha = 1.0, forceAlpha = true, fitPrior = true, classPrior = null, norm = false } = props;
        if (!Number.isFinite(alpha) || alpha < 0) {
            throw new InvalidParameterError('alpha must be a finite number >= 0');
        }
        if (classPrior) {
            ensureClassPrior(classPrior, classPrior.length, 'classPrior');
        }
        this.alpha = forceAlpha ? alpha : Math.max(alpha, 1e-10);
        this.forceAlpha = forceAlpha;
        this.fitPrior = fitPrior;
        this.classPrior = classPrior;
        this.norm = norm;
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            forceAlpha: this.forceAlpha,
            fitPrior: this.fitPrior,
            classPrior: this.classPrior,
            norm: this.norm,
        };
    }

    public fit(X: NumericMatrix, y: number[], sampleWeight?: number[]): void {
        const { classes, codes, weights, classCount } = this.encodeTargets(y, sampleWeight);
        const nClasses = classes.length;
        const [nSamples, nFeatures] = matrixShape(X);
        const prior = ensureClassPrior(this.classPrior, nClasses, 'classPrior');

        this.classes = classes;
        this.classCount = classCount;
        this.featureCount = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        this.featureAll = new Array(nFeatures).fill(0);

        for (let i = 0; i < nSamples; i++) {
            forEachNonZeroInRow(X, i, (_column, value) => {
                if (value < 0) {
                    throw new Error('ComplementNB requires non-negative feature values');
                }
            });
            const idx = codes[i];
            forEachNonZeroInRow(X, i, (j, value) => {
                this.featureCount[idx][j] += weights[i] * value;
                this.featureAll[j] += weights[i] * value;
            });
        }

        this.classLogPrior = classLogPriorFromCounts(this.classCount, this.fitPrior, prior);
        this.featureLogProb = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));

        for (let c = 0; c < nClasses; c++) {
            const compCount = this.featureAll.map((total, j) => total + this.alpha - this.featureCount[c][j]);
            const rowSum = compCount.reduce((acc, v) => acc + v, 0);
            const logged = compCount.map(v => Math.log(v / rowSum));
            const sumLogged = logged.reduce((acc, v) => acc + v, 0);
            for (let j = 0; j < nFeatures; j++) {
                this.featureLogProb[c][j] = this.norm ? logged[j] / sumLogged : -logged[j];
            }
        }

    }

    protected jointLogLikelihood(X: NumericMatrix): number[][] {
        // sklearn's ComplementNB JLL is X @ feature_log_prob.T with NO class
        // prior term (complement weights replace the prior to resist class
        // imbalance); the prior is only added in the degenerate single-class case.
        const singleClass = this.classes.length === 1;
        return Array.from({ length: matrixShape(X)[0] }, (_, row) => {
            return this.classes.map((_, classIndex) => {
                let score = singleClass ? this.classLogPrior[classIndex] : 0;
                forEachNonZeroInRow(X, row, (j, value) => {
                    score += value * this.featureLogProb[classIndex][j];
                });
                return score;
            });
        });
    }
}
registerEstimator('ComplementNB', ComplementNB);
