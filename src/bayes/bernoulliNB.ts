import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { NaiveBayesBase } from './naiveBayes';
import { forEachNonZeroInRow, matrixShape, type NumericMatrix } from '../data';
import { classLogPriorFromCounts, ensureClassPrior } from './utils';

export interface BernoulliNBProps {
    alpha?: number;
    binarize?: number | null;
    fitPrior?: boolean;
    classPrior?: number[] | null;
}

export class BernoulliNB extends NaiveBayesBase {
    private alpha: number;
    private binarize: number | null;
    private fitPrior: boolean;
    private classPrior: number[] | null;

    private classCount: number[] = [];
    private featureCount: number[][] = [];
    private classLogPrior: number[] = [];
    private featureLogProb: number[][] = [];
    private negLogProb: number[][] = [];

    constructor(props: ParamsInput<BernoulliNBProps> = {}) {
        super();
        props = resolveProps(BernoulliNB, new.target, props);
        const { alpha = 1.0, binarize = 0.0, fitPrior = true, classPrior = null } = props;
        if (!Number.isFinite(alpha) || alpha < 0) {
            throw new InvalidParameterError('alpha must be a finite number >= 0');
        }
        this.alpha = alpha;
        this.binarize = binarize;
        this.fitPrior = fitPrior;
        this.classPrior = classPrior;
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            binarize: this.binarize,
            fitPrior: this.fitPrior,
            classPrior: this.classPrior,
        };
    }

    private transformedValue(value: number): number {
        return this.binarize === null ? value : (value > this.binarize ? 1 : 0);
    }

    public fit(trainX: NumericMatrix, trainY: number[], sampleWeight?: number[]): void {
        const { classes, codes, weights, classCount } = this.encodeTargets(trainY, sampleWeight);
        this.classes = classes;
        const nClasses = this.classes.length;
        const [nSamples, nFeatures] = matrixShape(trainX);
        const prior = ensureClassPrior(this.classPrior, nClasses, 'classPrior');

        this.classCount = classCount;
        this.featureCount = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));

        // A negative threshold makes implicit sparse zeros active. In the
        // binarize=null case raw feature values are retained, matching
        // sklearn's Y.T @ X feature counts.
        const implicitValue = this.transformedValue(0);
        if (implicitValue !== 0) {
            for (let c = 0; c < nClasses; c++) {
                this.featureCount[c].fill(this.classCount[c] * implicitValue);
            }
        }
        for (let i = 0; i < nSamples; i++) {
            const idx = codes[i];
            forEachNonZeroInRow(trainX, i, (j, value) => {
                this.featureCount[idx][j] += weights[i] * (this.transformedValue(value) - implicitValue);
            });
        }

        // class log prior
        this.classLogPrior = classLogPriorFromCounts(this.classCount, this.fitPrior, prior);

        // feature log prob
        this.featureLogProb = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        this.negLogProb = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        for (let i = 0; i < nClasses; i++) {
            for (let j = 0; j < nFeatures; j++) {
                const fc = this.featureCount[i][j];
                const cc = this.classCount[i];
                const prob = (fc + this.alpha) / (cc + 2 * this.alpha);
                this.featureLogProb[i][j] = Math.log(prob);
                this.negLogProb[i][j] = Math.log(1 - prob);
            }
        }
    }

    protected jointLogLikelihood(X: NumericMatrix): number[][] {
        const [nSamples, nFeatures] = matrixShape(X);
        const nClasses = this.classes.length;
        const jll: number[][] = Array.from({ length: nSamples }, () => new Array(nClasses).fill(0));
        const implicitValue = this.transformedValue(0);
        const baselineTotals = this.classes.map((_, c) => {
            let total = this.classLogPrior[c];
            for (let j = 0; j < nFeatures; j++) {
                total += implicitValue * this.featureLogProb[c][j]
                    + (1 - implicitValue) * this.negLogProb[c][j];
            }
            return total;
        });
        for (let i = 0; i < nSamples; i++) {
            for (let c = 0; c < nClasses; c++) {
                let sum = baselineTotals[c];
                forEachNonZeroInRow(X, i, (j, value) => {
                    const delta = this.transformedValue(value) - implicitValue;
                    sum += delta * (this.featureLogProb[c][j] - this.negLogProb[c][j]);
                });
                jll[i][c] = sum;
            }
        }
        return jll;
    }
}
registerEstimator('BernoulliNB', BernoulliNB);
