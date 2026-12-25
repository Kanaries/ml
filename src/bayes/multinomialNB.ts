import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { NaiveBayesBase } from './naiveBayes';
import { forEachNonZeroInRow, matrixShape, type NumericMatrix } from '../data';
import { classLogPriorFromCounts, ensureClassPrior } from './utils';

export interface MultinomialNBProps {
    alpha?: number;
    forceAlpha?: boolean;
    fitPrior?: boolean;
    classPrior?: number[] | null;
}

export class MultinomialNB extends NaiveBayesBase {
    private alpha: number;
    private forceAlpha: boolean;
    private fitPrior: boolean;
    private classPrior: number[] | null;
    private classCount: number[] = [];
    private featureCount: number[][] = [];
    private classLogPrior: number[] = [];
    private featureLogProb: number[][] = [];

    constructor(props: ParamsInput<MultinomialNBProps> = {}) {
        super();
        props = resolveProps(MultinomialNB, new.target, props);
        const { alpha = 1.0, forceAlpha = true, fitPrior = true, classPrior = null } = props;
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
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            forceAlpha: this.forceAlpha,
            fitPrior: this.fitPrior,
            classPrior: this.classPrior,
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

        for (let i = 0; i < nSamples; i++) {
            forEachNonZeroInRow(X, i, (_column, value) => {
                if (value < 0) {
                    throw new Error('MultinomialNB requires non-negative feature values');
                }
            });
            const idx = codes[i];
            forEachNonZeroInRow(X, i, (j, value) => {
                this.featureCount[idx][j] += weights[i] * value;
            });
        }

        this.featureLogProb = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        for (let c = 0; c < nClasses; c++) {
            const smoothed = this.featureCount[c].map(v => v + this.alpha);
            const denom = smoothed.reduce((acc, v) => acc + v, 0);
            for (let j = 0; j < nFeatures; j++) {
                this.featureLogProb[c][j] = Math.log(smoothed[j]) - Math.log(denom);
            }
        }

        this.classLogPrior = classLogPriorFromCounts(this.classCount, this.fitPrior, prior);
    }

    protected jointLogLikelihood(X: NumericMatrix): number[][] {
        return Array.from({ length: matrixShape(X)[0] }, (_, row) => {
            return this.classes.map((_, classIndex) => {
                let score = this.classLogPrior[classIndex];
                forEachNonZeroInRow(X, row, (j, value) => {
                    score += value * this.featureLogProb[classIndex][j];
                });
                return score;
            });
        });
    }
}
registerEstimator('MultinomialNB', MultinomialNB);
