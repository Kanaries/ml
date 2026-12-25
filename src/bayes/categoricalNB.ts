import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { NaiveBayesBase } from './naiveBayes';
import { forEachNonZeroInRow, matrixRow, matrixShape, type NumericMatrix } from '../data';
import { InvalidInputError, InvalidParameterError } from '../base/errors';
import { classLogPriorFromCounts, ensureClassPrior } from './utils';

export interface CategoricalNBProps {
    alpha?: number;
    forceAlpha?: boolean;
    fitPrior?: boolean;
    classPrior?: number[] | null;
    minCategories?: number | number[] | null;
}

export class CategoricalNB extends NaiveBayesBase {
    private alpha: number;
    private forceAlpha: boolean;
    private fitPrior: boolean;
    private classPrior: number[] | null;
    private minCategories: number | number[] | null;

    private classCount: number[] = [];
    private categoryCount: number[][][] = [];
    private classLogPrior: number[] = [];
    private featureLogProb: number[][][] = [];
    private nCategories: number[] = [];

    constructor(props: ParamsInput<CategoricalNBProps> = {}) {
        super();
        props = resolveProps(CategoricalNB, new.target, props);
        const {
            alpha = 1.0,
            forceAlpha = true,
            fitPrior = true,
            classPrior = null,
            minCategories = null
        } = props;
        if (!Number.isFinite(alpha) || alpha < 0) {
            throw new InvalidParameterError('alpha must be a finite number >= 0');
        }
        this.alpha = forceAlpha ? alpha : Math.max(alpha, 1e-10);
        this.forceAlpha = forceAlpha;
        this.fitPrior = fitPrior;
        this.classPrior = classPrior;
        this.minCategories = minCategories;
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            forceAlpha: this.forceAlpha,
            fitPrior: this.fitPrior,
            classPrior: this.classPrior,
            minCategories: this.minCategories,
        };
    }

    private initCounters(X: NumericMatrix): void {
        const [nSamples, nFeatures] = matrixShape(X);
        this.nCategories = new Array(nFeatures).fill(0);
        const maxValues = new Array(nFeatures).fill(0);
        for (let i = 0; i < nSamples; i++) {
            forEachNonZeroInRow(X, i, (j, value) => {
                if (!Number.isInteger(value) || value < 0) {
                    throw new Error('CategoricalNB requires non-negative integer feature values');
                }
                if (value > maxValues[j]) maxValues[j] = value;
            });
        }
        for (let j = 0; j < nFeatures; j++) {
            let minCat = 0;
            if (this.minCategories === null) {
                minCat = 0;
            } else if (typeof this.minCategories === 'number') {
                minCat = this.minCategories;
            } else {
                minCat = this.minCategories[j];
            }
            this.nCategories[j] = Math.max(maxValues[j] + 1, minCat);
        }
        const nClasses = this.classes.length;
        this.categoryCount = [];
        this.featureLogProb = [];
        for (let j = 0; j < nFeatures; j++) {
            const cats = this.nCategories[j];
            const mat = Array.from({ length: nClasses }, () => new Array(cats).fill(0));
            this.categoryCount.push(mat.map(row => row.slice()));
            this.featureLogProb.push(mat.map(row => row.slice()));
        }
    }

    public fit(trainX: NumericMatrix, trainY: number[], sampleWeight?: number[]): void {
        const { classes, codes, weights, classCount } = this.encodeTargets(trainY, sampleWeight);
        this.classes = classes;
        this.classCount = classCount;
        this.initCounters(trainX);
        const [nSamples, nFeatures] = matrixShape(trainX);

        // Implicit sparse zeros are category 0 for every feature.
        for (let j = 0; j < nFeatures; j++) {
            for (let c = 0; c < this.classes.length; c++) this.categoryCount[j][c][0] = this.classCount[c];
        }
        for (let i = 0; i < nSamples; i++) {
            const ci = codes[i];
            forEachNonZeroInRow(trainX, i, (j, value) => {
                if (value >= this.nCategories[j]) return;
                this.categoryCount[j][ci][0] -= weights[i];
                this.categoryCount[j][ci][value] += weights[i];
            });
        }

        const nClasses = this.classes.length;
        const prior = ensureClassPrior(this.classPrior, nClasses, 'classPrior');
        this.classLogPrior = classLogPriorFromCounts(this.classCount, this.fitPrior, prior);

        for (let j = 0; j < nFeatures; j++) {
            for (let c = 0; c < nClasses; c++) {
                for (let k = 0; k < this.nCategories[j]; k++) {
                    const count = this.categoryCount[j][c][k];
                    const denom = this.classCount[c] + this.nCategories[j] * this.alpha;
                    this.featureLogProb[j][c][k] = Math.log((count + this.alpha) / denom);
                }
            }
        }
    }

    protected jointLogLikelihood(X: NumericMatrix): number[][] {
        return Array.from({ length: matrixShape(X)[0] }, (_, i) => {
            const row = matrixRow(X, i);
            const scores = this.classLogPrior.slice();
            row.forEach((category, j) => {
                if (!Number.isInteger(category) || category < 0) {
                    throw new InvalidInputError('CategoricalNB requires non-negative integer feature values');
                }
                // A category that was not seen in fit says nothing about the class.
                if (category >= this.nCategories[j]) return;
                for (let c = 0; c < scores.length; c++) scores[c] += this.featureLogProb[j][c][category];
            });
            return scores;
        });
    }
}
registerEstimator('CategoricalNB', CategoricalNB);
