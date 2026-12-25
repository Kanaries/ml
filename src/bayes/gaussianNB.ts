import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { NaiveBayesBase } from './naiveBayes';
import { forEachNonZeroInRow, matrixRow, matrixShape, type NumericMatrix } from '../data';
import { ensureClassPrior } from './utils';

export interface GaussianNBProps {
    priors?: number[] | null;
    varSmoothing?: number;
}

export class GaussianNB extends NaiveBayesBase {
    private priors: number[] | null;
    private varSmoothing: number;
    private theta: number[][] = [];
    private variances: number[][] = [];
    private classPrior: number[] = [];
    private epsilon = 1e-9;

    constructor(props: ParamsInput<GaussianNBProps> = {}) {
        super();
        props = resolveProps(GaussianNB, new.target, props);
        const { priors = null, varSmoothing = 1e-9 } = props;
        if (!Number.isFinite(varSmoothing) || varSmoothing < 0) {
            throw new InvalidParameterError('varSmoothing must be a finite number >= 0');
        }
        if (priors) {
            ensureClassPrior(priors, priors.length, 'priors');
        }
        this.priors = priors;
        this.varSmoothing = varSmoothing;
    }

    public getParams(): Params {
        return { priors: this.priors, varSmoothing: this.varSmoothing };
    }

    public fit(X: NumericMatrix, y: number[], sampleWeight?: number[]): void {
        const { classes, codes, weights, classCount } = this.encodeTargets(y, sampleWeight);
        const nClasses = classes.length;
        const [nSamples, nFeatures] = matrixShape(X);
        const priors = ensureClassPrior(this.priors, nClasses, 'priors');

        const totalSum = new Array(nFeatures).fill(0);
        const totalNnz = new Array(nFeatures).fill(0);
        for (let i = 0; i < nSamples; i++) forEachNonZeroInRow(X, i, (j, value) => {
            totalSum[j] += value;
            totalNnz[j] += 1;
        });
        const totalMean = totalSum.map(sum => sum / nSamples);
        const totalCentered = totalMean.map((mean, j) => (nSamples - totalNnz[j]) * mean * mean);
        for (let i = 0; i < nSamples; i++) forEachNonZeroInRow(X, i, (j, value) => {
            const diff = value - totalMean[j];
            totalCentered[j] += diff * diff;
        });
        const featureVar = totalCentered.map(sum => sum / nSamples);
        let maxFeatureVariance = 0;
        for (const variance of featureVar) {
            if (variance > maxFeatureVariance) maxFeatureVariance = variance;
        }
        this.epsilon = this.varSmoothing * maxFeatureVariance;

        this.theta = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        this.variances = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        const sums = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));
        const nonZeroWeight = Array.from({ length: nClasses }, () => new Array(nFeatures).fill(0));

        for (let i = 0; i < nSamples; i++) {
            const c = codes[i];
            forEachNonZeroInRow(X, i, (j, value) => {
                sums[c][j] += weights[i] * value;
                nonZeroWeight[c][j] += weights[i];
            });
        }
        for (let c = 0; c < nClasses; c++) {
            for (let j = 0; j < nFeatures; j++) {
                const mean = sums[c][j] / classCount[c];
                this.theta[c][j] = mean;
                this.variances[c][j] = (classCount[c] - nonZeroWeight[c][j]) * mean * mean;
            }
        }
        for (let i = 0; i < nSamples; i++) {
            const c = codes[i];
            forEachNonZeroInRow(X, i, (j, value) => {
                const diff = value - this.theta[c][j];
                this.variances[c][j] += weights[i] * diff * diff;
            });
        }
        for (let c = 0; c < nClasses; c++) for (let j = 0; j < nFeatures; j++) {
            this.variances[c][j] = this.variances[c][j] / classCount[c] + this.epsilon;
        }

        this.classPrior = priors ?? classCount.map(count => count / classCount.reduce((sum, value) => sum + value, 0));
        this.classes = classes;
    }

    protected jointLogLikelihood(X: NumericMatrix): number[][] {
        return Array.from({ length: matrixShape(X)[0] }, (_, i) => {
            const row = matrixRow(X, i);
            return this.classes.map((_, classIndex) => {
                let score = Math.log(this.classPrior[classIndex]);
                for (let j = 0; j < row.length; j++) {
                    const variance = this.variances[classIndex][j];
                    const diff = row[j] - this.theta[classIndex][j];
                    score += -0.5 * Math.log(2 * Math.PI * variance);
                    score += -0.5 * (diff * diff) / variance;
                }
                return score;
            });
        });
    }
}
registerEstimator('GaussianNB', GaussianNB);
