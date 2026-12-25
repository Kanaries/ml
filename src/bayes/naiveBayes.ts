import { ClassifierBase } from '../base/classifier';
import { InvalidInputError, NotFittedError } from '../base/errors';
import { estimatorName } from '../base/estimator';
import type { NumericMatrix } from '../data';
import { argmax, sortedUniqueLabels } from './utils';

/** What the naive Bayes classifiers share: everything after the class scores. */
export abstract class NaiveBayesBase extends ClassifierBase {
    public readonly acceptedInputKinds = ['dense', 'csr'] as const;
    protected classes: number[] = [];

    /** Log prior plus log likelihood of every class, one row per sample. */
    protected abstract jointLogLikelihood(X: NumericMatrix): number[][];

    /**
     * The sorted labels, the class index and weight of each sample, and the
     * total weight of each class.
     */
    protected encodeTargets(y: number[], sampleWeight?: number[]): { classes: number[]; codes: number[]; weights: number[]; classCount: number[] } {
        const classes = sortedUniqueLabels(y);
        const index = new Map(classes.map((label, code) => [label, code]));
        const codes = y.map(label => index.get(label)!);
        const weights = sampleWeight ? Array.from(sampleWeight) : new Array<number>(y.length).fill(1);
        const classCount = new Array<number>(classes.length).fill(0);
        codes.forEach((code, i) => { classCount[code] += weights[i]; });
        const empty = classCount.indexOf(0);
        if (empty !== -1) {
            throw new InvalidInputError(`${estimatorName(this)}.fit: every sample of class ${classes[empty]} has a sampleWeight of 0.`);
        }
        return { classes, codes, weights, classCount };
    }

    private classScores(X: NumericMatrix): number[][] {
        if (this.classes.length === 0) throw new NotFittedError(`${estimatorName(this)}: the model is not fitted.`);
        return this.jointLogLikelihood(X);
    }

    public predict(X: NumericMatrix): number[] {
        return this.classScores(X).map(scores => this.classes[argmax(scores)]);
    }

    /** Class probabilities, columns ordered by sorted label. */
    public predictProba(X: NumericMatrix): number[][] {
        return this.classScores(X).map(scores => {
            const largest = Math.max(...scores);
            const exponentials = scores.map(score => Math.exp(score - largest));
            const total = exponentials.reduce((sum, value) => sum + value, 0);
            return exponentials.map(value => value / total);
        });
    }

    public getClasses(): number[] {
        return this.classes.slice();
    }
}
