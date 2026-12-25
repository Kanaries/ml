import { InvalidParameterError } from '../base/errors';
import { OutlierBase } from '../base/outlier';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Sampling, assert, createRandomGenerator } from '../utils';
import { defineHiddenField } from '../tree/utils';
import { EULER } from '../constants';

export interface IsolationForestProps {
    /** Samples drawn for each tree; all of them when there are fewer. */
    maxSamples?: number;
    nEstimators?: number;
    /** Expected share of outliers in the training data, or `auto` for a fixed threshold. */
    contamination?: 'auto' | number;
    randomState?: number;
}

/** Parameter names of 1.x that differ by more than casing. */
interface IsolationForestPropsAliases {
    /** @deprecated Use `maxSamples`. */
    subsampling_size?: IsolationForestProps['maxSamples'];
    /** @deprecated Use `nEstimators`. */
    tree_num?: IsolationForestProps['nEstimators'];
}
interface IITree {
    field: number;
    exNode: boolean;
    value: number;
    size: number;
    left?: IITree | null;
    right?: IITree | null;
}
export class IsolationForest extends OutlierBase {
    private maxDepth: number;
    private iforest: IITree[];
    private maxSamples: number;
    private nEstimators: number;
    private contamination: 'auto' | number;
    private randomState?: number;
    private rng: () => number;
    // effective subsample size (psi) from the last fit; the user-supplied
    // maxSamples is never overwritten
    private fittedPsi: number;
    // samples with scoreSamples below it are outliers: -0.5, or a quantile of
    // the training scores when contamination is a number (sklearn's offset_)
    private offset: number;
    public constructor (props?: ParamsInput<IsolationForestProps> & IsolationForestPropsAliases);
    /** @deprecated positional form; prefer the props-object constructor */
    public constructor (maxSamples?: number, nEstimators?: number, contamination?: 'auto' | number, randomState?: number);
    public constructor (arg0: IsolationForestProps | number = {}, nEstimatorsArg: number = 100, contaminationArg: 'auto' | number = 'auto', randomStateArg?: number) {
        super();
        const props: IsolationForestProps = typeof arg0 === 'number'
            ? { maxSamples: arg0, nEstimators: nEstimatorsArg, contamination: contaminationArg, randomState: randomStateArg }
            : resolveProps(IsolationForest, new.target, arg0);
        const { maxSamples = 256, nEstimators = 100, contamination = 'auto', randomState } = props;
        if (!Number.isInteger(maxSamples) || maxSamples < 1) throw new InvalidParameterError('maxSamples must be an integer >= 1');
        if (!Number.isInteger(nEstimators) || nEstimators < 1) throw new InvalidParameterError('nEstimators must be an integer >= 1');
        if (contamination !== 'auto' && !(contamination > 0 && contamination <= 0.5)) {
            throw new InvalidParameterError("contamination must be 'auto' or a number in (0, 0.5]");
        }
        this.iforest = [];
        this.maxSamples = maxSamples;
        this.nEstimators = nEstimators;
        this.contamination = contamination;
        this.randomState = randomState;
        // hidden (non-enumerable) so serialization only sees plain data;
        // fit() reseeds from randomState so refits reproduce
        defineHiddenField(this, 'rng', Math.random);
        this.fittedPsi = 0;
        this.offset = -0.5;
    }

    public getParams(): Params {
        return {
            maxSamples: this.maxSamples,
            nEstimators: this.nEstimators,
            contamination: this.contamination,
            randomState: this.randomState,
        };
    }
    private iTree (samples: number[][], depth: number): IITree {
        const leaf: IITree = { field: 0, exNode: true, value: 0, size: samples.length, left: null, right: null };
        if (samples.length <= 1 || depth >= this.maxDepth) return leaf;
        // Draw a feature that still varies; a constant one cannot isolate anything.
        const varying: [field: number, min: number, max: number][] = [];
        for (let j = 0; j < samples[0].length; j++) {
            let min = Infinity;
            let max = -Infinity;
            for (const sample of samples) {
                min = Math.min(min, sample[j]);
                max = Math.max(max, sample[j]);
            }
            if (min < max) varying.push([j, min, max]);
        }
        if (varying.length === 0) return leaf;
        const [fieldIndex, min, max] = varying[Math.floor(this.rng() * varying.length)];
        // in (min, max], so that both sides get at least one sample
        const splitValue = max - (max - min) * this.rng();
        let itree: IITree = {
            field: fieldIndex,
            exNode: false,
            value: splitValue,
            size: samples.length,
            left: null,
            right: null
        }
        itree.left = this.iTree(samples.filter(s => s[fieldIndex] < splitValue), depth + 1);
        itree.right = this.iTree(samples.filter(s => s[fieldIndex] >= splitValue), depth + 1);
        return itree;
    }

    private pathLength(x: number[], itree: IITree, depth: number): number {
        if (itree.exNode || depth >= this.maxDepth) {
            return IsolationForest.AFS(itree.size);
        }
        const fieldIndex = itree.field;
        if (x[fieldIndex] < itree.value) return this.pathLength(x, itree.left, depth + 1) + 1;
        return this.pathLength(x, itree.right, depth + 1) + 1;
    }


    private iForest (samples: number[][], psi: number): IITree[] {
        assert(samples.length > 0, 'isolation forest requires non-empty samples');
        for (let i = 0; i < this.nEstimators; i++){
            const subsamples = Sampling.std(samples, psi, this.rng);
            const itree = this.iTree(subsamples, 0);
            this.iforest.push(itree);
        }
        return this.iforest;
    }

    /**
     * average unsuccessful searches in BST (Preiss, 1999)
     * @param Psi
    */
    public static AFS(Psi: number): number {
        if (Psi > 2) return 2 * (Math.log(Psi - 1) + EULER) - 2 * (Psi - 1) / Psi;
        if (Psi === 2) return 1;
        return 0;
    }

    /**
     * linearly interpolated quantile, q in [0, 1]
     */
    private static quantile(values: number[], q: number): number {
        const sorted = values.slice().sort((a, b) => a - b);
        const pos = (sorted.length - 1) * Math.min(Math.max(q, 0), 1);
        const lo = Math.floor(pos);
        const hi = Math.ceil(pos);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    }

    /** Anomaly score of one sample, from 0 to 1; higher is more anomalous. */
    public anomalyScore(x: number[]): number {
        assert(this.iforest.length > 0, 'isolation forest must be fitted before scoring');
        const { iforest, fittedPsi } = this;
        let avgPathLength = 0;
        for (let  i = 0; i < iforest.length; i++) {
            avgPathLength += this.pathLength(x, iforest[i], 0);
        }
        avgPathLength /= iforest.length;
        // one training sample says nothing, so every score is the threshold
        if (fittedPsi === 1) return 0.5;
        return Math.pow(2, -avgPathLength / IsolationForest.AFS(fittedPsi));
    }

    public fit (samplesX: number[][]) {
        assert(samplesX.length > 0, 'isolation forest requires non-empty samples');
        this.iforest = [];
        defineHiddenField(this, 'rng', createRandomGenerator(this.randomState));
        const psi = Math.min(this.maxSamples, samplesX.length);
        this.fittedPsi = psi;
        this.maxDepth = Math.ceil(Math.log2(Math.max(psi, 2)));
        this.iForest(samplesX, psi);
        this.offset = this.contamination === 'auto'
            ? -0.5
            : IsolationForest.quantile(this.scoreSamples(samplesX), this.contamination);
    }

    /** Minus the anomaly score: from -1 for clear outliers to 0. */
    public scoreSamples(X: number[][]): number[] {
        return X.map(row => -this.anomalyScore(row));
    }

    /** Negative for outliers, positive for inliers. */
    public decisionFunction(X: number[][]): number[] {
        return this.scoreSamples(X).map(score => score - this.offset);
    }

    /** -1 for outliers, 1 for inliers. */
    public predict(X: number[][]): number[] {
        return this.decisionFunction(X).map(score => (score < 0 ? -1 : 1));
    }
}
registerEstimator('IsolationForest', IsolationForest, { aliases: { subsamplingSize: 'maxSamples', treeNum: 'nEstimators' } });
