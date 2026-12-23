import { BaseEstimator, type EstimatorType } from './estimator';

export abstract class ClusterBase extends BaseEstimator {
    protected labelsState: number[] = [];

    public get estimatorType(): EstimatorType {
        return 'cluster';
    }

    /** Find the clusters. The result is in `labels`. */
    public abstract fit(X: number[][], sampleWeight?: number[]): void;

    /** Fit and return the cluster of each sample. */
    public fitPredict(X: number[][], sampleWeight?: number[]): number[] {
        this.fit(X, sampleWeight);
        return this.labels;
    }

    /** Cluster of each training sample; -1 for noise. */
    public get labels(): number[] {
        return this.labelsState.slice();
    }

    /** @deprecated use `labels` */
    public getLabels(): number[] {
        return this.labels;
    }
}
