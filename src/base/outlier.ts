import { BaseEstimator, type EstimatorType } from './estimator';

export abstract class OutlierBase extends BaseEstimator {
    public get estimatorType(): EstimatorType {
        return 'outlier';
    }
    public abstract fit (samplesX: number[][]): void;
    public abstract predict(samplesX: number[][]): number[];
    public fitPredict (samplesX: number[][]): number[] {
        this.fit(samplesX);
        return this.predict(samplesX);
    }
}
