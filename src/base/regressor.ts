import { r2Score } from "../metrics";
import { BaseEstimator, type EstimatorType } from "./estimator";

export abstract class RegressorBase extends BaseEstimator {
    public get estimatorType(): EstimatorType {
        return 'regressor';
    }
    public abstract fit(trainX: number[][], trainY: number[], sampleWeight?: number[]): void;
    public abstract predict(testX: number[][]): number[];
    public score (X: number[][], Y: number[]): number {
        return r2Score(this.predict(X), Y);
    }
}
