import { ClassifierBase } from '../../base';
import { Params, registerEstimator } from '../../base/estimator';

/** Binary classifier exposing only decisionFunction (margin = x0 - midpoint). */
export class MarginClassifier extends ClassifierBase {
    private classes: number[] = [];
    private midpoint = 0;
    private fitted = false;

    constructor(_props: Record<string, never> = {}) {
        super();
    }

    public getParams(): Params {
        return {};
    }

    public fit(X: number[][], y: number[]): void {
        this.classes = Array.from(new Set(y)).sort((a, b) => a - b);
        if (this.classes.length !== 2) {
            throw new Error('MarginClassifier is binary-only');
        }
        const meanOf = (label: number): number => {
            const rows = X.filter((_, i) => y[i] === label);
            return rows.reduce((s, r) => s + r[0], 0) / rows.length;
        };
        this.midpoint = (meanOf(this.classes[0]) + meanOf(this.classes[1])) / 2;
        this.fitted = true;
    }

    public decisionFunction(X: number[][]): number[] {
        if (!this.fitted) throw new Error('MarginClassifier must be fitted first');
        return X.map((row) => row[0] - this.midpoint);
    }

    public predict(X: number[][]): number[] {
        return this.decisionFunction(X).map((v) => (v > 0 ? this.classes[1] : this.classes[0]));
    }
}
registerEstimator('test.MarginClassifier', MarginClassifier);
