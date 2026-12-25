import { ClassifierBase } from '../base/classifier';
import type { NeighborHit } from './utils';
import { resolveDistanceWeights } from './utils';

/** A classifier whose prediction is a vote among training samples. */
export abstract class NeighborVoteClassifier extends ClassifierBase {
    protected trainX: number[][] = [];
    protected trainY: number[] = [];
    protected abstract weights: 'uniform' | 'distance';

    /** Training samples that vote for `sample`. */
    protected abstract voters(sample: number[]): NeighborHit[];

    /** Class probabilities of a sample without voters; may throw. */
    protected abstract sharesWithoutVoters(classes: number[]): number[];

    /** Label of a sample without voters; may throw. */
    protected abstract labelWithoutVoters(): number;

    public fit(trainX: number[][], trainY: number[]): void {
        this.trainX = trainX;
        this.trainY = trainY;
    }

    /** Total vote of each class, or null when no training sample votes. */
    private votes(sample: number[], codes: Map<number, number>): number[] | null {
        const hits = this.voters(sample);
        if (hits.length === 0) return null;
        const weights = this.weights === 'uniform' ? undefined : resolveDistanceWeights(hits.map(hit => hit.distance));
        const totals = new Array<number>(codes.size).fill(0);
        hits.forEach((hit, i) => { totals[codes.get(this.trainY[hit.index])!] += weights ? weights[i] : 1; });
        return totals;
    }

    private codes(): Map<number, number> {
        return new Map(this.getClasses().map((label, code) => [label, code]));
    }

    public predict(testX: number[][]): number[] {
        const codes = this.codes();
        const classes = Array.from(codes.keys());
        return testX.map(sample => {
            const votes = this.votes(sample, codes);
            if (votes === null) return this.labelWithoutVoters();
            // a tie goes to the smaller label
            return classes[votes.reduce((best, vote, code) => (vote > votes[best] ? code : best), 0)];
        });
    }

    /** Share of the votes for each class, columns ordered by sorted label. */
    public predictProba(testX: number[][]): number[][] {
        const codes = this.codes();
        return testX.map(sample => {
            const votes = this.votes(sample, codes);
            if (votes === null) return this.sharesWithoutVoters(Array.from(codes.keys()));
            const total = votes.reduce((sum, vote) => sum + vote, 0);
            return votes.map(vote => vote / total);
        });
    }

    public getClasses(): number[] {
        return Array.from(new Set(this.trainY)).sort((a, b) => a - b);
    }
}
