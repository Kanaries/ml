import type { BaseEstimator } from '../base';
import type { FeatureImportanceCapability } from '../base/capabilities';
import { createRandomGenerator } from '../utils';

export interface ForestMember extends BaseEstimator, FeatureImportanceCapability {
    fit(X: number[][], y: number[], sampleWeight?: number[]): void;
    predict(X: number[][]): number[];
}

export interface ForestFitOptions<TMember extends ForestMember> {
    nEstimators: number;
    bootstrap: boolean;
    randomState?: number;
    /** Injects the tree family while the skeleton owns sampling and seeding. */
    createEstimator: (randomState: number) => TMember;
}

/**
 * Shared bootstrap/training skeleton used by RandomForest and ExtraTrees.
 *
 * A bootstrap sample is passed on as weights (how often each row was drawn,
 * times its own weight), so every tree sees the full label set.
 */
export function fitForest<TMember extends ForestMember>(
    X: number[][],
    y: number[],
    sampleWeight: number[] | undefined,
    options: ForestFitOptions<TMember>,
): TMember[] {
    if (!Number.isInteger(options.nEstimators) || options.nEstimators < 1) {
        throw new Error('nEstimators must be a positive integer');
    }
    const random = createRandomGenerator(options.randomState);
    const estimators: TMember[] = [];
    while (estimators.length < options.nEstimators) {
        const estimator = options.createEstimator(Math.floor(random() * 1_000_000_000));
        estimator.fit(X, y, options.bootstrap ? bootstrapWeights(X.length, sampleWeight, random) : sampleWeight);
        estimators.push(estimator);
    }
    return estimators;
}

function bootstrapWeights(n: number, sampleWeight: number[] | undefined, random: () => number): number[] {
    for (;;) {
        const drawn = new Array(n).fill(0);
        for (let i = 0; i < n; i++) drawn[Math.floor(random() * n)]++;
        const weights = sampleWeight ? drawn.map((count, i) => count * sampleWeight[i]) : drawn;
        // with mostly zero sample weights a draw can miss every usable row
        if (weights.some(weight => weight > 0)) return weights;
    }
}

export interface ClassifierMember {
    predict(X: number[][]): number[];
    predictProba?(X: number[][]): number[][];
    readonly classes?: unknown;
    getClasses?(): number[];
}

export function memberClasses(member: ClassifierMember): number[] | undefined {
    const classes = member.getClasses ? member.getClasses() : member.classes;
    return Array.isArray(classes) ? classes : undefined;
}

/**
 * Average class probabilities of the members, columns ordered by `classes`.
 * A member without probabilities counts as one vote for its prediction.
 */
export function averageProbabilities(members: ClassifierMember[], X: number[][], classes: number[]): number[][] {
    const position = new Map(classes.map((label, index) => [label, index]));
    const totals = X.map(() => new Array(classes.length).fill(0));
    for (const member of members) {
        const own = member.predictProba ? memberClasses(member) : undefined;
        if (own) {
            const columns = own.map(label => position.get(label)!);
            member.predictProba!(X).forEach((row, i) => row.forEach((value, k) => { totals[i][columns[k]] += value; }));
        } else {
            member.predict(X).forEach((label, i) => { totals[i][position.get(label)!] += 1; });
        }
    }
    return totals.map(row => row.map(value => value / members.length));
}

export function predictForestRegression(estimators: ForestMember[], X: number[][]): number[] {
    const predictions = estimators.map(estimator => estimator.predict(X));
    return X.map((_, row) => predictions.reduce((sum, values) => sum + values[row], 0) / estimators.length);
}
