import { InvalidInputError, InvalidParameterError } from '../base/errors';
import { Distance } from '../metrics';

export type IWeightType = 'uniform' | 'distance';

export interface NeighborHit {
    index: number;
    distance: number;
}

export function validateNeighborParams(weights: unknown, metric: Distance.IDistanceType): void {
    if (weights !== 'uniform' && weights !== 'distance') {
        throw new InvalidParameterError(`weights must be 'uniform' or 'distance', got ${JSON.stringify(weights)}`);
    }
    Distance.useDistance(metric);
}

function validateRectangularMatrix(X: number[][]): void {
    if (X.length === 0) {
        throw new InvalidInputError('X must be non-empty');
    }
    const nFeatures = X[0].length;
    if (nFeatures === 0) {
        throw new InvalidInputError('X must contain at least one feature');
    }
    for (let i = 1; i < X.length; i++) {
        if (X[i].length !== nFeatures) {
            throw new InvalidInputError('all rows in X must have the same length');
        }
    }
}

export function validateFitData(X: number[][], y: number[]): void {
    if (X.length === 0 || y.length === 0) {
        throw new InvalidInputError('X and Y must be non-empty');
    }
    if (X.length !== y.length) {
        throw new InvalidInputError('X and Y must have the same length');
    }
    validateRectangularMatrix(X);
}

export function validatePredictData(X: number[][], nFeatures: number): void {
    validateRectangularMatrix(X);
    if (X[0].length !== nFeatures) {
        throw new InvalidInputError('input feature size does not match fitted model');
    }
}

export function getDistance(metric: Distance.IDistanceType) {
    return Distance.useDistance(metric);
}

export function getNeighborHits(
    trainX: number[][],
    sample: number[],
    metric: Distance.IDistanceType,
    p: number,
): NeighborHit[] {
    const distance = Distance.useDistance(metric);
    return trainX
        .map((row, index) => ({
            index,
            distance: distance(sample, row, p),
        }))
        .sort((a, b) => a.distance - b.distance || a.index - b.index);
}

export function getRadiusHits(
    trainX: number[][],
    sample: number[],
    radius: number,
    metric: Distance.IDistanceType,
    p: number,
): NeighborHit[] {
    return getNeighborHits(trainX, sample, metric, p).filter(hit => hit.distance <= radius);
}

export function weightedAverage(values: number[], weights: number[]): number {
    let numerator = 0;
    let denominator = 0;
    for (let i = 0; i < values.length; i++) {
        numerator += values[i] * weights[i];
        denominator += weights[i];
    }
    if (denominator === 0) {
        throw new Error('cannot compute a weighted average with zero total weight');
    }
    return numerator / denominator;
}

export function resolveDistanceWeights(distances: number[]): number[] {
    const zeroDistanceCount = distances.filter(distance => distance === 0).length;
    if (zeroDistanceCount > 0) {
        return distances.map(distance => (distance === 0 ? 1 : 0));
    }
    return distances.map(distance => 1 / distance);
}
