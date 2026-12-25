import { InvalidInputError, InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { CenterClusterBase, closestCenter } from './centerCluster';
import { kmeansPlusPlus } from './kmeans_plusplus';
import { createRandomGenerator } from '../utils/random';

interface AssignmentResult {
    labels: number[];
    inertia: number;
    distances: number[];
}

interface SingleRunResult {
    centers: number[][];
    labels: number[];
    inertia: number;
}

export interface KMeansProps {
    /** number of clusters */
    nClusters?: number;
    /**
     * Stop a run when the squared movement of the centers is at most `tol`
     * times the mean variance of the features.
     */
    tol?: number;
    /**
     * optional user-provided initial centers; when given, they are used
     * as-is and `nInit` is forced to 1
     */
    initCenters?: number[][];
    /** maximum Lloyd iterations per run */
    maxIter?: number;
    /** optional seed for reproducible k-means++ init */
    randomState?: number;
    /**
     * number of k-means++ restarts; the run with the lowest weighted
     * inertia wins
     */
    nInit?: number;
}

export class KMeans extends CenterClusterBase {
    private nClusters: number;
    private tol: number;
    private maxIter: number;
    private nInit: number;
    private randomState?: number;
    private userCenters: number[][] | null;
    constructor(props?: ParamsInput<KMeansProps>);
    /** @deprecated positional form; prefer the props-object constructor */
    constructor(nClusters?: number, tol?: number, initCenters?: number[][], maxIter?: number, randomState?: number, nInit?: number);
    constructor(arg0: KMeansProps | number = {}, tolArg: number = 1e-4, initCentersArg?: number[][], maxIterArg: number = 300, randomStateArg?: number, nInitArg: number = 10) {
        super();
        const props: KMeansProps = typeof arg0 === 'number'
            ? { nClusters: arg0, tol: tolArg, initCenters: initCentersArg, maxIter: maxIterArg, randomState: randomStateArg, nInit: nInitArg }
            : resolveProps(KMeans, new.target, arg0);
        const {
            nClusters = 2,
            tol = 1e-4,
            initCenters,
            maxIter = 300,
            randomState,
            nInit = 10,
        } = props;
        if (!Number.isInteger(nClusters) || nClusters < 1) throw new InvalidParameterError('nClusters must be an integer >= 1');
        if (!Number.isInteger(maxIter) || maxIter < 1) throw new InvalidParameterError('maxIter must be an integer >= 1');
        if (!Number.isInteger(nInit) || nInit < 1) throw new InvalidParameterError('nInit must be an integer >= 1');
        if (!Number.isFinite(tol) || tol < 0) throw new InvalidParameterError('tol must be a finite number >= 0');
        if (initCenters && initCenters.length !== nClusters) {
            throw new InvalidParameterError(`initCenters must have one row per cluster, got ${initCenters.length} for nClusters=${nClusters}`);
        }
        this.nClusters = nClusters;
        this.tol = tol;
        this.maxIter = maxIter;
        this.nInit = nInit;
        this.randomState = randomState;
        this.userCenters = initCenters ? initCenters.map((center) => center.slice()) : null;
    }
    public getParams(): Params {
        return {
            nClusters: this.nClusters,
            tol: this.tol,
            initCenters: this.userCenters ?? undefined,
            maxIter: this.maxIter,
            randomState: this.randomState,
            nInit: this.nInit,
        };
    }
    private assignLabels(samplesX: number[][], centers: number[][], sampleWeights: number[]): AssignmentResult {
        const labels: number[] = new Array(samplesX.length).fill(0);
        const distances: number[] = new Array(samplesX.length).fill(0);
        let inertia = 0;
        for (let i = 0; i < samplesX.length; i++) {
            const [nearestIndex, nearestDis] = closestCenter(samplesX[i], centers);
            labels[i] = nearestIndex;
            distances[i] = nearestDis;
            inertia += nearestDis * sampleWeights[i];
        }
        return { labels, inertia, distances };
    }
    private updateCentroids(samplesX: number[][], labels: number[], sampleWeights: number[], distances: number[], prevCenters: number[][]): number[][] {
        const { nClusters } = this;
        const featureSize = samplesX[0].length;
        const centers: number[][] = [];
        for (let i = 0; i < nClusters; i++) {
            centers.push(new Array(featureSize).fill(0));
        }
        const neighborCounter: number[] = new Array(nClusters).fill(0);
        for (let i = 0; i < samplesX.length; i++) {
            const centerIndex = labels[i];
            neighborCounter[centerIndex] += sampleWeights[i];
            for (let j = 0; j < featureSize; j++) {
                centers[centerIndex][j] += samplesX[i][j] * sampleWeights[i];
            }
        }
        // squared distance of each sample to its nearest center; consumed
        // when relocating empty clusters so a sample is only used once
        const relocationDist = distances.slice();
        for (let i = 0; i < nClusters; i++) {
            if (neighborCounter[i] > 0) {
                for (let j = 0; j < featureSize; j++) {
                    centers[i][j] /= neighborCounter[i];
                }
            } else {
                // empty cluster: relocate its center to the sample farthest
                // from its nearest center (sklearn-style), never produce NaN
                let farthestIndex = -1;
                let farthestDist = -Infinity;
                for (let s = 0; s < samplesX.length; s++) {
                    if (relocationDist[s] > farthestDist) {
                        farthestDist = relocationDist[s];
                        farthestIndex = s;
                    }
                }
                if (farthestIndex !== -1) {
                    centers[i] = samplesX[farthestIndex].slice();
                    relocationDist[farthestIndex] = -Infinity;
                } else {
                    centers[i] = prevCenters[i].slice();
                }
            }
        }
        return centers;
    }
    private runSingle(samplesX: number[][], sampleWeights: number[], initialCenters: number[][], tolerance: number): SingleRunResult {
        let centers = initialCenters;
        let assignment = this.assignLabels(samplesX, centers, sampleWeights);
        for (let iter = 0; iter < this.maxIter; iter++) {
            const nextCenters = this.updateCentroids(samplesX, assignment.labels, sampleWeights, assignment.distances, centers);
            const next = this.assignLabels(samplesX, nextCenters, sampleWeights);
            let movement = 0;
            nextCenters.forEach((center, k) => center.forEach((value, j) => { movement += (value - centers[k][j]) ** 2; }));
            // the center of an empty cluster has just moved to a sample of another
            // cluster, which has to be updated without it
            const relocated = new Set(assignment.labels.filter((_, i) => sampleWeights[i] > 0)).size < this.nClusters;
            const settled = !relocated && next.labels.every((label, i) => label === assignment.labels[i]);
            centers = nextCenters;
            assignment = next;
            if (settled || movement <= tolerance) break;
        }
        return { centers, labels: assignment.labels, inertia: assignment.inertia };
    }

    public fit(X: number[][], sampleWeight?: number[]): void {
        if (this.nClusters > X.length) {
            throw new InvalidInputError(`KMeans: nClusters=${this.nClusters} must be at most the number of samples, ${X.length}`);
        }
        if (this.userCenters && this.userCenters.some(center => center.length !== X[0].length)) {
            throw new Error(`KMeans: initCenters must have ${X[0].length} columns, like X`);
        }
        const weights = sampleWeight ?? new Array<number>(X.length).fill(1);
        const rng = createRandomGenerator(this.randomState);
        const variances = X[0].map((_, j) => {
            const mean = X.reduce((sum, row) => sum + row[j], 0) / X.length;
            return X.reduce((sum, row) => sum + (row[j] - mean) ** 2, 0) / X.length;
        });
        const tolerance = this.tol * variances.reduce((sum, variance) => sum + variance, 0) / variances.length;
        const runs = this.userCenters ? 1 : this.nInit;
        let best: SingleRunResult | null = null;
        for (let run = 0; run < runs; run++) {
            const initialCenters = this.userCenters ?? kmeansPlusPlus(X, this.nClusters, weights, rng).centers;
            const result = this.runSingle(X, weights, initialCenters, tolerance);
            if (best === null || result.inertia < best.inertia) best = result;
        }
        this.centersState = best!.centers;
        this.labelsState = best!.labels;
        this.inertiaState = best!.inertia;
    }
}
registerEstimator('KMeans', KMeans);
