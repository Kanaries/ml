import { ClusterBase } from '../base/cluster';

/** Index of the closest center by squared Euclidean distance, and that distance. */
export function closestCenter(row: number[], centers: number[][]): [index: number, squaredDistance: number] {
    let best = 0;
    let bestDistance = Infinity;
    for (let k = 0; k < centers.length; k++) {
        const center = centers[k];
        let distance = 0;
        for (let j = 0; j < center.length; j++) distance += (center[j] - row[j]) ** 2;
        if (distance < bestDistance) {
            bestDistance = distance;
            best = k;
        }
    }
    return [best, bestDistance];
}

/** A clusterer that describes each cluster by its center, like k-means. */
export abstract class CenterClusterBase extends ClusterBase {
    protected centersState: number[][] = [];
    protected inertiaState = Infinity;

    /** Cluster with the closest center. */
    public predict(X: number[][]): number[] {
        return X.map(row => closestCenter(row, this.centersState)[0]);
    }

    /** One row per cluster. */
    public get clusterCenters(): number[][] {
        return this.centersState.map(row => row.slice());
    }

    /** Sum of the (weighted) squared distances from the training samples to their centers. */
    public get inertia(): number {
        return this.inertiaState;
    }

    /** @deprecated use `clusterCenters` */
    public getCentroids(): number[][] | null {
        return this.centersState.length === 0 ? null : this.clusterCenters;
    }

    /** @deprecated use `inertia` */
    public getInertia(): number {
        return this.inertia;
    }
}
