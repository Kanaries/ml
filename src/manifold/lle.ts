import { Inverse } from '../algebra';
import { InvalidParameterError } from '../base/errors';
import { TransformerBase } from '../base/transformer';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { symmetricEigDecomposition } from '../discriminant_analysis/linalg';

export interface LocallyLinearEmbeddingProps {
    nNeighbors?: number;
    nComponents?: number;
    /** regularizes the reconstruction weights, relative to the trace of each local Gram matrix */
    reg?: number;
    /** has no effect: the solver is exact. Accepted so that existing code and saved models keep working */
    randomState?: number;
}

export class LocallyLinearEmbedding extends TransformerBase {
    private nNeighbors: number;
    private nComponents: number;
    private reg: number;
    private randomState?: number;
    private trainX: number[][] = [];
    private trainY: number[][] = [];

    constructor(props?: ParamsInput<LocallyLinearEmbeddingProps>);
    /** @deprecated positional form; prefer the props-object constructor */
    constructor(nNeighbors?: number, nComponents?: number, reg?: number, randomState?: number);
    constructor(arg0: LocallyLinearEmbeddingProps | number = {}, nComponentsArg: number = 2, regArg: number = 0.001, randomStateArg?: number) {
        super();
        const props: LocallyLinearEmbeddingProps = typeof arg0 === 'number'
            ? { nNeighbors: arg0, nComponents: nComponentsArg, reg: regArg, randomState: randomStateArg }
            : resolveProps(LocallyLinearEmbedding, new.target, arg0);
        const { nNeighbors = 5, nComponents = 2, reg = 0.001, randomState } = props;
        this.nNeighbors = nNeighbors;
        this.nComponents = nComponents;
        this.reg = reg;
        this.randomState = randomState;
    }

    public getParams(): Params {
        return {
            nNeighbors: this.nNeighbors,
            nComponents: this.nComponents,
            reg: this.reg,
            randomState: this.randomState,
        };
    }

    private static dot(a: number[], b: number[]): number {
        let s = 0;
        for (let i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    private distance(a: number[], b: number[]): number {
        let s = 0;
        for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
        return Math.sqrt(s);
    }

    private neighbors(x: number[], X: number[][], exclude: number | null = null): number[] {
        const dists: Array<{ idx: number; dis: number }> = [];
        for (let i = 0; i < X.length; i++) {
            if (exclude !== null && i === exclude) continue;
            dists.push({ idx: i, dis: this.distance(x, X[i]) });
        }
        dists.sort((a, b) => a.dis - b.dis);
        return dists.slice(0, Math.min(this.nNeighbors, dists.length)).map(d => d.idx);
    }

    private computeWeights(x: number[], neighborIdx: number[]): number[] {
        const k = neighborIdx.length;
        const Z: number[][] = [];
        for (let i = 0; i < k; i++) {
            const diff = [] as number[];
            for (let j = 0; j < x.length; j++) diff.push(this.trainX[neighborIdx[i]][j] - x[j]);
            Z.push(diff);
        }
        const G: number[][] = [];
        for (let i = 0; i < k; i++) {
            G.push(new Array(k).fill(0));
        }
        for (let i = 0; i < k; i++) {
            for (let j = i; j < k; j++) {
                const val = LocallyLinearEmbedding.dot(Z[i], Z[j]);
                G[i][j] = val;
                G[j][i] = val;
            }
        }
        let trace = 0;
        for (let i = 0; i < k; i++) trace += G[i][i];
        const eps = this.reg * trace;
        for (let i = 0; i < k; i++) G[i][i] += eps;
        let inv = Inverse.elementary(G);
        if (inv === false) {
            for (let i = 0; i < k; i++) G[i][i] += this.reg;
            inv = Inverse.elementary(G);
            if (inv === false) throw new Error('matrix not invertible');
        }
        const ones = new Array(k).fill(1);
        const w = (inv as number[][]).map(row => LocallyLinearEmbedding.dot(row, ones));
        let s = 0;
        for (let i = 0; i < k; i++) s += w[i];
        return w.map(v => v / s);
    }

    public fit(X: number[][]): void {
        this.trainX = X;
        const n = X.length;
        if (this.nComponents >= n) throw new InvalidParameterError('nComponents must be less than the number of samples');
        // M = (I - W)'(I - W), added up from the few non-zero entries of each row of I - W
        const M: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) {
            const nbrs = this.neighbors(X[i], X, i);
            const columns = [i, ...nbrs];
            const values = [1, ...this.computeWeights(X[i], nbrs).map(w => -w)];
            for (let p = 0; p < columns.length; p++) {
                for (let q = 0; q < columns.length; q++) {
                    M[columns[p]][columns[q]] += values[p] * values[q];
                }
            }
        }
        // The constant vector has eigenvalue 0. The embedding is the next
        // nComponents eigenvectors, by increasing eigenvalue. The values are
        // descending here, so they are read from the end.
        const { vectors } = symmetricEigDecomposition(M);
        const axes = Array.from({ length: this.nComponents }, (_, c) => {
            const v = vectors[n - 2 - c];
            // the sign is arbitrary: make the largest entry positive
            const largest = v.reduce((best, x) => (Math.abs(x) > Math.abs(best) ? x : best), 0);
            return largest < 0 ? v.map(x => -x) : v;
        });
        const Y = Array.from({ length: n }, (_, i) => axes.map(axis => axis[i]));
        this.trainY = Y;
    }

    public transform(X: number[][]): number[][] {
        const result: number[][] = [];
        for (const x of X) {
            const nbrs = this.neighbors(x, this.trainX);
            const w = this.computeWeights(x, nbrs);
            const row = new Array(this.nComponents).fill(0);
            for (let i = 0; i < nbrs.length; i++) {
                for (let c = 0; c < this.nComponents; c++) {
                    row[c] += w[i] * this.trainY[nbrs[i]][c];
                }
            }
            result.push(row);
        }
        return result;
    }

    /**
     * Fit and return the training embedding directly (not `transform(X)`,
     * which would re-estimate reconstruction weights out-of-sample).
     */
    public fitTransform(X: number[][]): number[][] {
        this.fit(X);
        return this.trainY;
    }
}
registerEstimator('LocallyLinearEmbedding', LocallyLinearEmbedding);
