import type { SubsetSizeOption } from '../utils/paramResolvers';
import { resolveSubsetSize } from '../utils/paramResolvers';

/** A node of a fitted tree; leaves have `splitIndex` -1. */
export interface IDTree {
    splitIndex: number;
    /** split threshold: samples with a value <= nodeValue go left */
    nodeValue: number;
    /** prediction at this node: a class label, or a mean target */
    y: number;
    leftChild: IDTree | null;
    rightChild: IDTree | null;
    /** sample-weighted impurity decrease contributed by this split */
    weightedImpurityDecrease?: number;
    /** Class probabilities of a leaf that holds several classes, ordered by the fitted tree classes. */
    classProbabilities?: number[];
}

/**
 * Accumulates the targets on both sides of a candidate split. `score` is
 * larger for better splits, and comparable only within one node.
 */
interface SplitCriterion {
    /** Start a node holding the given samples, all of them on the right side. */
    startNode(rows: Int32Array, start: number, end: number): void;
    /** Put all samples of the node back on the right side. */
    reset(): void;
    moveLeft(row: number): void;
    /** Not finite when rounding leaves one side without weight; such a split is skipped. */
    score(): number;
    isPure(): boolean;
    /** Weighted impurity of the node minus that of its children. */
    impurityDecrease(score: number): number;
    /** The prediction for the samples of the node. */
    value(): number;
    /** Their class probabilities, when they are worth storing. */
    probabilities?(): number[];
}

const newLeaf = (y: number): IDTree => ({ splitIndex: -1, nodeValue: 0, y, leftChild: null, rightChild: null });

export class ClassificationCriterion implements SplitCriterion {
    private left: Float64Array;
    private right: Float64Array;
    private total: Float64Array;
    private weightLeft = 0;
    private weight = 0;

    constructor(
        private readonly classes: number[],
        /** class index of each sample */
        private readonly codes: Int32Array,
        private readonly weights: ArrayLike<number>,
        private readonly kind: 'gini' | 'entropy',
    ) {
        this.left = new Float64Array(classes.length);
        this.right = new Float64Array(classes.length);
        this.total = new Float64Array(classes.length);
    }

    public startNode(rows: Int32Array, start: number, end: number): void {
        this.total.fill(0);
        this.weight = 0;
        for (let i = start; i < end; i++) {
            const weight = this.weights[rows[i]];
            this.total[this.codes[rows[i]]] += weight;
            this.weight += weight;
        }
        this.reset();
    }

    public reset(): void {
        this.left.fill(0);
        this.right.set(this.total);
        this.weightLeft = 0;
    }

    public moveLeft(row: number): void {
        const code = this.codes[row];
        const weight = this.weights[row];
        this.left[code] += weight;
        this.right[code] -= weight;
        this.weightLeft += weight;
    }

    /**
     * Minus the impurity of a side times its weight, up to a constant. Written
     * in the order of operations of scikit-learn, so that equally good splits
     * round the same way and the same one is chosen.
     */
    private purity(counts: Float64Array, weight: number): number {
        let sum = 0;
        if (this.kind === 'gini') {
            for (const count of counts) sum += count * count;
            return sum / weight;
        }
        for (const count of counts) {
            if (count > 0) {
                const share = count / weight;
                sum -= share * Math.log2(share);
            }
        }
        return -weight * sum;
    }

    public score(): number {
        const weightRight = this.weight - this.weightLeft;
        if (!(this.weightLeft > 0 && weightRight > 0)) return NaN;
        return this.purity(this.right, weightRight) + this.purity(this.left, this.weightLeft);
    }

    public isPure(): boolean {
        let present = 0;
        for (const count of this.total) if (count > 0) present++;
        return present <= 1;
    }

    public impurityDecrease(score: number): number {
        return score - this.purity(this.total, this.weight);
    }

    public value(): number {
        let best = 0;
        for (let k = 1; k < this.total.length; k++) if (this.total[k] > this.total[best]) best = k;
        return this.classes[best];
    }

    public probabilities(): number[] {
        return Array.from(this.total, count => count / this.weight);
    }
}

export class RegressionCriterion implements SplitCriterion {
    private mean = 0;
    private weight = 0;
    private sumLeft = 0;
    private weightLeft = 0;
    /** weighted squared error around the node mean */
    private error = 0;

    constructor(private readonly y: ArrayLike<number>, private readonly weights: ArrayLike<number>) {}

    public startNode(rows: Int32Array, start: number, end: number): void {
        let sum = 0;
        this.weight = 0;
        for (let i = start; i < end; i++) {
            sum += this.weights[rows[i]] * this.y[rows[i]];
            this.weight += this.weights[rows[i]];
        }
        this.mean = sum / this.weight;
        this.error = 0;
        for (let i = start; i < end; i++) this.error += this.weights[rows[i]] * (this.y[rows[i]] - this.mean) ** 2;
        this.reset();
    }

    public reset(): void {
        this.sumLeft = 0;
        this.weightLeft = 0;
    }

    public moveLeft(row: number): void {
        this.sumLeft += this.weights[row] * (this.y[row] - this.mean);
        this.weightLeft += this.weights[row];
    }

    /**
     * The squared error removed by the split. Targets are centred on the node
     * mean, so the right side sums to -sumLeft.
     */
    public score(): number {
        const weightRight = this.weight - this.weightLeft;
        if (!(this.weightLeft > 0 && weightRight > 0)) return NaN;
        return this.sumLeft * this.sumLeft * (1 / this.weightLeft + 1 / weightRight);
    }

    public isPure(): boolean {
        return this.error / this.weight <= Number.EPSILON;
    }

    public impurityDecrease(score: number): number {
        return score;
    }

    public value(): number {
        return this.mean;
    }
}

export interface TreeOptions {
    maxDepth: number;
    minSamplesSplit: number;
    maxFeatures: SubsetSizeOption | undefined;
    /** `best` scans every threshold; `random` draws one per feature. */
    splitter: 'best' | 'random';
    random: () => number;
}

/**
 * Grow a tree on the samples with a positive weight. An integer weight has the
 * same effect as repeating the row, except that `minSamplesSplit` counts it once.
 */
export function growTree(X: number[][], weights: ArrayLike<number>, criterion: SplitCriterion, options: TreeOptions): IDTree {
    const nFeatures = X[0].length;
    const columns = Array.from({ length: nFeatures }, (_, j) => Float64Array.from(X, row => row[j]));
    const rows = Int32Array.from(Array.from(X, (_, i) => i).filter(i => weights[i] > 0));
    const { maxDepth, minSamplesSplit, splitter, random } = options;
    const budget = resolveSubsetSize(options.maxFeatures, nFeatures, 'maxFeatures');

    const findSplit = (start: number, end: number) => {
        const features = Array.from({ length: nFeatures }, (_, j) => j);
        for (let i = nFeatures - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [features[i], features[j]] = [features[j], features[i]];
        }
        let feature = -1;
        let threshold = 0;
        let best = -Infinity;
        // look past the budget only while no feature separates the samples
        for (let visited = 0; visited < nFeatures && (visited < budget || feature === -1); visited++) {
            const candidate = features[visited];
            const column = columns[candidate];
            criterion.reset();
            if (splitter === 'random') {
                let low = Infinity;
                let high = -Infinity;
                for (let i = start; i < end; i++) {
                    low = Math.min(low, column[rows[i]]);
                    high = Math.max(high, column[rows[i]]);
                }
                if (low === high) continue;
                let cut = low + random() * (high - low);
                if (!(cut < high)) cut = low;
                for (let i = start; i < end; i++) if (column[rows[i]] <= cut) criterion.moveLeft(rows[i]);
                const score = criterion.score();
                if (score > best && score < Infinity) {
                    best = score;
                    feature = candidate;
                    threshold = cut;
                }
                continue;
            }
            const order = rows.slice(start, end).sort((a, b) => column[a] - column[b]);
            for (let i = 0; i < order.length - 1; i++) {
                criterion.moveLeft(order[i]);
                const value = column[order[i]];
                const next = column[order[i + 1]];
                if (value === next) continue;
                const score = criterion.score();
                if (score > best && score < Infinity) {
                    best = score;
                    feature = candidate;
                    // a/2 + b/2 avoids overflow; rounding up to b would leave
                    // the right child empty
                    const middle = value / 2 + next / 2;
                    threshold = middle < next ? middle : value;
                }
            }
        }
        return { feature, threshold, score: best };
    };

    // Left subtrees first, with a stack instead of recursion: a tree can be
    // as deep as it has samples.
    const root = newLeaf(0);
    const pending = [{ node: root, start: 0, end: rows.length, depth: 0 }];
    while (pending.length > 0) {
        const { node, start, end, depth } = pending.pop()!;
        criterion.startNode(rows, start, end);
        node.y = criterion.value();
        if (criterion.isPure()) continue;
        // no feature separates the samples, e.g. equal rows with different targets
        const none = { feature: -1, threshold: 0, score: 0 };
        const { feature, threshold, score } = depth >= maxDepth || end - start < minSamplesSplit ? none : findSplit(start, end);
        if (feature === -1) {
            if (criterion.probabilities) node.classProbabilities = criterion.probabilities();
            continue;
        }
        node.splitIndex = feature;
        node.nodeValue = threshold;
        node.weightedImpurityDecrease = Math.max(0, criterion.impurityDecrease(score));
        const column = columns[feature];
        const right: number[] = [];
        let middle = start;
        for (let i = start; i < end; i++) {
            if (column[rows[i]] <= threshold) rows[middle++] = rows[i];
            else right.push(rows[i]);
        }
        rows.set(right, middle);
        node.leftChild = newLeaf(0);
        node.rightChild = newLeaf(0);
        pending.push(
            { node: node.rightChild, start: middle, end, depth: depth + 1 },
            { node: node.leftChild, start, end: middle, depth: depth + 1 },
        );
    }
    return root;
}

/** All nodes in depth-first order, left subtrees first. */
export function treeNodes(root: IDTree | null): IDTree[] {
    const nodes: IDTree[] = [];
    const pending = root ? [root] : [];
    while (pending.length > 0) {
        const node = pending.pop()!;
        nodes.push(node);
        if (node.rightChild) pending.push(node.rightChild);
        if (node.leftChild) pending.push(node.leftChild);
    }
    return nodes;
}

export const treeLeaves = (root: IDTree): IDTree[] => treeNodes(root).filter(node => node.splitIndex === -1);

export function findLeaf(tree: IDTree, x: ArrayLike<number>): IDTree {
    let node = tree;
    while (node.splitIndex !== -1) {
        node = (x[node.splitIndex] <= node.nodeValue ? node.leftChild : node.rightChild)!;
    }
    return node;
}
