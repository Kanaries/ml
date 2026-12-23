import { ClassifierBase } from '../base/classifier';
import type { Params } from '../base/estimator';
import { createRandomGenerator } from '../utils/random';
import { resolveTreeLimits, validateCriterion } from './utils';
import type { SubsetSizeOption } from '../utils/paramResolvers';
import { normalizedTreeImportances, treeImportances } from './featureImportances';
import { ClassificationCriterion, findLeaf, growTree, treeLeaves, type IDTree } from './treeBuilder';

export interface TreeClassifierProps {
    /** Largest depth; `null` (default) for no limit. */
    maxDepth?: number | null;
    /** nodes with fewer samples are not split */
    minSamplesSplit?: number;
    /** impurity to reduce; default 'gini' */
    criterion?: 'entropy' | 'gini';
    /** features examined per split: a count, a fraction, 'sqrt', 'log2' or 'all' */
    maxFeatures?: SubsetSizeOption;
    randomState?: number;
}

/** Sorted distinct labels, and the position of every label among them. */
export function encodeClasses(y: number[]): { classes: number[]; codes: Int32Array } {
    const classes = Array.from(new Set(y)).sort((a, b) => a - b);
    const position = new Map(classes.map((label, index) => [label, index]));
    return { classes, codes: Int32Array.from(y, label => position.get(label)!) };
}

export function argmaxClass(classes: number[], probabilities: number[]): number {
    let best = 0;
    for (let k = 1; k < probabilities.length; k++) if (probabilities[k] > probabilities[best]) best = k;
    return classes[best];
}

/** Everything DecisionTreeClassifier and ExtraTreeClassifier share. */
export abstract class BaseTreeClassifier extends ClassifierBase {
    private dtree: IDTree | null = null;
    private maxDepth: number;
    private minSamplesSplit: number;
    private criterion: 'entropy' | 'gini';
    private maxFeatures?: SubsetSizeOption;
    private randomState?: number;
    private featureNumber = 0;
    private classesState: number[] = [];

    protected constructor(props: TreeClassifierProps) {
        super();
        const { maxDepth, minSamplesSplit = 2, criterion = 'gini', maxFeatures, randomState } = props;
        validateCriterion(criterion);
        const limits = resolveTreeLimits(maxDepth, minSamplesSplit);
        this.maxDepth = limits.maxDepth;
        this.minSamplesSplit = limits.minSamplesSplit;
        this.criterion = criterion;
        this.maxFeatures = maxFeatures;
        this.randomState = randomState;
    }

    protected abstract get splitter(): 'best' | 'random';

    public getParams(): Params {
        return {
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            criterion: this.criterion,
            maxFeatures: this.maxFeatures,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const { classes, codes } = encodeClasses(y);
        const weights = sampleWeight ?? new Array(X.length).fill(1);
        this.dtree = growTree(X, weights, new ClassificationCriterion(classes, codes, weights, this.criterion), {
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            maxFeatures: this.maxFeatures,
            splitter: this.splitter,
            random: createRandomGenerator(this.randomState),
        });
        this.classesState = classes;
        this.featureNumber = X[0].length;
    }

    private fittedTree(): IDTree {
        if (!this.dtree) throw new Error('the tree is not fitted');
        return this.dtree;
    }

    public predict(X: number[][]): number[] {
        const tree = this.fittedTree();
        const classes = this.classes;
        return X.map(x => {
            const { classProbabilities, y } = findLeaf(tree, x);
            // for a tie, y of a tree saved by 1.x is another of the tied classes
            return classProbabilities?.length === classes.length ? argmaxClass(classes, classProbabilities) : y;
        });
    }

    /** Share of each class among the training samples in the leaf, columns ordered by `classes`. */
    public predictProba(X: number[][]): number[][] {
        const tree = this.fittedTree();
        const classes = this.classes;
        return X.map(x => {
            const leaf = findLeaf(tree, x);
            // a leaf with one class, or saved by an old release, holds only its label
            return leaf.classProbabilities?.length === classes.length
                ? leaf.classProbabilities.slice()
                : classes.map(label => (label === leaf.y ? 1 : 0));
        });
    }

    public get classes(): number[] {
        if (this.classesState.length > 0 || !this.dtree) return this.classesState.slice();
        // saved by 1.x without its classes: collect the labels of the leaves
        return Array.from(new Set(treeLeaves(this.dtree).map(leaf => leaf.y))).sort((a, b) => a - b);
    }

    public getClasses(): number[] {
        return this.classes;
    }

    public get featureImportances(): number[] {
        return normalizedTreeImportances(this.fittedTree(), this.featureNumber);
    }

    public getRawFeatureImportances(): number[] {
        return treeImportances(this.fittedTree(), this.featureNumber, false);
    }
}
