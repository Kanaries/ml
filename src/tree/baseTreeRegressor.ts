import { RegressorBase } from '../base/regressor';
import type { Params } from '../base/estimator';
import { createRandomGenerator } from '../utils/random';
import { resolveTreeLimits } from './utils';
import type { SubsetSizeOption } from '../utils/paramResolvers';
import { normalizedTreeImportances, treeImportances } from './featureImportances';
import { findLeaf, growTree, RegressionCriterion, type IDTree } from './treeBuilder';

export interface TreeRegressorProps {
    /** Largest depth; `null` (default) for no limit. */
    maxDepth?: number | null;
    /** nodes with fewer samples are not split */
    minSamplesSplit?: number;
    /** features examined per split: a count, a fraction, 'sqrt', 'log2' or 'all' */
    maxFeatures?: SubsetSizeOption;
    randomState?: number;
}

/** Everything DecisionTreeRegressor and ExtraTreeRegressor share. */
export abstract class BaseTreeRegressor extends RegressorBase {
    private regTree: IDTree | null = null;
    private maxDepth: number;
    private minSamplesSplit: number;
    private maxFeatures?: SubsetSizeOption;
    private randomState?: number;
    private featureNumber = 0;

    protected constructor(props: TreeRegressorProps) {
        super();
        const { maxDepth, minSamplesSplit = 2, maxFeatures, randomState } = props;
        const limits = resolveTreeLimits(maxDepth, minSamplesSplit);
        this.maxDepth = limits.maxDepth;
        this.minSamplesSplit = limits.minSamplesSplit;
        this.maxFeatures = maxFeatures;
        this.randomState = randomState;
    }

    protected abstract get splitter(): 'best' | 'random';

    public getParams(): Params {
        return {
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            maxFeatures: this.maxFeatures,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const weights = sampleWeight ?? new Array(X.length).fill(1);
        this.regTree = growTree(X, weights, new RegressionCriterion(y, weights), {
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            maxFeatures: this.maxFeatures,
            splitter: this.splitter,
            random: createRandomGenerator(this.randomState),
        });
        this.featureNumber = X[0].length;
    }

    private fittedTree(): IDTree {
        if (!this.regTree) throw new Error('the tree is not fitted');
        return this.regTree;
    }

    public predict(X: number[][]): number[] {
        const tree = this.fittedTree();
        return X.map(x => findLeaf(tree, x).y);
    }

    public get featureImportances(): number[] {
        return normalizedTreeImportances(this.fittedTree(), this.featureNumber);
    }

    public getRawFeatureImportances(): number[] {
        return treeImportances(this.fittedTree(), this.featureNumber, false);
    }

    private leaves(): IDTree[] {
        const leaves: IDTree[] = [];
        const visit = (node: IDTree): void => {
            if (node.splitIndex === -1) leaves.push(node);
            else {
                visit(node.leftChild!);
                visit(node.rightChild!);
            }
        };
        visit(this.fittedTree());
        return leaves;
    }

    /** Index of the leaf (in depth-first order) each sample falls into. */
    public apply(X: number[][]): number[] {
        const tree = this.fittedTree();
        const ids = new Map(this.leaves().map((leaf, id) => [leaf, id]));
        return X.map(x => ids.get(findLeaf(tree, x))!);
    }

    /**
     * Overwrite leaf predictions, by the ids `apply` returns. Gradient boosting
     * classifiers use this for the per-leaf Newton step.
     */
    public setLeafValues(values: Map<number, number>): void {
        const leaves = this.leaves();
        for (const [id, value] of values) {
            if (id < 0 || id >= leaves.length) throw new Error(`leaf id ${id} out of range`);
            leaves[id].y = value;
        }
    }
}
