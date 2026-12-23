import { ClassifierBase } from '../base/classifier';
import type { Params } from '../base/estimator';
import { RegressorBase } from '../base/regressor';
import { averageImportances } from '../tree/featureImportances';
import { argmaxClass, encodeClasses, type TreeClassifierProps } from '../tree/baseTreeClassifier';
import type { TreeRegressorProps } from '../tree/baseTreeRegressor';
import { resolveTreeLimits, validateCriterion } from '../tree/utils';
import type { SubsetSizeOption } from '../utils/paramResolvers';
import { averageProbabilities, fitForest, memberClasses, predictForestRegression, type ForestMember } from './forest';
import { validateEnsembleSize } from './utils';

export interface ForestClassifierProps extends TreeClassifierProps {
    /** number of trees */
    nEstimators?: number;
    /** train every tree on rows drawn with replacement */
    bootstrap?: boolean;
}

export interface ForestRegressorProps extends TreeRegressorProps {
    /** number of trees */
    nEstimators?: number;
    /** train every tree on rows drawn with replacement */
    bootstrap?: boolean;
}

/** Everything RandomForestClassifier and ExtraTreesClassifier share. */
export abstract class BaseForestClassifier extends ClassifierBase {
    private nEstimators: number;
    private bootstrap: boolean;
    private maxDepth?: number | null;
    private minSamplesSplit?: number;
    private criterion?: 'entropy' | 'gini';
    private maxFeatures: SubsetSizeOption;
    private randomState?: number;
    private estimators: ForestMember[] = [];
    private classesState: number[] = [];

    protected constructor(props: ForestClassifierProps) {
        super();
        const { nEstimators = 100, bootstrap = true, maxDepth, minSamplesSplit, criterion, maxFeatures = 'sqrt', randomState } = props;
        validateEnsembleSize(nEstimators);
        if (criterion !== undefined) validateCriterion(criterion);
        resolveTreeLimits(maxDepth, minSamplesSplit ?? 2);
        this.nEstimators = nEstimators;
        this.bootstrap = bootstrap;
        this.maxDepth = maxDepth;
        this.minSamplesSplit = minSamplesSplit;
        this.criterion = criterion;
        this.maxFeatures = maxFeatures;
        this.randomState = randomState;
    }

    protected abstract createTree(props: TreeClassifierProps): ForestMember;

    public getParams(): Params {
        return {
            nEstimators: this.nEstimators,
            bootstrap: this.bootstrap,
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            criterion: this.criterion,
            maxFeatures: this.maxFeatures,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        this.estimators = fitForest(X, y, sampleWeight, {
            nEstimators: this.nEstimators,
            bootstrap: this.bootstrap,
            randomState: this.randomState,
            createEstimator: randomState => this.createTree({
                maxDepth: this.maxDepth,
                minSamplesSplit: this.minSamplesSplit,
                criterion: this.criterion,
                maxFeatures: this.maxFeatures,
                randomState,
            }),
        });
        this.classesState = encodeClasses(y).classes;
    }

    private fittedTrees(): ForestMember[] {
        if (this.estimators.length === 0) throw new Error('model is not fitted');
        return this.estimators;
    }

    public predict(X: number[][]): number[] {
        const classes = this.classes;
        return this.predictProba(X).map(row => argmaxClass(classes, row));
    }

    /** Mean of the trees' class probabilities, columns ordered by `classes`. */
    public predictProba(X: number[][]): number[][] {
        return averageProbabilities(this.fittedTrees(), X, this.classes);
    }

    public get classes(): number[] {
        // forests saved by 1.x did not store their classes, but their trees know them
        if (this.classesState.length > 0) return this.classesState.slice();
        return Array.from(new Set(this.estimators.flatMap(tree => memberClasses(tree) ?? []))).sort((a, b) => a - b);
    }

    public getClasses(): number[] {
        return this.classes;
    }

    public get featureImportances(): number[] {
        // Normalizing the average again also handles single-node (all-zero) trees.
        return averageImportances(this.fittedTrees().map(tree => tree.featureImportances));
    }
}

/** Everything RandomForestRegressor and ExtraTreesRegressor share. */
export abstract class BaseForestRegressor extends RegressorBase {
    private nEstimators: number;
    private bootstrap: boolean;
    private maxDepth?: number | null;
    private minSamplesSplit?: number;
    private maxFeatures: SubsetSizeOption;
    private randomState?: number;
    private estimators: ForestMember[] = [];

    protected constructor(props: ForestRegressorProps) {
        super();
        // like scikit-learn, every feature is examined by default
        const { nEstimators = 100, bootstrap = true, maxDepth, minSamplesSplit, maxFeatures = 'all', randomState } = props;
        validateEnsembleSize(nEstimators);
        resolveTreeLimits(maxDepth, minSamplesSplit ?? 2);
        this.nEstimators = nEstimators;
        this.bootstrap = bootstrap;
        this.maxDepth = maxDepth;
        this.minSamplesSplit = minSamplesSplit;
        this.maxFeatures = maxFeatures;
        this.randomState = randomState;
    }

    protected abstract createTree(props: TreeRegressorProps): ForestMember;

    public getParams(): Params {
        return {
            nEstimators: this.nEstimators,
            bootstrap: this.bootstrap,
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            maxFeatures: this.maxFeatures,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        this.estimators = fitForest(X, y, sampleWeight, {
            nEstimators: this.nEstimators,
            bootstrap: this.bootstrap,
            randomState: this.randomState,
            createEstimator: randomState => this.createTree({
                maxDepth: this.maxDepth,
                minSamplesSplit: this.minSamplesSplit,
                maxFeatures: this.maxFeatures,
                randomState,
            }),
        });
    }

    private fittedTrees(): ForestMember[] {
        if (this.estimators.length === 0) throw new Error('model is not fitted');
        return this.estimators;
    }

    public predict(X: number[][]): number[] {
        return predictForestRegression(this.fittedTrees(), X);
    }

    public get featureImportances(): number[] {
        return averageImportances(this.fittedTrees().map(tree => tree.featureImportances));
    }
}
