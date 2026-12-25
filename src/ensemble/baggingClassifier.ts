import { ClassifierBase } from '../base';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { createRandomGenerator } from '../utils';
import { resolveSubsetSize, SubsetSizeOption } from '../utils/paramResolvers';
import { DecisionTreeClassifier, DecisionTreeProps } from '../tree';
import { argmaxClass, encodeClasses } from '../tree/baseTreeClassifier';
import { resolveTreeLimits, validateCriterion } from '../tree/utils';
import { drawRows } from './bagging';
import { averageProbabilities, memberClasses, type ClassifierMember } from './forest';
import { definedProps, validateEnsembleSize } from './utils';

export interface BaggingMember extends ClassifierMember {
    fit(X: number[][], y: number[]): void;
}

export interface BaggingClassifierProps extends DecisionTreeProps {
    nEstimators?: number;
    /** positive integer = absolute count; fraction in (0,1) = share of samples; 'all'/undefined = all */
    maxSamples?: SubsetSizeOption;
    bootstrap?: boolean;
    randomState?: number;
    estimatorFactory?: (seed?: number) => BaggingMember;
}

export class BaggingClassifier extends ClassifierBase {
    private nEstimators: number;
    private maxSamples?: SubsetSizeOption;
    private bootstrap: boolean;
    private randomState?: number;
    private estimatorFactory?: (seed?: number) => BaggingMember;
    private treeProps: DecisionTreeProps;
    private estimators: BaggingMember[];
    private classesState: number[] = [];
    private fitted: boolean;

    constructor(props: ParamsInput<BaggingClassifierProps> = {}) {
        super();
        props = resolveProps(BaggingClassifier, new.target, props);
        const { nEstimators = 10, maxSamples, bootstrap = true, randomState, estimatorFactory, ...treeProps } = props;
        validateEnsembleSize(nEstimators);
        resolveTreeLimits(treeProps.maxDepth, treeProps.minSamplesSplit ?? 2);
        if (treeProps.criterion !== undefined) validateCriterion(treeProps.criterion);
        this.nEstimators = nEstimators;
        this.maxSamples = maxSamples;
        this.bootstrap = bootstrap;
        this.randomState = randomState;
        this.estimatorFactory = estimatorFactory;
        this.treeProps = definedProps(treeProps);
        this.estimators = [];
        this.fitted = false;
    }

    /**
     * NOTE: `estimatorFactory` is a function-valued param; it is returned
     * as-is (clone/setParams keep working), but an instance constructed with
     * a custom factory cannot be serialized with toJSON().
     */
    public getParams(): Params {
        return {
            nEstimators: this.nEstimators,
            maxSamples: this.maxSamples,
            bootstrap: this.bootstrap,
            randomState: this.randomState,
            estimatorFactory: this.estimatorFactory,
            maxDepth: this.treeProps.maxDepth,
            minSamplesSplit: this.treeProps.minSamplesSplit,
            criterion: this.treeProps.criterion,
            maxFeatures: this.treeProps.maxFeatures,
        };
    }

    private defaultEstimator(seed?: number) {
        return new DecisionTreeClassifier({ ...this.treeProps, randomState: seed });
    }

    /**
     * With `sampleWeight`, rows are drawn in proportion to their weights, so
     * the base estimator does not need to support weights itself.
     */
    public fit(trainX: number[][], trainY: number[], sampleWeight?: number[]): void {
        const random = createRandomGenerator(this.randomState);
        const count = resolveSubsetSize(this.maxSamples, trainX.length, 'maxSamples');
        this.estimators = [];
        for (let i = 0; i < this.nEstimators; i++) {
            const seed = Math.floor(random() * 1_000_000_000);
            const estimator = this.estimatorFactory ? this.estimatorFactory(seed) : this.defaultEstimator(seed);
            const rows = drawRows(trainX.length, count, this.bootstrap, sampleWeight, random);
            estimator.fit(rows.map(row => trainX[row]), rows.map(row => trainY[row]));
            this.estimators.push(estimator);
        }
        this.classesState = encodeClasses(trainY).classes;
        this.fitted = true;
    }

    public predict(testX: number[][]): number[] {
        const classes = this.classes;
        return this.predictProba(testX).map(row => argmaxClass(classes, row));
    }

    /**
     * Mean class probabilities of the estimators, columns ordered by
     * `classes`. An estimator without `predictProba` counts as one vote.
     */
    public predictProba(testX: number[][]): number[][] {
        if (!this.fitted) throw new Error('model is not fitted');
        return averageProbabilities(this.estimators, testX, this.classes);
    }

    public get classes(): number[] {
        // models saved by 1.x did not store their classes, but their trees know them
        if (this.classesState.length > 0) return this.classesState.slice();
        return Array.from(new Set(this.estimators.flatMap(member => memberClasses(member) ?? []))).sort((a, b) => a - b);
    }

    public getClasses(): number[] {
        return this.classes;
    }
}
registerEstimator('BaggingClassifier', BaggingClassifier);
