import { DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor } from '..';
import { treeImportances } from '../featureImportances';
import { treeNodes, type IDTree } from '../treeBuilder';
import { GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, XGBoostRegressor } from '../../ensemble';
import { InvalidParameterError } from '../../base/errors';
import { KNearestNeighbors, KNeighborsRegressor, RadiusNeighborsClassifier, RadiusNeighborsRegressor } from '../../neighbors';

test('weights of very different sizes do not make a split of infinite value', () => {
    const X = [[0, 5], [1, 1], [2, 4], [3, 0], [4, 3], [5, 2]];
    const weights = [1e18, 1, 1, 1, 1, 1];
    for (const criterion of ['gini', 'entropy'] as const) {
        const model = new DecisionTreeClassifier({ criterion, randomState: 0 });
        model.fit(X, [0, 0, 1, 1, 0, 1], weights);
        expect(model.predict([X[0]])).toEqual([0]);
        expect(model.featureImportances.every(Number.isFinite)).toBe(true);
    }
    for (const Model of [DecisionTreeRegressor, ExtraTreeRegressor]) {
        const model = new Model({ randomState: 0 });
        model.fit(X, [1, 2, 3, 4, 5, 6], weights);
        expect(model.predict(X).every(Number.isFinite)).toBe(true);
        expect(model.featureImportances.every(Number.isFinite)).toBe(true);
    }
});

test('a very deep tree does not overflow the stack', () => {
    const leaf = (y: number): IDTree => ({ splitIndex: -1, nodeValue: 0, y, leftChild: null, rightChild: null });
    let root = leaf(0);
    for (let depth = 1; depth <= 50_000; depth++) {
        root = { splitIndex: 0, nodeValue: 50_000 - depth, y: 0, leftChild: leaf(depth), rightChild: root, weightedImpurityDecrease: 1 };
    }
    expect(treeNodes(root)).toHaveLength(100_001);
    expect(treeImportances(root, 1)).toEqual([1]);
    const deep = new DecisionTreeRegressor();
    (deep as unknown as { regTree: IDTree }).regTree = root;
    expect(() => deep.toJSON()).toThrow(/maxDepth/);
    // the first split takes one sample away from the rest, and so does each next one
    const X = Array.from({ length: 400 }, (_, i) => [i]);
    const model = new DecisionTreeRegressor();
    model.fit(X, X.map(([x]) => 2 ** x));
    expect(model.predict(X)).toEqual(X.map(([x]) => 2 ** x));
});

test('only leaves with several classes store probabilities', () => {
    const model = new DecisionTreeClassifier({ maxDepth: 1 });
    model.fit([[0], [1], [2], [3]], [0, 0, 1, 2]);
    expect(JSON.stringify(model).match(/classProbabilities/g)).toHaveLength(1);
    expect(model.predictProba([[0], [3]])).toEqual([[1, 0, 0], [0, 0.5, 0.5]]);
});

test('maxDepth null means no limit in gradient boosting', () => {
    for (const Model of [GradientBoostingClassifier, GradientBoostingRegressor]) {
        expect(new Model().getParams().maxDepth).toBe(3);
        expect(new Model({ maxDepth: null }).getParams().maxDepth).toBe(Infinity);
    }
});

test('bad parameter values throw InvalidParameterError in the constructor', () => {
    const bad = 'foo' as never;
    const calls: (() => unknown)[] = [
        () => new DecisionTreeClassifier({ criterion: bad }), () => new RandomForestClassifier({ criterion: bad }),
        () => new RandomForestClassifier({ nEstimators: 0 }), () => new RandomForestClassifier({ maxDepth: 0 }),
        () => new BaggingClassifier({ nEstimators: 0 }), () => new AdaBoostClassifier({ nEstimators: 0 }),
        () => new AdaBoostClassifier({ learningRate: 0 }), () => new AdaBoostRegressor({ nEstimators: -1 }),
        () => new AdaBoostRegressor({ learningRate: -1 }), () => new XGBoostRegressor({ subsample: 2 }),
        () => new KNearestNeighbors({ weights: bad }), () => new KNeighborsRegressor({ weights: bad }),
        () => new RadiusNeighborsClassifier({ weights: bad }), () => new RadiusNeighborsRegressor({ weights: bad }),
        () => new KNearestNeighbors({ metric: bad }),
    ];
    for (const call of calls) expect(call).toThrow(InvalidParameterError);
});

test('large numbers of classes or samples do not overflow the stack', () => {
    const n = 150_000;
    const X = Array.from({ length: n }, (_, i) => [i]);
    const neighbors = new KNearestNeighbors({ nNeighbors: 1 });
    neighbors.fit(X, X.map((_, i) => i));
    expect(neighbors.predict([[7.1]])).toEqual([7]);
    const boosting = new AdaBoostRegressor({ nEstimators: 1, estimator: new DecisionTreeRegressor({ maxDepth: 1 }), randomState: 0 });
    boosting.fit(X, X.map(([x]) => x % 1000));
    expect(boosting.predict([[3]]).every(Number.isFinite)).toBe(true);
});
