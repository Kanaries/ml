/** The checks that registerEstimator() adds, for wrappers, subclasses and unusual input. */
import { KMeans } from '../../clusters';
import { PLSRegression } from '../../cross_decomposition';
import { KNearestNeighbors } from '../../neighbors';
import { LassoRegression, LinearRegression, LogisticRegression } from '../../linear';
import { GaussianMixture } from '../../mixture';
import { MultiOutputRegressor } from '../../multioutput';
import { Pipeline } from '../../pipeline';
import { DecisionTreeClassifier } from '../../tree';
import { ModelSelection, Preprocessing } from '../../utils';
import { InvalidInputError, InvalidParameterError, NotFittedError } from '../errors';
import { loadModel, registerEstimator, type Params, type SerializedModel } from '../estimator';
import { TransformerBase } from '../transformer';

const { GridSearchCV, RandomizedSearchCV, crossValScore, learningCurve } = ModelSelection;
const X = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10], [0.5, 0.2], [10.4, 10.3]];
const y = [0, 0, 0, 1, 1, 1, 0, 1];

describe('clusterers do not take y as sample weights', () => {
    // as weights these would remove the first cluster
    const plain = new KMeans({ nClusters: 2, randomState: 0 });
    plain.fit(X);

    test('in a pipeline', () => {
        const pipeline = new Pipeline({ steps: [['model', new KMeans({ nClusters: 2, randomState: 0 })]] });
        pipeline.fit(X, y);
        expect((pipeline.getStep('model') as KMeans).clusterCenters).toEqual(plain.clusterCenters);
        const mixture = new Pipeline({ steps: [['model', new GaussianMixture({ nComponents: 2, randomState: 0 })]] });
        mixture.fit(X, y);
        expect(new Set(mixture.predict(X)).size).toBe(2);
    });

    test('in a parameter search and in cross-validation', () => {
        const inertia = (predicted: number[]) => new Set(predicted).size;
        const estimator = new KMeans({ nClusters: 2, randomState: 0 });
        const negative = y.map(label => -label); // refused as weights
        const searches = [
            new GridSearchCV({ estimator, paramGrid: { nClusters: [2] }, cv: 2, scoring: inertia }),
            new RandomizedSearchCV({ estimator, paramDistributions: { nClusters: [2] }, nIter: 1, cv: 2, scoring: inertia }),
        ];
        for (const search of searches) {
            search.fit(X, negative);
            expect((search.bestEstimator as unknown as KMeans).clusterCenters).toEqual(plain.clusterCenters);
        }
        expect(crossValScore(() => new KMeans({ nClusters: 2, randomState: 0 }), X, negative, { cv: 2, scoring: inertia })).toHaveLength(2);
        expect(() => learningCurve(estimator as never, X, negative, { cv: 2, trainSizes: [1], scoring: inertia })).not.toThrow();
    });
});

describe('pipelines', () => {
    test('pass sampleWeight to a final transformer, which refuses or uses it', () => {
        const pipeline = new Pipeline({ steps: [['scale', new Preprocessing.StandardScaler()]] });
        expect(() => pipeline.fit(X, y, y)).toThrow(/sampleWeight/);
        expect(() => pipeline.fitTransform(X, y, y)).toThrow(/sampleWeight/);
    });

    test('keep the kind of an error raised in a step', () => {
        const pipeline = new Pipeline({ steps: [['scale', new Preprocessing.StandardScaler()], ['model', new LinearRegression()]] });
        expect(() => pipeline.predict(X)).toThrow(NotFittedError);
        pipeline.fit(X, y);
        const call = () => pipeline.predict([[1, 2, 3]]);
        expect(call).toThrow(InvalidInputError);
        expect(call).toThrow(/step "scale"/);
    });
});

describe('targets and weights', () => {
    test('a row of targets per sample is refused by models with one output', () => {
        const rows = y.map(value => [value]);
        for (const model of [new LinearRegression(), new LogisticRegression(), new DecisionTreeClassifier()]) {
            expect(() => model.fit(X, rows as unknown as number[])).toThrow(InvalidInputError);
        }
        const pairs = y.map((value, i) => [value, i]);
        new MultiOutputRegressor({ estimator: new LinearRegression() }).fit(X, pairs);
        const pls = new PLSRegression({ nComponents: 1 });
        pls.fit(X, pairs);
        pls.fit(X, y);
        expect(() => pls.fit(X, [...pairs.slice(1), [1]])).toThrow(InvalidInputError);
    });

    test('typed arrays give the same model as plain ones', () => {
        const values = [1, 3, 2, 8, 9, 7, 2, 8];
        const weights = [1, 2, 1, 3, 1, 2, 1, 1];
        const expected = new LinearRegression();
        expected.fit(X.map(row => row.map(Math.round)), values, weights);
        const typed = new LinearRegression();
        typed.fit(X.map(row => Int32Array.from(row.map(Math.round))) as unknown as number[][],
            Int32Array.from(values) as unknown as number[], Uint8Array.from(weights) as unknown as number[]);
        expect(typed.coef).toEqual(expected.coef);
        expect(typed.intercept).toBe(expected.intercept);
        const neighbors = new KNearestNeighbors({ nNeighbors: 1 });
        neighbors.fit(X, Int8Array.from(y) as unknown as number[]);
        expect(neighbors.predict(X)).toEqual(y);
    });
});

describe('subclasses', () => {
    test('of a registered class keep its options', () => {
        class MyNeighbors extends KNearestNeighbors {}
        registerEstimator('test.MyNeighbors', MyNeighbors);
        const model = new MyNeighbors({ kNeighbors: 1 });
        expect(model.getParams().nNeighbors).toBe(1);
        model.fit(X, y);
        expect(loadModel(JSON.stringify(model))).toBeInstanceOf(MyNeighbors);
    });

    test('may have parameters of their own', () => {
        class Shrunk extends LogisticRegression {
            private factor: number;
            constructor({ factor = 1, ...rest }: { factor?: number } = {}) {
                super({ maxIter: 50, ...rest });
                this.factor = factor;
            }
            public getParams(): Params { return { factor: this.factor }; }
        }
        expect(new Shrunk({ factor: 2 }).getParams()).toEqual({ factor: 2 });
        expect(() => new Shrunk({ facto: 2 } as object)).toThrow(InvalidParameterError);
    });

    test('of a class with required parameters may have parameters of their own', () => {
        class Labelled extends Pipeline {
            private label: string;
            constructor({ label, ...props }: { label: string; steps: [string, LinearRegression][] }) {
                super({ ...props, label } as never);
                this.label = label;
            }
            public getParams(): Params { return { ...super.getParams(), label: this.label }; }
        }
        const create = () => new Labelled({ steps: [['model', new LinearRegression()]], label: 'a' });
        expect(create().getParams().label).toBe('a');
        registerEstimator('test.Labelled', Labelled);
        const model = create();
        model.fit(X, y);
        expect(loadModel(JSON.stringify(model)).getParams().label).toBe('a');
    });

    test('may override fit', () => {
        class Named extends KMeans {
            public name = '';
            public fit(...args: [number[][], number[]?]): void {
                super.fit(...args);
                this.name = 'fitted';
            }
        }
        const model = new Named({ nClusters: 2, randomState: 0 });
        expect(new Set(model.fitPredict(X, y.map(() => 1))).size).toBe(2);
        expect(model.name).toBe('fitted');
        expect(model.predict(X)).toEqual(model.labels);

        class Constant extends LinearRegression {
            public fit(): void { this.coefState = [0, 0]; this.intercept = 4; }
        }
        const constant = new Constant();
        constant.fit();
        expect(constant.predict(X.slice(0, 2))).toEqual([4, 4]);
    });

    test('of TransformerBase that are not registered may take any input', () => {
        class Lengths extends TransformerBase<string[], number[][]> {
            public fit(): void {}
            public transform(texts: string[]): number[][] { return texts.map(text => [text.length]); }
            public getParams(): Params { return {}; }
        }
        expect(new Lengths().fitTransform(['a', 'bcd'])).toEqual([[1], [3]]);
    });
});

test('an ElasticNet saved by 1.0.1 with only an L1 penalty predicts as before', () => {
    const lasso = new LassoRegression({ alpha: 0.1 });
    lasso.fit(X, y);
    const inner = JSON.parse(JSON.stringify(lasso)) as SerializedModel;
    const payload = {
        format: '@kanaries/ml-model', formatVersion: 1, estimator: 'ElasticNet',
        params: { alpha: 0.1, l1Ratio: 1, maxIter: 1000, tol: 1e-6 },
        state: {
            alpha: 0.1, l1Ratio: 1, maxIter: 1000, tol: 1e-6, coef: [], intercept: 0, fitted: true,
            edgeModel: { $est: { ...inner, formatVersion: 1, state: { alpha: 0.1, maxIter: 1000, tol: 1e-6, coef: lasso.coef, intercept: lasso.intercept, fitted: true } } },
        },
    };
    const loaded = loadModel(JSON.stringify(payload)) as LassoRegression;
    expect(loaded.predict(X)).toEqual(lasso.predict(X));
    expect((loadModel(JSON.stringify(loaded)) as LassoRegression).predict(X)).toEqual(lasso.predict(X));
});
