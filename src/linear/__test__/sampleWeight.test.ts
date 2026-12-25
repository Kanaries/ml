import * as Bayes from '../../bayes';
import * as Linear from '..';
import { LinearSVC, LinearSVR } from '../../svm';
import { createRandomGenerator } from '../../utils/random';

type Model = {
    fit(X: number[][], y: number[], sampleWeight?: number[]): unknown;
    predict(X: number[][]): number[];
    predictProba?(X: number[][]): number[][];
};

const random = createRandomGenerator(3);
const X = Array.from({ length: 30 }, () => Array.from({ length: 3 }, () => Math.floor(random() * 6)));
const signal = X.map(row => 0.5 * row[0] - 0.8 * row[1] + 0.3 * row[2] + 2 * random() - 1);
const classes = signal.map(value => (value > 0.5 ? 2 : value > -0.8 ? 1 : 0));
const weights = X.map((_, i) => i % 3);
const repeat = <T>(rows: T[]) => rows.flatMap((row, i) => new Array<T>(weights[i]).fill(row));

const regressors: Record<string, () => Model> = {
    LinearRegression: () => new Linear.LinearRegression(),
    RidgeRegression: () => new Linear.RidgeRegression({ alpha: 0.7 }),
    LassoRegression: () => new Linear.LassoRegression({ alpha: 0.05, tol: 1e-10, maxIter: 10000 }),
    ElasticNet: () => new Linear.ElasticNet({ alpha: 0.05, tol: 1e-10, maxIter: 10000 }),
    PolynomialRegression: () => new Linear.PolynomialRegression(),
    HuberRegressor: () => new Linear.HuberRegressor(),
    BayesianRidge: () => new Linear.BayesianRidge(),
    LinearSVR: () => new LinearSVR({ tol: 1e-9, maxIter: 100000 }),
};
const classifiers: Record<string, () => Model> = {
    LogisticRegression: () => new Linear.LogisticRegression({ tol: 1e-9, maxIter: 1000 }),
    RidgeClassifier: () => new Linear.RidgeClassifier(),
    LinearSVC: () => new LinearSVC({ tol: 1e-9, maxIter: 100000 }),
    GaussianNB: () => new Bayes.GaussianNB(),
    MultinomialNB: () => new Bayes.MultinomialNB(),
    ComplementNB: () => new Bayes.ComplementNB(),
    BernoulliNB: () => new Bayes.BernoulliNB({ binarize: 2 }),
    CategoricalNB: () => new Bayes.CategoricalNB({ minCategories: 6 }),
};

function check(create: () => Model, y: number[]): void {
    const weighted = create();
    weighted.fit(X, y, weights);
    const repeated = create();
    repeated.fit(repeat(X), repeat(y));
    const output = (model: Model) => (model.predictProba ? model.predictProba(X).flat() : model.predict(X));
    const expected = output(repeated);
    output(weighted).forEach((value, i) => expect(value).toBeCloseTo(expected[i], 5));
}

describe('an integer sampleWeight is the same as repeating the row', () => {
    for (const [name, create] of Object.entries(regressors)) test(name, () => check(create, signal));
    for (const [name, create] of Object.entries(classifiers)) test(name, () => check(create, classes));
});

test('a class without any weight is an error, not a silent NaN', () => {
    const noClassZero = classes.map(label => (label === 0 ? 0 : 1));
    for (const name of ['GaussianNB', 'MultinomialNB', 'BernoulliNB']) {
        expect(() => classifiers[name]().fit(X, classes, noClassZero)).toThrow(/class 0/i);
    }
});
