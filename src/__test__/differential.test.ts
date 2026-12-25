/**
 * Compares estimators with scikit-learn on random datasets.
 *
 * test_data/differential.json.gz (scripts/gen_differential.py) holds the data,
 * the parameters in scikit-learn's spelling, and scikit-learn's results. Each
 * estimator has its allowed difference written below; labels must be equal.
 */
import { readFileSync } from 'fs';
import { join } from 'path';
import { gunzipSync } from 'zlib';
import '../index';
import { BaseEstimator, getRegisteredEstimators } from '../base/estimator';
import { accuracyScore, r2Score, rocAucScore } from '../metrics';

interface Case {
    estimator: string;
    params: Record<string, unknown>;
    X: number[][];
    y: number[] | null;
    XTest: number[][];
    yTest?: number[];
    sampleWeight?: number[];
    expected: Record<string, unknown>;
}

interface Tolerance {
    /** Largest |ours - theirs| / max(1, |theirs|) over every compared number. */
    tol?: number;
    /** For randomized estimators: how far the test score may be below theirs. */
    score?: number;
    /** Solver settings for this comparison, on top of the case's parameters. */
    params?: Record<string, unknown>;
    minCases: number;
}

const TOLERANCES: Record<string, Tolerance> = {
    // closed form
    LinearRegression: { tol: 1e-9, minCases: 24 },
    RidgeRegression: { tol: 1e-9, minCases: 18 },
    RidgeClassifier: { minCases: 24 },
    StandardScaler: { tol: 1e-12, minCases: 6 },
    MinMaxScaler: { tol: 1e-12, minCases: 6 },
    PCA: { tol: 1e-8, minCases: 6 },
    GaussianNB: { tol: 1e-9, minCases: 24 },
    MultinomialNB: { tol: 1e-9, minCases: 24 },
    ComplementNB: { tol: 1e-9, minCases: 24 },
    BernoulliNB: { tol: 1e-9, minCases: 24 },
    CategoricalNB: { tol: 1e-9, minCases: 24 },
    KNearestNeighbors: { tol: 1e-9, minCases: 12 },
    KNeighborsRegressor: { tol: 1e-9, minCases: 6 },
    RadiusNeighborsClassifier: { tol: 1e-9, minCases: 12 },
    // greedy, without randomness
    DecisionTreeClassifier: { tol: 1e-9, minCases: 60 },
    DecisionTreeRegressor: { tol: 1e-9, minCases: 15 },
    GradientBoostingRegressor: { tol: 1e-9, minCases: 6 },
    // iterative, unique optimum
    LassoRegression: { tol: 1e-6, params: { tol: 1e-10, maxIter: 100000 }, minCases: 12 },
    ElasticNet: { tol: 1e-6, params: { tol: 1e-10, maxIter: 100000 }, minCases: 12 },
    LogisticRegression: { tol: 1e-5, params: { tol: 1e-8 }, minCases: 24 },
    LinearSVC: { tol: 1e-4, params: { tol: 1e-7, maxIter: 1000000, randomState: 0 }, minCases: 48 },
    LinearSVR: { tol: 1e-4, params: { tol: 1e-7, maxIter: 1000000, randomState: 0 }, minCases: 36 },
    SVC: { tol: 1e-3, params: { tol: 1e-6, maxIter: 1000000 }, minCases: 12 },
    SVR: { tol: 1e-3, params: { tol: 1e-6, maxIter: 1000000 }, minCases: 5 },
    // randomized
    KMeans: { score: 1e-6, params: { nInit: 50, maxIter: 1000, tol: 0, randomState: 0 }, minCases: 12 },
    RandomForestClassifier: { score: 0.06, params: { randomState: 0 }, minCases: 24 },
    RandomForestRegressor: { score: 0.06, params: { randomState: 0 }, minCases: 12 },
    BaggingClassifier: { score: 0.06, params: { randomState: 0 }, minCases: 12 },
    IsolationForest: { score: 0.01, params: { randomState: 0 }, minCases: 12 },
};

const cases: Case[] = JSON.parse(
    gunzipSync(readFileSync(join(__dirname, '../../test_data/differential.json.gz'))).toString(),
);

type Fitted = BaseEstimator & Record<string, any>;

const METHODS: Record<string, string> = {
    predict: 'predict',
    predict_proba: 'predictProba',
    decision_function: 'decisionFunction',
    transform: 'transform',
};

function largestDifference(actual: unknown, expected: unknown): number {
    if (Array.isArray(expected)) {
        if (!Array.isArray(actual) || actual.length !== expected.length) return Infinity;
        return expected.reduce((worst, value, i) => Math.max(worst, largestDifference(actual[i], value)), 0);
    }
    const difference = Math.abs((actual as number) - (expected as number)) / Math.max(1, Math.abs(expected as number));
    return Number.isNaN(difference) ? Infinity : difference;
}

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
const isRegressor = (name: string) => /Regress|Ridge$|Lasso|ElasticNet|SVR/.test(name) && name !== 'LogisticRegression';

function build(c: Case, extra: Record<string, unknown> = {}): Fitted {
    const Estimator = getRegisteredEstimators().get(c.estimator) as unknown as new (props: object) => Fitted;
    const params = { ...c.params };
    // Parameter names have snake_case aliases; values are camelCase only.
    if (typeof params.loss === 'string') params.loss = params.loss.replace(/_(\w)/g, (_, letter) => letter.toUpperCase());
    return new Estimator({ ...params, ...TOLERANCES[c.estimator].params, ...extra });
}

function fit(c: Case, model: Fitted): Fitted {
    if (c.y === null) model.fit(c.X, c.sampleWeight);
    else if (c.sampleWeight) model.fit(c.X, c.y, c.sampleWeight);
    else model.fit(c.X, c.y);
    return model;
}

function describeCase(c: Case, index: number): string {
    return `case ${index}: ${JSON.stringify(c.params)}, ${c.X.length}x${c.X[0].length}` +
        `${c.y && !isRegressor(c.estimator) ? `, ${new Set(c.y).size} classes` : ''}${c.sampleWeight ? ', weighted' : ''}`;
}

/** Differences from scikit-learn, as messages; empty when the case passes. */
function check(c: Case): string[] {
    const { tol = 0, score = 0 } = TOLERANCES[c.estimator];
    const problems: string[] = [];
    if ('score' in c.expected) {
        // scikit-learn's value is an average over ten seeds, so average ours too
        const metric = isRegressor(c.estimator) ? r2Score : accuracyScore;
        const ours = mean([0, 1, 2, 3, 4].map(randomState => metric(fit(c, build(c, { randomState })).predict(c.XTest), c.yTest!)));
        if (!(ours >= (c.expected.score as number) - score)) problems.push(`score ${ours} is below ${c.expected.score}`);
        return problems;
    }
    const model = fit(c, build(c));
    if ('inertia' in c.expected) {
        const expected = c.expected.inertia as number;
        if (!(model.inertia <= expected * (1 + score))) problems.push(`inertia ${model.inertia} is above ${expected}`);
        return problems;
    }
    if ('auc' in c.expected) {
        const inlier = c.X.map((_, i) => (i >= (c.expected.outliers as number) ? 1 : 0));
        const auc = rocAucScore(inlier, model.decisionFunction(c.X));
        if (!(auc >= (c.expected.auc as number) - score)) problems.push(`AUC ${auc} is below ${c.expected.auc}`);
        const labels: number[] = model.predict(c.X);
        if (!labels.every(label => label === 1 || label === -1)) problems.push('labels are not all -1 or 1');
        if (!labels.slice(0, c.expected.outliers as number).every(label => label === -1)) problems.push('an outlier is labelled 1');
        return problems;
    }
    for (const [name, expected] of Object.entries(c.expected)) {
        const actual = name in METHODS ? model[METHODS[name]](c.XTest) : model[name];
        const allowed = name === 'predict' && !isRegressor(c.estimator) ? 0 : tol;
        const difference = largestDifference(actual, expected);
        if (!(difference <= allowed)) problems.push(`${name} differs by ${difference}, allowed ${allowed}`);
    }
    return problems;
}

describe('agreement with scikit-learn on random datasets', () => {
    it('has a tolerance for every estimator in the fixture', () => {
        expect([...new Set(cases.map(c => c.estimator))].sort()).toEqual(Object.keys(TOLERANCES).sort());
    });

    for (const [estimator, { minCases }] of Object.entries(TOLERANCES)) {
        it(estimator, () => {
            const own = cases.map((c, i) => [c, i] as const).filter(([c]) => c.estimator === estimator);
            expect(own.length).toBeGreaterThanOrEqual(minCases);
            const failures = own.flatMap(([c, i]) => {
                let problems: string[];
                try {
                    problems = check(c);
                } catch (error) {
                    problems = [`threw ${error}`];
                }
                return problems.map(problem => `${describeCase(c, i)}: ${problem}`);
            });
            expect(failures).toEqual([]);
        }, 60000);
    }
});
