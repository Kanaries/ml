/**
 * Core estimator contract shared by every model in the library.
 *
 * Every estimator must:
 *  - accept a single props object in its constructor (positional overloads may
 *    be kept for backwards compatibility, but the props form is canonical);
 *  - implement `getParams()` returning exactly the props-object shape;
 *  - pass its props through `resolveProps()`, which maps snake_case names and
 *    rejects unknown ones;
 *  - be registered via `registerEstimator()` so it can be revived by
 *    `loadModel()` and gets the shared input checks.
 *
 * `setParams`, `clone`, `toJSON` and `loadModel` are then provided generically
 * by `BaseEstimator`.
 *
 * Serialization format: a versioned, JSON-safe envelope. Values that plain
 * JSON cannot express are wrapped in single-key tag objects ("$num", "$map",
 * "$set", "$typed", "$cls", "$undef", "$obj"). Class instances held in fitted
 * state (tree nodes, KD-trees, nested estimators, ...) must be registered with
 * `registerSerializableClass()` (estimators are registered automatically).
 */

import { InvalidInputError, InvalidParameterError, NotFittedError } from './errors';
import { assertKnownParams, canonicalName, canonicalParams, type ParamAliases } from './params';
import { assertFitShape, validateSampleWeight, validateX, validateY, type InputCheck } from './validation';

export type Params = Record<string, unknown>;

export const MODEL_FORMAT = '@kanaries/ml-model';
/** 2: camelCase parameter names and a recorded `nFeaturesIn`. */
export const MODEL_FORMAT_VERSION = 2;
const READABLE_FORMAT_VERSIONS = [1, 2];

export interface SerializedModel {
    format: typeof MODEL_FORMAT;
    formatVersion: number;
    estimator: string;
    params: unknown;
    state: unknown;
}

type AnyCtor = new (...args: never[]) => object;

const estimatorRegistry = new Map<string, AnyCtor>();
const serializableClasses = new Map<string, AnyCtor>();
const serializableNames = new Map<AnyCtor, string>();

export function registerSerializableClass(name: string, ctor: AnyCtor): void {
    const existing = serializableClasses.get(name);
    if (existing && existing !== ctor) {
        throw new Error(`A different class is already registered as "${name}"`);
    }
    serializableClasses.set(name, ctor);
    serializableNames.set(ctor, name);
}

export interface EstimatorOptions {
    /**
     * How `X` is validated before the estimator's own code runs. Default:
     * `dense`, or `any` when `acceptedInputKinds` lists no matrix.
     */
    input?: InputCheck;
    /** Other names of parameters, `{ old: current }`, both in camelCase. */
    aliases?: ParamAliases;
    /** Parameters of an earlier version, with a sentence on what to do instead. */
    removed?: Record<string, string>;
    /** Can be used without `fit`, at least with some parameters. */
    stateless?: boolean;
    /** Parameter names, for a class that cannot list them without its required parameters. */
    params?: readonly string[];
    /** `y` may have one row of targets per sample; otherwise it must be flat. */
    multiOutput?: boolean;
}

const estimatorOptions = new Map<AnyCtor, EstimatorOptions>();

/**
 * Make an estimator available to `loadModel()` and give it the checks every
 * estimator shares: see `guardMethods()`. A subclass inherits the options of
 * the registered class it extends.
 */
export function registerEstimator(name: string, ctor: AnyCtor, options: EstimatorOptions = {}): void {
    const existing = estimatorRegistry.get(name);
    if (existing && existing !== ctor) {
        throw new Error(`A different estimator is already registered as "${name}"`);
    }
    estimatorRegistry.set(name, ctor);
    // a subclass keeps what its parent accepts, unless it says otherwise
    const inherited = optionsOf(Object.getPrototypeOf(ctor));
    const params = Object.prototype.hasOwnProperty.call(ctor.prototype, 'getParams') ? undefined : inherited.params;
    estimatorOptions.set(ctor, {
        ...inherited, params, ...options,
        aliases: { ...inherited.aliases, ...options.aliases },
        removed: { ...inherited.removed, ...options.removed },
    });
    registerSerializableClass(name, ctor);
    guardMethods(ctor);
}

/** The nearest registered class: the class itself, or the one a user extended. */
function registeredClass(ctor: AnyCtor): AnyCtor | undefined {
    for (let current: unknown = ctor; typeof current === 'function'; current = Object.getPrototypeOf(current)) {
        if (estimatorOptions.has(current as AnyCtor)) return current as AnyCtor;
    }
    return undefined;
}

/**
 * The name an estimator is registered under. Unlike `constructor.name`, it is
 * still readable in the minified build.
 */
export function estimatorName(estimator: object | AnyCtor): string {
    const ctor = (typeof estimator === 'function' ? estimator : estimator.constructor) as AnyCtor;
    const registered = registeredClass(ctor);
    return registered === undefined ? ctor.name : serializableNames.get(registered)!;
}

function optionsOf(ctor: AnyCtor): EstimatorOptions {
    const registered = registeredClass(ctor);
    return registered === undefined ? {} : estimatorOptions.get(registered)!;
}

// ---------------------------------------------------------------------------
// Constructor parameters
// ---------------------------------------------------------------------------

const knownParams = new WeakMap<AnyCtor, string[] | null>();
const resolvesOwnProps = new WeakSet<AnyCtor>();

/**
 * Parameter names of a class: the keys that `getParams()` returns, or null when
 * they cannot be read without the class's required parameters.
 */
function paramNames(ctor: AnyCtor): string[] | null {
    const listed = optionsOf(ctor).params;
    // a subclass with its own getParams() may have more than the listed ones
    if (listed && ctor.prototype.getParams === registeredClass(ctor)!.prototype.getParams) return [...listed];
    let names = knownParams.get(ctor);
    if (names === undefined) {
        // while the class is being built below, take its parameters as they are
        knownParams.set(ctor, []);
        try {
            names = Object.keys(new (ctor as new (props: object) => BaseEstimator)({}).getParams());
        } catch {
            try {
                names = Object.keys((Object.create(ctor.prototype) as BaseEstimator).getParams());
            } catch {
                names = null;
            }
        }
        knownParams.set(ctor, names);
    }
    return names;
}

/**
 * Every constructor passes its props through here first:
 * `props = resolveProps(KMeans, new.target, props)`. It rewrites snake_case and
 * renamed keys to the current names, and throws for unknown ones.
 */
export function resolveProps<T extends object>(ctor: AnyCtor, target: AnyCtor, props: T): T {
    if (props === null || typeof props !== 'object' || Array.isArray(props)) {
        throw new InvalidParameterError(`${estimatorName(target)} takes its parameters as one object, for example { name: value }.`);
    }
    if (ctor === target) resolvesOwnProps.add(ctor);
    // A subclass that already resolved the props may pass its parent more than
    // its own parameters, e.g. Perceptron fixes the loss of SGDClassifier.
    else if (resolvesOwnProps.has(target)) return props;
    if (Object.keys(props).length === 0) return props;
    const { aliases, removed } = optionsOf(target);
    const name = estimatorName(target);
    const resolved = canonicalParams(name, props, aliases);
    // A subclass may have parameters of its own, and pass others to its parent.
    let known = paramNames(ctor);
    if (known && ctor !== target && !Object.keys(resolved).every(key => known!.includes(key))) {
        const own = paramNames(target);
        known = own && Array.from(new Set([...known, ...own]));
    }
    if (known) assertKnownParams(name, resolved, known, removed);
    return resolved as T;
}

// ---------------------------------------------------------------------------
// Input checks shared by all estimators
// ---------------------------------------------------------------------------

const FIT_METHODS = ['fit', 'partialFit', 'fitPredict', 'fitTransform'];
const FITTED_METHODS = [
    'predict', 'predictProba', 'predictLogProba', 'predictStd', 'decisionFunction', 'scoreSamples',
    'transform', 'mahalanobis', 'apply', 'kneighbors', 'radiusNeighbors',
];
const GUARDED = Symbol('guarded');

type Method = ((this: BaseEstimator, ...args: unknown[]) => unknown) & { [GUARDED]?: true };

/** Estimators whose guarded method is running; calls to their own methods pass. */
const running = new WeakSet<BaseEstimator>();
/** > 0 inside a call whose X was already scanned, so inner models need not repeat it. */
let scanned = 0;

const isGuarded = (method: unknown) => typeof method === 'function' && (method as Method)[GUARDED] === true;

const toPlainArray = <T>(values: T): T => (ArrayBuffer.isView(values) ? Array.from(values as unknown as ArrayLike<number>) as T : values);

/** Copy typed arrays into plain ones: `map` on a typed array rounds its results to the element type. */
function withPlainArrays(args: unknown[], fitting: boolean, input: InputCheck): unknown[] {
    const [X, ...rest] = args;
    const plainX = input !== 'any' && Array.isArray(X) && X.some(row => ArrayBuffer.isView(row)) ? X.map(toPlainArray) : X;
    return [plainX, ...(fitting ? rest.map(toPlainArray) : rest)];
}

function guard(method: string, original: Method): Method {
    const fitting = FIT_METHODS.includes(method);
    const guarded: Method = function (this: BaseEstimator, ...args: unknown[]) {
        if (running.has(this)) return original.apply(this, args);
        const registered = registeredClass(this.constructor as AnyCtor);
        const { stateless = false, multiOutput = false, ...options } = optionsOf(this.constructor as AnyCtor);
        const kinds = (this as { acceptedInputKinds?: readonly string[] }).acceptedInputKinds ?? ['dense'];
        // nothing is known about the input of a class that was never registered
        const input = options.input ?? (registered && (kinds.includes('dense') || kinds.includes('csr')) ? 'dense' : 'any');
        const caller = `${estimatorName(this)}.${method}`;
        const X = args[0];
        const isFitted = Object.prototype.hasOwnProperty.call(this, 'nFeaturesIn')
            // an overridden fit() may set the state itself; the model has to check that
            || !isGuarded((this as { fit?: unknown }).fit ?? guarded);
        if (!fitting && !isFitted && !stateless) {
            throw new NotFittedError(`${caller}: the model is not fitted; it must be fitted with fit() before calling ${method}().`);
        }
        let features: number | null = null;
        const checksX = input !== 'any' && (fitting || X !== undefined);
        if (checksX) {
            const expected = fitting ? undefined : this.nFeaturesIn ?? undefined;
            const shape = validateX(caller, X, input, { acceptsSparse: kinds.includes('csr'), expectedFeatures: expected, scan: scanned === 0 });
            assertFitShape(caller, shape);
            features = shape[1];
        }
        if (fitting) {
            // the parameter list of fit() says whether the estimator uses weights
            const fit = method === 'fit' ? original : ((registered?.prototype ?? this) as { fit?: Method }).fit ?? original;
            validateFitArguments(this, caller, fit.length, args, input, multiOutput);
        }
        args = withPlainArrays(args, fitting, input);
        const scans = checksX && input === 'dense';
        running.add(this);
        if (scans) scanned++;
        try {
            const result = original.apply(this, args);
            if (fitting) this.nFeaturesIn = features;
            return result;
        } finally {
            running.delete(this);
            if (scans) scanned--;
        }
    };
    Object.defineProperty(guarded, 'length', { value: original.length, configurable: true });
    Object.defineProperty(guarded, 'name', { value: method, configurable: true });
    guarded[GUARDED] = true;
    return guarded;
}

function validateFitArguments(
    model: BaseEstimator, caller: string, declared: number, args: unknown[], input: InputCheck, multiOutput: boolean,
): void {
    const X = args[0] as { length?: number; shape?: readonly number[] } | null | undefined;
    const rows = X?.shape?.[0] ?? X?.length ?? 0;
    const type = model.estimatorType;
    const weightIndex = sampleWeightIndex(model);
    const supervised = type === 'classifier' || type === 'regressor';
    if (weightIndex === 2 && (supervised || (args[1] !== undefined && args[1] !== null && input !== 'any'))) {
        validateY(caller, args[1], rows, multiOutput);
    }
    const sampleWeight = args[weightIndex];
    if (sampleWeight === undefined || sampleWeight === null) return;
    if (declared <= weightIndex) {
        throw new InvalidInputError(`${caller}: ${estimatorName(model)} does not support sampleWeight.`);
    }
    validateSampleWeight(caller, sampleWeight, rows);
}

/** `fit(X, sampleWeight)` for clusterers, `fit(X, y, sampleWeight)` otherwise. */
function sampleWeightIndex(model: object): 1 | 2 {
    return (model as { fitsWithoutTargets?: boolean }).fitsWithoutTargets ? 1 : 2;
}

/** Fit any estimator; clusterers do not take `y`, so it is left out for them. */
export function fitEstimator(model: object, X: unknown, y?: unknown, sampleWeight?: ArrayLike<number>): void {
    const { fit } = model as { fit: Method };
    const args = sampleWeightIndex(model) === 1 ? [X] : [X, y];
    fit.apply(model as BaseEstimator, sampleWeight === undefined ? args : [...args, sampleWeight]);
}

/**
 * Wrap the fit and prediction methods of a class (and of the abstract classes
 * it inherits them from) with the shared checks: X is a rectangular matrix of
 * finite numbers, y and sampleWeight match it, sampleWeight is supported, the
 * model is fitted, and X has as many features as it was fitted with.
 */
function guardMethods(ctor: AnyCtor): void {
    for (let proto = ctor.prototype; proto && proto !== BaseEstimator.prototype && proto !== Object.prototype; proto = Object.getPrototypeOf(proto)) {
        for (const method of [...FIT_METHODS, ...FITTED_METHODS]) {
            const descriptor = Object.getOwnPropertyDescriptor(proto, method);
            const original = descriptor?.value as Method | undefined;
            if (typeof original !== 'function' || original[GUARDED]) continue;
            Object.defineProperty(proto, method, { ...descriptor, value: guard(method, original) });
        }
    }
}

export function getRegisteredEstimators(): ReadonlyMap<string, AnyCtor> {
    return estimatorRegistry;
}

// ---------------------------------------------------------------------------
// Tagged-JSON codec
// ---------------------------------------------------------------------------

/**
 * Keys that could mutate an object's prototype chain when assigned from a
 * crafted payload. Rejected everywhere the codec writes decoded keys.
 */
function assertSafeKey(key: string): void {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
        throw new Error(`Refusing to decode unsafe property key "${key}"`);
    }
}

const TYPED_ARRAY_CTORS: Record<string, (values: number[]) => ArrayBufferView> = {
    Float64Array: (v) => Float64Array.from(v),
    Float32Array: (v) => Float32Array.from(v),
    Int32Array: (v) => Int32Array.from(v),
    Int16Array: (v) => Int16Array.from(v),
    Int8Array: (v) => Int8Array.from(v),
    Uint32Array: (v) => Uint32Array.from(v),
    Uint16Array: (v) => Uint16Array.from(v),
    Uint8Array: (v) => Uint8Array.from(v),
    Uint8ClampedArray: (v) => Uint8ClampedArray.from(v),
};

function encodeOwnProps(value: object): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value)) {
        out[key] = encodeValue((value as Record<string, unknown>)[key]);
    }
    return out;
}

export function encodeValue(value: unknown): unknown {
    if (value === undefined) return { $undef: true };
    if (value === null) return null;
    const t = typeof value;
    if (t === 'number') {
        const n = value as number;
        if (Number.isNaN(n)) return { $num: 'nan' };
        if (n === Infinity) return { $num: 'inf' };
        if (n === -Infinity) return { $num: '-inf' };
        if (Object.is(n, -0)) return { $num: '-0' };
        return n;
    }
    if (t === 'boolean' || t === 'string') return value;
    if (t === 'function' || t === 'symbol' || t === 'bigint') {
        throw new Error(`Cannot serialize a value of type "${t}". ` +
            'Function-valued params (e.g. custom callbacks) are not serializable; use a named built-in instead.');
    }
    if (Array.isArray(value)) return value.map(encodeValue);
    if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
        const name = value.constructor.name;
        if (!TYPED_ARRAY_CTORS[name]) throw new Error(`Unsupported typed array ${name}`);
        // elements go through the codec so NaN/±Infinity survive JSON text
        return { $typed: name, values: Array.from(value as unknown as ArrayLike<number>, encodeValue) };
    }
    if (value instanceof Map) {
        return { $map: Array.from(value.entries(), ([k, v]) => [encodeValue(k), encodeValue(v)]) };
    }
    if (value instanceof Set) {
        return { $set: Array.from(value, encodeValue) };
    }
    if (value instanceof BaseEstimator) {
        // full envelope: revival runs the constructor, so hidden
        // (non-enumerable) fields installed there are restored
        return { $est: value.toJSON() };
    }
    const proto = Object.getPrototypeOf(value);
    if (proto === Object.prototype || proto === null) {
        const obj = value as Record<string, unknown>;
        const keys = Object.keys(obj);
        if (keys.some((k) => k.startsWith('$'))) {
            return { $obj: keys.map((k) => [k, encodeValue(obj[k])]) };
        }
        const out: Record<string, unknown> = {};
        for (const k of keys) out[k] = encodeValue(obj[k]);
        return out;
    }
    const clsName = serializableNames.get(proto.constructor);
    if (clsName !== undefined) {
        return { $cls: clsName, state: encodeOwnProps(value as object) };
    }
    throw new Error(`Cannot serialize an instance of "${proto.constructor?.name ?? 'unknown'}". ` +
        'Register the class with registerSerializableClass() to make it serializable.');
}

function isTag(value: Record<string, unknown>, key: string): boolean {
    return key in value;
}

export function decodeValue(value: unknown): unknown {
    if (value === null || typeof value !== 'object') return value;
    if (Array.isArray(value)) return value.map(decodeValue);
    const obj = value as Record<string, unknown>;
    if (isTag(obj, '$undef')) return undefined;
    if (isTag(obj, '$num')) {
        switch (obj.$num) {
            case 'nan': return NaN;
            case 'inf': return Infinity;
            case '-inf': return -Infinity;
            case '-0': return -0;
            default: throw new Error(`Unknown numeric tag "${obj.$num}"`);
        }
    }
    if (isTag(obj, '$typed')) {
        const make = TYPED_ARRAY_CTORS[obj.$typed as string];
        if (!make) throw new Error(`Unknown typed array "${obj.$typed}"`);
        return make((obj.values as unknown[]).map(decodeValue) as number[]);
    }
    if (isTag(obj, '$est')) {
        return loadModel(obj.$est as SerializedModel);
    }
    if (isTag(obj, '$map')) {
        return new Map((obj.$map as [unknown, unknown][]).map(([k, v]) => [decodeValue(k), decodeValue(v)]));
    }
    if (isTag(obj, '$set')) {
        return new Set((obj.$set as unknown[]).map(decodeValue));
    }
    if (isTag(obj, '$obj')) {
        const out: Record<string, unknown> = {};
        for (const [k, v] of obj.$obj as [string, unknown][]) {
            assertSafeKey(k);
            out[k] = decodeValue(v);
        }
        return out;
    }
    if (isTag(obj, '$cls')) {
        const ctor = serializableClasses.get(obj.$cls as string);
        if (!ctor) {
            throw new Error(`Cannot deserialize unregistered class "${obj.$cls}". ` +
                'Make sure the module defining it has been imported.');
        }
        const inst = Object.create(ctor.prototype) as Record<string, unknown>;
        const state = obj.state as Record<string, unknown>;
        for (const k of Object.keys(state)) {
            assertSafeKey(k);
            inst[k] = decodeValue(state[k]);
        }
        return inst;
    }
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(obj)) {
        assertSafeKey(k);
        out[k] = decodeValue(obj[k]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// BaseEstimator
// ---------------------------------------------------------------------------

export type EstimatorType = 'classifier' | 'regressor' | 'cluster' | 'outlier' | 'transformer' | 'other';

export abstract class BaseEstimator {
    /**
     * Number of features seen by `fit`; the property exists only on fitted
     * models. `null` when X is not a numeric matrix, or for a model saved by
     * version 1.x, which did not record it.
     */
    declare public nFeaturesIn?: number | null;

    /** What kind of model this is, as in scikit-learn's `_estimator_type`. */
    public get estimatorType(): EstimatorType {
        return 'other';
    }

    /**
     * Return the constructor parameters of this estimator, using exactly the
     * key names accepted by the props-object constructor. Must reflect current
     * values (after any setParams), not the values passed at construction.
     */
    public abstract getParams(): Params;

    /**
     * Merge `params` into the estimator's parameters and reset it to the
     * unfitted state (the estimator is rebuilt through its constructor so all
     * validation logic reruns). Unknown keys throw.
     */
    public setParams(params: Params): this {
        const known = this.getParams();
        const ctor = this.constructor as AnyCtor;
        const name = estimatorName(this);
        const changes = canonicalParams(name, params, optionsOf(ctor).aliases);
        assertKnownParams(name, changes, Object.keys(known), optionsOf(ctor).removed);
        const Ctor = ctor as unknown as new (props: Params) => this;
        const fresh = new Ctor({ ...known, ...changes });
        // rebuild via property descriptors so non-enumerable hidden fields
        // (e.g. RNG closures) are replaced too, not silently kept
        for (const key of Object.getOwnPropertyNames(this)) {
            delete (this as Record<string, unknown>)[key];
        }
        for (const key of Object.getOwnPropertyNames(fresh)) {
            Object.defineProperty(this, key, Object.getOwnPropertyDescriptor(fresh, key)!);
        }
        return this;
    }

    /**
     * A new unfitted estimator with identical parameters. Nested estimators
     * inside params (meta-estimators: pipelines, search, ensembles) are
     * themselves cloned, so the copy shares no mutable estimator state.
     */
    public clone(): this {
        const Ctor = this.constructor as new (props: Params) => this;
        return new Ctor(cloneNestedEstimators(this.getParams()) as Params);
    }

    /**
     * Serialize the estimator (parameters + fitted state) to a JSON-safe
     * object. `JSON.stringify(model)` therefore produces a portable model
     * file; revive it with `loadModel()`.
     */
    public toJSON(): SerializedModel {
        const name = serializableNames.get(this.constructor as AnyCtor);
        if (name === undefined || !estimatorRegistry.has(name)) {
            throw new Error(`Estimator ${this.constructor.name} is not registered; ` +
                'call registerEstimator() next to its class definition.');
        }
        try {
            return {
                format: MODEL_FORMAT,
                formatVersion: MODEL_FORMAT_VERSION,
                estimator: name,
                params: encodeValue(this.getParams()),
                state: encodeOwnProps(this),
            };
        } catch (error) {
            if (!(error instanceof RangeError)) throw error;
            throw new Error(`${name} is nested too deeply to be saved as JSON. For a tree, set maxDepth.`);
        }
    }

    /** Typed convenience wrapper around `loadModel` for a known class. */
    public static fromJSON<T extends BaseEstimator>(this: new (...args: never[]) => T, json: SerializedModel | string): T {
        const model = loadModel(json);
        if (!(model instanceof this)) {
            throw new Error(`Serialized model is a ${estimatorName(model)}, not a ${estimatorName(this)}`);
        }
        return model;
    }
}

/** Recursively clone BaseEstimator values inside a params structure. */
function cloneNestedEstimators(value: unknown): unknown {
    if (value instanceof BaseEstimator) return value.clone();
    if (Array.isArray(value)) return value.map(cloneNestedEstimators);
    if (value instanceof Map) {
        return new Map(Array.from(value.entries(), ([k, v]) => [cloneNestedEstimators(k), cloneNestedEstimators(v)]));
    }
    if (value instanceof Set) {
        return new Set(Array.from(value, cloneNestedEstimators));
    }
    if (value !== null && typeof value === 'object') {
        const proto = Object.getPrototypeOf(value);
        if (proto === Object.prototype || proto === null) {
            const out: Record<string, unknown> = {};
            for (const k of Object.keys(value)) out[k] = cloneNestedEstimators((value as Record<string, unknown>)[k]);
            return out;
        }
    }
    return value;
}

const LEGACY_STATE_KEYS: Record<string, Record<string, string>> = {
    LinearRegression: { coef: 'coefState' },
    RidgeRegression: { coef: 'coefState' },
    Ridge: { coef: 'coefState' },
    LassoRegression: { coef: 'coefState' },
    Lasso: { coef: 'coefState' },
    ElasticNet: { coef: 'coefState' },
    SGDClassifier: { coef: 'weights', coefState: 'weights', intercept: 'biases' },
    Perceptron: { coef: 'weights', coefState: 'weights', intercept: 'biases' },
    KMeans: { centers: 'centersState', samplesY: 'labelsState', inertia: 'inertiaState' },
    MiniBatchKMeans: { centers: 'centersState', labels: 'labelsState', inertia: 'inertiaState' },
    EMeans: { centers: 'centersState', labels: 'labelsState', inertia: 'inertiaState' },
    MeanShift: { centers: 'centersState' },
    AgglomerativeClustering: { labels: 'labelsState' },
    HDBScan: { labels: 'labelsState' },
    SpectralClustering: { labels: 'labelsState' },
    LinearSVR: { weights: 'coefState', bias: 'intercept' },
    SGDRegressor: { coef: 'coefState' },
    LinearDiscriminantAnalysis: { coef: 'coefState' },
    PolynomialRegression: { coef: 'polynomialCoef' },
    DecisionTreeClassifier: { feature_number: 'featureNumber' },
    DecisionTreeRegressor: { feature_number: 'featureNumber', min_sample_split: 'minSamplesSplit' },
    ExtraTreeClassifier: { feature_number: 'featureNumber', max_features_prop: 'maxFeatures' },
    ExtraTreeRegressor: { feature_number: 'featureNumber' },
    AdaBoostRegressor: { estimator_weights: 'estimatorWeights' },
    IsolationForest: { fitted_psi: 'fittedPsi' },
    ColumnTransformer: { nFeaturesIn: 'nInputFeatures' },
    KNNImputer: { nFeaturesIn: 'nInputFeatures' },
};

/** 1.x defaults that have changed, for payloads older than the parameter. */
const LEGACY_PARAM_DEFAULTS: Record<string, Params> = {
    LogisticRegression: { C: null },
};

/** Classifiers that had only `predict` in 1.2.0. */
const LEGACY_WITHOUT_SCORES = new Set([
    'BernoulliNB', 'CategoricalNB', 'ComplementNB', 'MultinomialNB', 'BaggingClassifier', 'RandomForestClassifier',
    'RidgeClassifier', 'KNearestNeighbors', 'RadiusNeighborsClassifier', 'LinearSVC', 'DecisionTreeClassifier',
]);

/** The meta-classifiers use scores when there are any, so without this the predictions would change. */
const keepVotes = (state: Record<string, any>) =>
    ({ ...state, votesOnly: state.estimators_.some((member: BaseEstimator) => LEGACY_WITHOUT_SCORES.has(estimatorName(member))) });

/** The parameters of the trees of a bagging model, under their current names. */
const renameTreeProps = ({ treeProps, ...state }: Record<string, any>) =>
    ({ ...state, ...(treeProps && { treeProps: canonicalParams('BaggingClassifier', treeProps) }) });

/** 1.x models whose fitted state was laid out differently, not only named differently. */
const LEGACY_STATE_UPDATES: Record<string, (state: Record<string, any>) => Record<string, unknown>> = {
    LogisticRegression: ({ weights, coefState = weights, bias, coefMatrixState, biasState, classes }) => coefMatrixState?.length
        ? { classes, weights: coefMatrixState, biases: biasState }
        : { classes, weights: coefState?.length ? [coefState] : [], biases: [bias] },
    // Two classes used to have one weight vector per class.
    LinearSVC: ({ classes, weights, biases }) => classes.length === 2
        ? { classes, weights: weights.slice(1), biases: biases.slice(1) }
        : { classes, weights, biases },
    RidgeClassifier: ({ classes, models }) => {
        const kept = classes.length === 2 ? models.slice(1) : models;
        return { classes, weights: kept.map((model: any) => model.coef), biases: kept.map((model: any) => model.intercept) };
    },
    // The threshold used to apply to anomalyScore, now to its negative.
    IsolationForest: ({ offset, ...state }) => ({ ...state, offset: -offset }),
    OneVsRestClassifier: keepVotes,
    OneVsOneClassifier: keepVotes,
    BaggingClassifier: renameTreeProps,
    // undefined meant 'sqrt', which is now what the constructor sets
    ExtraTreeClassifier: ({ max_features_prop, ...state }) =>
        max_features_prop === undefined ? state : { ...state, max_features_prop },
    // `splitter` was a parameter without effect on a fitted tree.
    ExtraTreeRegressor: ({ splitter, ...state }) => state,
    // The pure L1 and L2 cases were delegated to another model.
    ElasticNet: ({ edgeModel, coef, coefState = coef, ...state }) => edgeModel
        ? { ...state, coefState: edgeModel.coef, intercept: edgeModel.intercept }
        : { ...state, coefState },
};

/**
 * Preserve format-v1 models across private field renames: the ones listed
 * above, and the ones that only follow a renamed parameter.
 */
function migrateLegacyState(ctor: AnyCtor, estimator: string, state: Record<string, unknown>, model: object): Record<string, unknown> {
    const renamed = LEGACY_STATE_KEYS[estimator] ?? {};
    const has = (object: object, key: string) => Object.prototype.hasOwnProperty.call(object, key);
    state = LEGACY_STATE_UPDATES[estimator]?.(state) ?? state;
    const migrated: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(state)) {
        let name = has(renamed, key) ? renamed[key] : key;
        if (name === key && !has(model, key)) {
            const current = canonicalName(key, optionsOf(ctor).aliases);
            if (has(model, current)) name = current;
        }
        if (name === key || !has(state, name)) migrated[name] = value;
    }
    return migrated;
}

/** Parameters of a 1.x payload; ones that no longer exist had no effect on the fitted model. */
function migrateLegacyParams(ctor: AnyCtor, estimator: string, params: object): Record<string, unknown> {
    const { aliases } = optionsOf(ctor);
    const known = paramNames(ctor);
    // some forests listed a parameter under both names and used the current one
    const unique = Object.entries(params).filter(([key]) => {
        const name = canonicalName(key, aliases);
        return name === key || !Object.prototype.hasOwnProperty.call(params, name);
    });
    const canonical = canonicalParams(estimator, { ...LEGACY_PARAM_DEFAULTS[estimator], ...Object.fromEntries(unique) }, aliases);
    return Object.fromEntries(Object.entries(canonical).filter(([key]) => !known || known.includes(key)));
}

/** Values that 1.x accepted and 2.0 rejects, moved to the closest valid one. */
const LEGACY_PARAM_REPAIRS: Record<string, (value: number) => number> = {
    maxDepth: value => Math.max(1, Math.ceil(value)),
    minSamplesSplit: value => Math.max(2, Math.ceil(value)),
    maxIter: value => Math.max(1, Math.ceil(value)),
    nInit: value => Math.max(1, Math.ceil(value)),
    nEstimators: value => Math.max(1, Math.ceil(value)),
    maxSamples: value => Math.max(1, Math.ceil(value)),
    tol: value => (value > 0 ? value : 1e-12),
    learningRate: value => (value > 0 ? value : 1e-12),
    contamination: value => Math.min(0.5, Math.max(1e-12, value)),
    epsilon: value => Math.max(0, value),
};

/** What 1.x did with a value that it did not know. */
const LEGACY_FALLBACKS: Record<string, unknown> = { criterion: 'entropy', weights: 'distance' };

/**
 * Build the estimator of a 1.x payload. Parameter values that 2.0 refuses are
 * moved to the closest valid one, or else to the default; `replaced` names them.
 */
function buildLegacy(Ctor: new (props: unknown) => BaseEstimator, params: Record<string, unknown>): { model: BaseEstimator; replaced: string[] } {
    const build = (props: object): BaseEstimator | null => {
        try {
            return new Ctor(props);
        } catch {
            return null;
        }
    };
    if (build(params) === null && build({}) !== null) {
        const accepted: Record<string, unknown> = {};
        const replaced: string[] = [];
        for (const [key, value] of Object.entries(params)) {
            const closest = typeof value === 'number' ? LEGACY_PARAM_REPAIRS[key]?.(value) : undefined;
            const usable = [value, closest, LEGACY_FALLBACKS[key]]
                .filter((candidate, i) => i === 0 || candidate !== undefined)
                .find(candidate => build({ ...accepted, [key]: candidate }) !== null);
            if (usable !== undefined) accepted[key] = usable;
            if (usable !== value) replaced.push(key);
        }
        return { model: new Ctor(accepted), replaced };
    }
    return { model: new Ctor(params), replaced: [] };
}

/** Revive any serialized estimator produced by `estimator.toJSON()`. */
export function loadModel(json: SerializedModel | string): BaseEstimator {
    const model: SerializedModel = typeof json === 'string' ? JSON.parse(json) : json;
    if (model === null || typeof model !== 'object' || model.format !== MODEL_FORMAT) {
        throw new Error(`Not a ${MODEL_FORMAT} payload`);
    }
    if (!READABLE_FORMAT_VERSIONS.includes(model.formatVersion)) {
        throw new Error(`Unsupported model format version ${model.formatVersion} (supported: ${READABLE_FORMAT_VERSIONS.join(', ')})`);
    }
    const Ctor = estimatorRegistry.get(model.estimator) as (new (props: unknown) => BaseEstimator) | undefined;
    if (!Ctor) {
        throw new Error(`Unknown estimator "${model.estimator}". ` +
            'Make sure the module defining it has been imported before calling loadModel().');
    }
    const legacy = model.formatVersion === 1;
    const params = decodeValue(model.params) as object;
    let state: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(model.state)) {
        assertSafeKey(key);
        state[key] = decodeValue(value);
    }
    let inst: BaseEstimator;
    if (legacy) {
        const built = buildLegacy(Ctor, migrateLegacyParams(Ctor, model.estimator, params));
        inst = built.model;
        state = migrateLegacyState(Ctor, model.estimator, state, inst);
        // the state repeats the parameters, so that saving again would bring back the refused ones
        for (const key of built.replaced) delete state[key];
    } else {
        inst = new Ctor(params);
        for (const key of Object.keys(inst)) delete (inst as unknown as Record<string, unknown>)[key];
    }
    Object.assign(inst, state);
    // 1.x did not record whether the model was fitted: leave it to its own checks
    if (legacy && inst.nFeaturesIn === undefined) inst.nFeaturesIn = null;
    return inst;
}
