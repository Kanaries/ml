import { InvalidParameterError } from './errors';

/**
 * Constructor parameters are camelCase. Every parameter also accepts its
 * scikit-learn spelling (`n_clusters` for `nClusters`), so configurations can
 * be copied from Python unchanged.
 */

type Upper = 'A' | 'B' | 'C' | 'D' | 'E' | 'F' | 'G' | 'H' | 'I' | 'J' | 'K' | 'L' | 'M'
    | 'N' | 'O' | 'P' | 'Q' | 'R' | 'S' | 'T' | 'U' | 'V' | 'W' | 'X' | 'Y' | 'Z';
type SnakeTail<S extends string> = S extends `${infer Head}${infer Tail}`
    ? `${Head extends Upper ? `_${Lowercase<Head>}` : Head}${SnakeTail<Tail>}`
    : '';
/** `nClusters` -> `n_clusters`; a leading capital, as in `C`, is kept. */
export type SnakeCase<S extends string> = S extends `${infer Head}${infer Tail}` ? `${Head}${SnakeTail<Tail>}` : S;

/** A props object whose keys may be camelCase or snake_case. */
export type ParamsInput<T> = T & {
    [K in keyof T as K extends string ? SnakeCase<K> : never]?: T[K];
};

/** Old or scikit-learn names that differ from ours by more than casing. */
export type ParamAliases = Readonly<Record<string, string>>;

function toCamelCase(key: string): string {
    return key.replace(/([a-zA-Z0-9])_([a-z0-9])/g, (_, before: string, after: string) => before + after.toUpperCase());
}

export function canonicalName(key: string, aliases: ParamAliases = {}): string {
    const camel = toCamelCase(key);
    return Object.prototype.hasOwnProperty.call(aliases, camel) ? aliases[camel] : camel;
}

/** Rewrite the keys of a props object to their canonical names. */
export function canonicalParams(estimator: string, props: object, aliases: ParamAliases = {}): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    const source: Record<string, string> = {};
    for (const [key, value] of Object.entries(props)) {
        const name = canonicalName(key, aliases);
        if (Object.prototype.hasOwnProperty.call(out, name) && out[name] !== undefined) {
            if (value === undefined || Object.is(value, out[name])) continue;
            throw new InvalidParameterError(`${estimator}: "${source[name]}" and "${key}" are the same parameter; pass only one.`);
        }
        out[name] = value;
        source[name] = key;
    }
    return out;
}

function editDistance(a: string, b: string): number {
    let previous = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
        const row = [i];
        for (let j = 1; j <= b.length; j++) {
            row[j] = Math.min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
        }
        previous = row;
    }
    return previous[b.length];
}

export function assertKnownParams(estimator: string, props: object, known: readonly string[], removed: Record<string, string> = {}): void {
    for (const key of Object.keys(props)) {
        if (known.includes(key)) continue;
        if (Object.prototype.hasOwnProperty.call(removed, key)) {
            throw new InvalidParameterError(`Parameter "${key}" of ${estimator} was removed: ${removed[key]}`);
        }
        let suggestion = '';
        let best = Math.max(2, Math.floor(key.length / 3)) + 1;
        for (const name of known) {
            const distance = editDistance(key.toLowerCase(), name.toLowerCase());
            if (distance < best) {
                best = distance;
                suggestion = ` Did you mean "${name}"?`;
            }
        }
        throw new InvalidParameterError(`Invalid parameter "${key}" for estimator ${estimator}.${suggestion} ` +
            (known.length > 0 ? `Valid parameters are: ${known.join(', ')}.` : `${estimator} takes no parameters.`));
    }
}
