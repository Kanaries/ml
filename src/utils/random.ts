/** Bijective scrambling of a 32-bit integer (the finalizer of MurmurHash3). */
function scramble(h: number): number {
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Initial Park-Miller state, an integer in [1, 2147483646], for any seed.
 * The first numbers of the generator are nearly proportional to its state, so
 * small seeds used as the state itself all begin with a number close to 0.
 * Scrambling both halves of the seed first gives unrelated sequences.
 */
export function initialRandomState(seed: number): number {
    const integer = Math.floor(seed);
    const low = scramble((integer >>> 0) + 0x9e3779b9);
    return (scramble(low ^ Math.floor(integer / 4294967296)) % 2147483646) + 1;
}

/** The Park-Miller state that follows `state`. */
export function nextRandomState(state: number): number {
    return (state * 16807) % 2147483647;
}

/** The number in [0, 1) that belongs to a Park-Miller state. */
export function randomFromState(state: number): number {
    return (state - 1) / 2147483646;
}

/**
 * Park-Miller LCG. Returns Math.random when no seed is given,
 * otherwise a deterministic generator in [0, 1).
 */
export function createRandomGenerator(seed?: number): () => number {
    if (seed === undefined) {
        return Math.random;
    }
    let state = initialRandomState(seed);
    return () => {
        state = nextRandomState(state);
        return randomFromState(state);
    };
}
