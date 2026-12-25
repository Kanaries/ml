export function mode (data: number[]): number {
    const counter: Map<any, number> = new Map();
    for (let record of data) {
        if (!counter.has(record)) {
            counter.set(record, 0);
        }
        counter.set(record, counter.get(record) + 1);
    }
    let mode = 0;
    let modeCount = 0;
    for (let [m, mc] of counter) {
        if (mc > modeCount) {
            mode = m;
            modeCount = mc;
        }
    }
    return mode;
}

export function mean (data: number[]): number {
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
        sum += data[i];
    }
    return sum / data.length;
}

export function freqs2Probs (freqs: number[]): number[] {
    let sum: number = 0;
    for (let i = 0; i < freqs.length; i++) {
        sum += freqs[i];
    }
    return freqs.map(f => f / sum);
}

/** Shannon entropy in bits of a list of counts. A count of 0 adds nothing. */
export function entropy (data: number[]): number {
    let ent: number = 0;
    const probs = freqs2Probs(data);
    for (let i = 0; i < probs.length; i++) {
        // p * log(p) goes to 0 with p; without this check 0 * -Infinity is NaN
        if (probs[i] !== 0) {
            ent -= probs[i] * Math.log2(probs[i]);
        }
    }
    return ent;
}

export function gini (data: number[]): number {
    let sum: number = 0;
    const probs = freqs2Probs(data);
    for (let i = 0; i < probs.length; i++) {
        sum += probs[i] * (1 - probs[i]);
    }
    return sum;
}