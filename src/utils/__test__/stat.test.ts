import { entropy, freqs2Probs } from '../stat';

test('freqs2Probs', () => {
    const freqs: number[] = [];
    let sum = 0;
    for (let i = 0; i < 100; i++) {
        const v = Math.round(Math.random() * 100);
        freqs.push(v);
    }
    const probs = freqs2Probs(freqs);
    expect(probs.length).toBe(freqs.length);
    for (let i = 0; i < 100; i++) {
        sum += probs[i];
    }
    expect(sum).toBeCloseTo(1);
})

test('an empty class adds nothing to the entropy', () => {
    // scipy.stats.entropy(counts, base=2)
    expect(entropy([1, 0])).toBe(0);
    expect(entropy([0, 3, 0])).toBe(0);
    expect(entropy([2, 0, 2])).toBe(1);
    expect(entropy([1, 2, 0, 5])).toBeCloseTo(1.2987949406953985, 14);
});
