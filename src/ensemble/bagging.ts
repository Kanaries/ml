/** Draw `count` row indices; with `sampleWeight`, in proportion to the weights. */
export function drawRows(
    n: number,
    count: number,
    bootstrap: boolean,
    sampleWeight: number[] | undefined,
    random: () => number,
): number[] {
    if (!sampleWeight) {
        if (bootstrap) return Array.from({ length: count }, () => Math.floor(random() * n));
        const indices = Array.from({ length: n }, (_, i) => i);
        for (let i = n - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [indices[i], indices[j]] = [indices[j], indices[i]];
        }
        return indices.slice(0, count);
    }
    if (bootstrap) {
        const cumulative: number[] = [];
        let total = 0;
        for (const weight of sampleWeight) cumulative.push(total += weight);
        return Array.from({ length: count }, () => {
            const target = random() * total;
            let low = 0;
            let high = n - 1;
            while (low < high) {
                const middle = (low + high) >> 1;
                if (cumulative[middle] > target) high = middle;
                else low = middle + 1;
            }
            return low;
        });
    }
    // Efraimidis-Spirakis: the largest log(u) / weight are a weighted draw
    // without replacement
    const keyed = sampleWeight.flatMap((weight, row) => (weight > 0 ? [{ row, key: Math.log(1 - random()) / weight }] : []));
    if (keyed.length < count) {
        throw new Error(`cannot draw ${count} samples without replacement from ${keyed.length} with a positive sampleWeight`);
    }
    return keyed.sort((a, b) => b.key - a.key).slice(0, count).map(entry => entry.row);
}
