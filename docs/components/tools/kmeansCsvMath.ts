export function standardizeFeatures(X: number[][]) {
  const means = (X[0] ?? []).map((first, j) =>
    X.every(row => row[j] === first) ? first : X.reduce((sum, row) => sum + row[j], 0) / X.length,
  );
  const stds = means.map((mean, j) =>
    Math.sqrt(X.reduce((sum, row) => sum + (row[j] - mean) ** 2, 0) / X.length) || 1,
  );
  const scaled = X.map(row => row.map((value, j) => (value - means[j]) / stds[j]));
  return { scaled, means, stds };
}

export function unscaleCentroids(centroids: number[][], means: number[], stds: number[]) {
  return centroids.map(row => row.map((value, j) => value * stds[j] + means[j]));
}

export function recommendElbowK(points: Array<{ k: number; inertia: number; silhouette: number | null }>) {
  const sorted = [...points].sort((a, b) => a.k - b.k);
  const candidates = sorted.filter(point => point.k >= 2);
  let bestK = candidates[0]?.k ?? sorted[0]?.k ?? 2;
  let bestScore = -Infinity;
  for (const { k, silhouette } of candidates) {
    if (silhouette !== null && Number.isFinite(silhouette) && silhouette > bestScore) {
      bestK = k;
      bestScore = silhouette;
    }
  }
  if (bestScore > -Infinity || candidates.length < 2) return bestK;
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  // The chord length is constant, so the absolute cross product ranks distances.
  for (const { k, inertia } of candidates) {
    const distance = Math.abs((last.k - first.k) * (inertia - first.inertia)
      - (last.inertia - first.inertia) * (k - first.k));
    if (distance > bestScore) {
      bestK = k;
      bestScore = distance;
    }
  }
  return bestK;
}

export function summarizeClusters(X: number[][], labels: number[], k: number) {
  const groups = Array.from({ length: k }, (_, cluster) => ({
    cluster, count: 0, share: 0, means: (X[0] ?? []).map(() => 0),
  }));
  X.forEach((row, i) => {
    const group = groups[labels[i]];
    group.count++;
    row.forEach((value, j) => { group.means[j] += value; });
  });
  return groups.map(group => ({
    ...group,
    share: X.length ? group.count / X.length : 0,
    means: group.means.map(sum => group.count ? sum / group.count : NaN),
  }));
}

export function projectTo2D(
  X: number[][], centroids: number[][], pcaProjectedX?: number[][], pcaProjectedCentroids?: number[][],
): { points: Array<[number, number]>; centers: Array<[number, number]>; axisLabels: [string, string] } {
  const pairs = (rows: number[][]) => rows.map(([x, y = 0]): [number, number] => [x, y]);
  if ((X[0]?.length ?? 0) >= 3) {
    if (!pcaProjectedX || !pcaProjectedCentroids) throw new Error('Provide both PCA projections.');
    return { points: pairs(pcaProjectedX), centers: pairs(pcaProjectedCentroids), axisLabels: ['PC1', 'PC2'] };
  }
  return { points: pairs(X), centers: pairs(centroids), axisLabels: ['Feature 1', X[0]?.length === 1 ? 'Baseline' : 'Feature 2'] };
}
