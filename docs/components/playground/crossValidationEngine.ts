export type CvSample = { index: number; y: number; group: string; timeStep: number };
export type FoldAudit = {
  fold: number;
  trainCount: number;
  testCount: number;
  trainPosRate: number;
  testPosRate: number;
  leakedGroups: string[];
  lookaheadViolations: number;
};

export function generateGroupedDataset({
  nSamples = 48, nGroups = 8, positiveRate = 0.3, groupedOrder = false, seed = 42,
}: {
  nSamples?: number; nGroups?: number; positiveRate?: number; groupedOrder?: boolean; seed?: number;
} = {}): CvSample[] {
  let state = seed >>> 0;
  function random() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  }
  const tendencies = Array.from({ length: nGroups }, random);
  const rows = Array.from({ length: nSamples }, (_, id) => {
    const group = id % nGroups;
    return { id, group, score: tendencies[group] + 0.35 * random() };
  });
  const positives = new Set([...rows].sort((a, b) => b.score - a.score)
    .slice(0, Math.round(nSamples * positiveRate)).map(row => row.id));
  if (groupedOrder) rows.sort((a, b) => a.group - b.group || a.id - b.id);
  return rows.map((row, index) => ({
    index, y: Number(positives.has(row.id)), group: `G${row.group + 1}`, timeStep: index,
  }));
}

export function auditFolds(samples: CvSample[], folds: Array<{ trainIndices: number[]; testIndices: number[] }>) {
  const rate = (rows: CvSample[]) => rows.length ? rows.reduce((sum, row) => sum + row.y, 0) / rows.length : 0;
  const overallPositiveRate = rate(samples);
  const audits: FoldAudit[] = folds.map(({ trainIndices, testIndices }, index) => {
    const train = trainIndices.map(i => samples[i]);
    const test = testIndices.map(i => samples[i]);
    const trainGroups = new Set(train.map(row => row.group));
    const leakedGroups = [...new Set(test.map(row => row.group).filter(id => trainGroups.has(id)))];
    const earliestTest = test.reduce((min, row) => Math.min(min, row.timeStep), Infinity);
    return {
      fold: index + 1, trainCount: train.length, testCount: test.length,
      trainPosRate: rate(train), testPosRate: rate(test), leakedGroups,
      lookaheadViolations: train.filter(row => row.timeStep > earliestTest).length,
    };
  });
  return {
    folds: audits, overallPositiveRate,
    totalLeakedFoldGroups: audits.reduce((sum, row) => sum + row.leakedGroups.length, 0),
    maxClassDrift: audits.reduce((max, row) => Math.max(max, Math.abs(row.testPosRate - overallPositiveRate)), 0),
    totalLookaheadViolations: audits.reduce((sum, row) => sum + row.lookaheadViolations, 0),
  };
}
